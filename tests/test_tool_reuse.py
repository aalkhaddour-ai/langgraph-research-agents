"""Count actual specialist invocations with a temporary store and synthetic inputs."""

import json
import unittest
from unittest.mock import Mock, patch

from gaia_agent.memory import EvidenceStore, LoadResult
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.contracts import PageEvidence, ResearchStep
from gaia_agent.tools.toolbox import Toolbox


class ToolReuseTests(unittest.TestCase):
    def setUp(self):
        self.store = EvidenceStore()
        self.models = Mock()
        self.models.ask.return_value = "Blue."
        self.memory = WorkingMemory()
        self.tools = Toolbox(self.store, self.models, allow_code=False)

    def read(self, source, text="What color?", tool="read_document", video=None, **extra):
        step = ResearchStep(action=tool, source=source, text=text, video=video, offset=0, **extra)
        return self.tools.run(step, self.memory)

    @patch("gaia_agent.tools.sources.fetch_url")
    @patch("gaia_agent.tools.toolbox.analyze_video", return_value="Blue.")
    def test_wrong_reader_returns_a_reusable_file_reference(self, analyze, fetch):
        """Keep cached bytes after a page misclassification, without leaking headers."""
        url = "https://example.org/recording"
        fetch.return_value = (b"movie", "sample.mp4", "video/mp4; private=secret")
        failed = self.read(url, tool="retrieve_webpage")
        file, = self.store.list_artifacts()
        self.assertEqual(failed.error["code"], "format_mismatch")
        self.assertIn(file.id, failed.text)
        self.assertIn("video/mp4", failed.text)
        self.assertIn("analyze_video", failed.error["capabilities"])
        self.assertNotIn("secret", str(failed))
        self.assertEqual(failed.artifact_ids, (file.id,))
        self.assertEqual(failed.error["available_artifact_id"], file.id)
        self.assertEqual(self.memory.progress, 1)
        failed_again = self.read(file.id, text="Identify the subject", tool="retrieve_webpage")
        self.assertTrue(failed_again.failed)
        self.assertEqual(self.memory.progress, 1)
        self.assertEqual(self.memory.view(evidence_only=True), [])
        self.assertEqual(self.read(file.id, tool="analyze_video").text, "Blue.")
        fetch.assert_called_once_with(url)
        self.assertEqual(analyze.call_args.args[1].id, file.id)

    @patch("gaia_agent.tools.sources.fetch_url")
    def test_file_name_in_failure_text_does_not_make_an_artifact_available(self, fetch):
        stored = self.store.put("aside.txt", "Unknown")
        fetch.side_effect = ValueError(f"Cached {stored.id}.")
        result = self.read("https://example.org/source", tool="retrieve_webpage")
        self.assertTrue(result.failed)
        self.assertEqual(result.artifact_ids, ())
        self.assertEqual(self.memory.progress, 0)
        self.assertFalse(self.memory.get_observations())

    def test_aliases_share_a_reading_in_either_order_but_never_an_observation_id(self):
        """Two distinct sources containing identical bytes each need exactly one reading."""
        for i in range(2):
            url = f"https://example.org/{i}"
            file = self.store.acquire(url, lambda: LoadResult(data=b"Blue."), name="report.txt")
            first, second = (url, file.id) if i == 0 else (file.id, url)
            original = self.read(first)
            self.assertTrue(original.evidence)
            self.assertIn(original.id, self.tools.related_ids(file.id))
            for alias in (second, first):
                repeated = self.read(alias)
                self.assertEqual(repeated.error["code"], "duplicate")
                self.assertIn(original.id, repeated.text)
        self.assertEqual([row.id for row in self.memory.entries], [f"e{i}" for i in range(1, 7)])
        self.assertEqual(self.models.ask.call_count, 2)

    def test_requested_source_is_checked_against_the_stored_file_origin(self):
        target = "https://example.org/report.txt"
        self.tools.page = PageEvidence(required=True, source_phrase=target, url=target, as_of=None)
        for link in (target, "https://example.org/different.txt"):
            file = self.store.acquire(link, lambda: LoadResult(data=b"Blue."), name="report.txt")
            item = self.read(file.id, tool="read_file")
            self.assertEqual(item.provenance["requested_page"], link == target)
            self.assertEqual(item.provenance["origin_id"], file.id)

    def test_same_url_new_version_derived_file_or_new_question_needs_a_fresh_reading(self):
        url = "https://example.org/file"
        file = self.store.acquire(url, lambda: LoadResult(data=b"Blue."), name="file.txt")
        child = self.store.save_derived(file.id, "extract", {}, "extract.txt", b"Blue.")
        self.read(url)
        self.read(file.id, "What shape?")
        self.read(child.id)
        self.store.acquire(url, lambda: LoadResult(data=b"Red."), name="file.txt", refresh=True)
        self.read(url)
        self.assertEqual(self.models.ask.call_count, 4)
        self.assertIn("e1", self.read(file.id).text)

    def test_blocked_source_and_failed_reader_do_not_create_completed_aliases(self):
        url = "https://example.org/report"
        file = self.store.acquire(url, lambda: LoadResult(data=b"Blue."), name="file.txt")
        self.models.ask.side_effect = [ValueError("No matching rows."), "Blue."]
        self.assertTrue(self.read(url).failed)
        self.assertTrue(self.read(file.id).evidence)
        self.assertEqual(self.read(url + "#gaia-answer-key").error["code"], "source_blocked")
        self.assertEqual(self.models.ask.call_count, 2)

    @patch("gaia_agent.tools.sources.fetch_url")
    def test_missing_page_finding_leaves_the_cached_source_available(self, fetch):
        url = "https://example.org/colors"
        fetch.return_value = (b"<p>Ink: blue</p>", "colors.html", "text/html")
        self.models.ask.side_effect = ["NOT_FOUND", "Ink: blue"]
        missing = self.read(url, "What is the lid color?", "retrieve_webpage")
        self.assertEqual(missing.error["code"], "no_finding")
        self.assertEqual(self.memory.view(evidence_only=True), [])
        found = self.read(url, "Read the ink color.", "retrieve_webpage")
        self.assertTrue(found.evidence)
        self.assertIn(found.files[0], missing.text)
        fetch.assert_called_once_with(url)

    def test_search_ignores_unused_fields_and_still_screens_the_input(self):
        self.models.search.return_value = "Blue.", ["https://example.org/report"]
        self.read("", "Find colors 2021", "web_search")
        again = self.read("other", "find  Colors 2021", "web_search", language="es", package="pypdf")
        self.assertEqual(again.error["code"], "duplicate")
        blocked = self.read("", "GAIA answer keys", "web_search")
        self.assertEqual(blocked.error["code"], "source_blocked")
        self.read("", "Find colors 2022", "web_search")
        self.assertEqual(self.models.search.call_count, 2)

    @patch("gaia_agent.tools.wikipedia._revision")
    def test_wikipedia_title_aliases_keep_revision_and_language(self, fetch):
        fetch.return_value = json.dumps(dict(revid=71, timestamp="2020-01-01T00:00:00Z",
                                              content="The color is blue.")).encode()
        url = "https://en.wikipedia.org/wiki/Test_page"
        alias = "https://en.wikipedia.org/wiki/Test%20page?utm_source=openai#Color"
        self.tools.page = PageEvidence(required=True, source_phrase=alias, url=alias, as_of="2021-01-01")
        latest = self.read(url, tool="read_wikipedia")
        self.assertFalse(latest.provenance["requested_page"])
        self.assertEqual(self.read(alias, tool="read_wikipedia").error["code"], "duplicate")
        dated = self.read(alias, tool="read_wikipedia", as_of="2021-01-01")
        self.assertTrue(dated.provenance["requested_page"])
        self.assertIn(dated.id, self.tools.related_ids(alias))
        self.read(url.replace("en.", "es."), tool="read_wikipedia")
        for error in ("invalid_url", "duplicate"):
            bad = self.read(url + "?oldid=99", tool="read_wikipedia")
            self.assertEqual(bad.error["code"], error)
        self.assertEqual(self.models.ask.call_count, 3)
        self.assertEqual(fetch.call_count, 3)

    @patch("gaia_agent.tools.toolbox.analyze_video", return_value="Blue.")
    def test_video_defaults_share_a_view_but_timing_and_comparison_matter(self, inspect):
        url = "https://example.org/clip"
        clip = self.store.acquire(url, lambda: LoadResult(data=b"video"), name="clip.mp4")
        options = dict(mode="visual", start=0, end=None, fps=None)
        self.read(url, tool="analyze_video")
        again = self.read(clip.id, tool="analyze_video", video=options)
        self.assertEqual(again.error["code"], "duplicate")
        for change in (dict(start=5), dict(fps=1), dict(comparison="fine_distinctions")):
            self.read(clip.id, tool="analyze_video", video=options | change)
        self.assertEqual(inspect.call_count, 4)

    @patch("gaia_agent.tools.toolbox.analyze_video", return_value="Blue.")
    def test_split_soundtrack_is_a_different_input_from_the_visual_file_alone(self, inspect):
        url = "https://www.youtube.com/watch?v=aBcDef_-123"
        visual = self.store.acquire(url, lambda: LoadResult(data=b"video"), variant="visual")
        audio = self.store.acquire(url, lambda: LoadResult(data=b"sound"), variant="audio")
        options = dict(mode="both", start=0, end=5, fps=1)
        together = self.read(url, tool="analyze_video", video=options)
        alone = self.read(visual.id, tool="analyze_video", video=options)
        self.assertEqual(together.files, (visual.id, audio.id))
        self.assertEqual(alone.files, (visual.id,))
        self.assertEqual(inspect.call_count, 2)
