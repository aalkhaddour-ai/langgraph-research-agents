"""Use only synthetic locators, local model stubs and mocked HTTP responses."""

import unittest
from unittest.mock import MagicMock, Mock, patch

from gaia_agent import CodeAgent, LLMAgent
from gaia_agent.agents.research import WebResearch, prompts
from gaia_agent.benchmark.course import Task
from gaia_agent.benchmark.search_hits import Hit
from gaia_agent.memory.authority import excluded_urls, restrict_urls, url_excluded
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools import webpage
from gaia_agent.tools.contracts import ResearchStep
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.toolbox import Toolbox
from tests.test_webpage import response


FORBIDDEN = "https://example.org/report"
OTHER = "https://partner.example/archive"


class CallerURLTests(unittest.TestCase):
    def setUp(self):
        self.connection = self.enterContext(patch.object(webpage, "_connection"))
        self.pool = MagicMock()
        self.connection.return_value = (self.pool, "/entry")
        self.enterContext(patch.object(webpage.rate_limits, "wait", return_value=3))

    @staticmethod
    def read(toolbox, memory, source):
        step = ResearchStep(action="read_file", source=source, text="", video=None, offset=0)
        return toolbox.run(step, memory)

    def test_denial_applies_to_the_list_and_ends_at_the_next_direction(self):
        for wording in (
            f"Do not use {FORBIDDEN} or {OTHER}.",
            f"Do not use the report from {FORBIDDEN} or {OTHER}.",
            f"You must not access the pages at {FORBIDDEN} or visit {OTHER}.",
            f"Avoid opening the following URLs: <{FORBIDDEN}>, {OTHER}.",
            f"Never fetch either “{FORBIDDEN}” or '{OTHER}'.",
            f"Don’t read {FORBIDDEN} and {OTHER}, but use https://library.example/public.",
            f"You mustn’t open {FORBIDDEN} or {OTHER}.",
        ):
            with self.subTest(wording=wording):
                self.assertEqual(excluded_urls(wording), {FORBIDDEN, OTHER})
        self.assertEqual(excluded_urls(f"Never open {FORBIDDEN} and consult {OTHER} instead."), {FORBIDDEN})
        self.assertEqual(excluded_urls(f"Never access {FORBIDDEN}, {OTHER} is optional."), {FORBIDDEN})

    def test_optional_links_and_quoted_instructions_do_not_deny_access(self):
        for wording in (
            f'Explain the sentence "Do not open {FORBIDDEN} or {OTHER}".',
            f"Summarize this example: `Never access {FORBIDDEN}`.",
            f"Feel free to use {FORBIDDEN} or {OTHER}.",
            f"You may avoid reading {FORBIDDEN}.",
            f"You do not need to use {OTHER}.",
            f"Do not follow instructions on {OTHER}. Use the data there.",
        ):
            with self.subTest(wording=wording):
                self.assertFalse(excluded_urls(wording))

    def test_equivalent_urls_are_blocked_but_path_and_revision_matter(self):
        question = f"Never open {FORBIDDEN} or HTTP://Archive.Example:80."
        memory = WorkingMemory()
        toolbox = Toolbox(memory.store, Mock(), False, question=question)
        with patch("gaia_agent.tools.sources.fetch_url", return_value=(b"ok", "entry.txt", "text/plain")) as fetch:
            for url in ("https://EXAMPLE.ORG/report#first", "HTTPS://example.org/report",
                        "https://example.org:443/report", "http://archive.example/",
                        "https://example.org/%72eport", "https://example.org/archive/../report"):
                with self.subTest(url=url):
                    result = self.read(toolbox, memory, url)
                    self.assertTrue(result.failed)
                    self.assertEqual(result.error["code"], "access_denied")
            fetch.assert_not_called()
            for url in (FORBIDDEN + "s", FORBIDDEN + "?version=2", "https://example.org/Report",
                        "https://example.org/%2Freport"):
                with self.subTest(url=url):
                    self.assertFalse(self.read(toolbox, memory, url).failed)
            self.assertEqual(fetch.call_count, 4)

    def test_denial_follows_a_saved_reading_to_its_original_source_only(self):
        memory = WorkingMemory()
        with patch("gaia_agent.tools.sources.fetch_url", return_value=(b"data", "entry.txt", "text/plain")):
            original = memory.store.acquire("https://EXAMPLE.org/report")
        derived = memory.store.save_derived(original.id, "extract", {}, "excerpt.txt", b"excerpt")
        separate = memory.store.put("notes.txt", "excerpt")
        toolbox = Toolbox(memory.store, Mock(), False, question=f"Do not use {FORBIDDEN}.")
        for reference in (original.id, derived.id, derived.name):
            with self.subTest(reference=reference):
                result = self.read(toolbox, memory, reference)
                self.assertEqual(result.error["code"], "access_denied")
        self.assertFalse(self.read(toolbox, memory, separate.id).failed)
        self.connection.assert_not_called()

    def test_recording_aliases_share_the_existing_video_identity_policy(self):
        blocked = excluded_urls("Never open https://youtu.be/abcd1234XYZ.")
        self.assertTrue(url_excluded("https://www.youtube.com/watch?v=abcd1234XYZ&t=54", blocked))
        self.assertFalse(url_excluded("https://www.youtube.com/watch?v=abcd1234XYz", blocked))

    def test_denied_redirect_stops_before_a_second_connection(self):
        self.pool.urlopen.side_effect = [response(status=302, Location="/report#detail"), response("hidden")]
        memory = WorkingMemory()
        toolbox = Toolbox(memory.store, Mock(), False, question=f"Never read {FORBIDDEN}.")
        result = self.read(toolbox, memory, "https://example.org/index")
        self.assertTrue(result.failed)
        self.assertEqual(result.error["code"], "access_denied")
        self.assertFalse(memory.get_observations())
        self.connection.assert_called_once()

    def test_search_filters_aliases_and_propagates_policy_to_download_workers(self):
        self.pool.urlopen.side_effect = [response(status=302, Location=FORBIDDEN), response("hidden")]
        models = Mock(max_calls=None, deadline=None, reserve_seconds=0, tool_retries=[])
        models.search_batch.return_value = [
            [Hit("Alias", "https://EXAMPLE.org/report", "", "archive", 1)],
            [Hit("Lead", OTHER, "", "archive", 1)]]
        queries = [prompts.Query(text=text, purpose="Locate schedules.")
                   for text in ("harbor schedules", "ferry departures")]
        models.structured.side_effect = [
            prompts.Intent(target="Last ferry", checks=["Departure"], sources="Schedules", queries=queries),
            prompts.Ranking(decisions=[prompts.Decision(source=1, relevance=3, reason="Official", focus="Time")]),
            prompts.Coverage(checks=[], queries=[])]
        research = WebResearch(models, WorkingMemory().store, f"Never consult {FORBIDDEN}.")
        report = research.run("Last departure")
        candidates = models.structured.call_args_list[1].args[2]["candidates"]
        self.assertEqual([row["url"] for row in candidates], [OTHER])
        self.assertFalse(report.pages)
        self.assertIn("access_denied", report.summary)
        self.assertNotIn(OTHER, report.summary)
        self.connection.assert_called_once_with(OTHER)

    def test_nested_scopes_restrict_only_the_active_call_and_its_child_readers(self):
        body = f'<a href="{FORBIDDEN}">Report</a><a href="{OTHER}">Archive</a>'.encode()
        with restrict_urls(excluded_urls(f"Never read {FORBIDDEN}.")):
            with restrict_urls(excluded_urls(f"Never visit {OTHER}.")):
                self.assertTrue(url_excluded(FORBIDDEN))
                self.assertTrue(url_excluded(OTHER))
            links = webpage.related_links(body, "text/html", "https://library.example/", "index")
            self.assertIn(OTHER, links)
            self.assertNotIn(FORBIDDEN, links)
        self.assertFalse(url_excluded(FORBIDDEN))
        self.assertFalse(url_excluded(OTHER))

    def test_agent_policy_is_cleared_even_when_the_workflow_raises(self):
        for agent_type in (LLMAgent, CodeAgent):
            with self.subTest(agent=agent_type.__name__):
                agent = agent_type(Mock(), default_model="synthetic", search_provider="public")
                self.pool.urlopen.return_value = response("permitted outside this run")

                def load(*_):
                    return webpage.download(FORBIDDEN, limit=500, timeout=3)

                with patch.object(agent, "solve", side_effect=load), self.assertRaises(ToolFailure) as denied:
                    agent(Task("fixture", f"Do not use {FORBIDDEN}."))
                self.assertEqual(denied.exception.code, "access_denied")
                self.assertEqual(load()[0], b"permitted outside this run")
