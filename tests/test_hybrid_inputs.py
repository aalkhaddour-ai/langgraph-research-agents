"""Check how the tools bind model-selected inputs to the original task."""

import unittest
from unittest.mock import Mock, patch

from gaia_agent.agents.planning import _ground_source, initial_lookup
from gaia_agent.agents.planning.archive import RecordedPlan
from gaia_agent.memory import EvidenceStore
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.contracts import PageEvidence, ResearchStep, VideoOptions
from gaia_agent.tools.toolbox import Toolbox


class HybridInputs(unittest.TestCase):
    def test_only_the_question_can_require_a_source_or_url(self):
        question = "Use the supplied diagram to identify the path."
        page = PageEvidence(source_phrase="Visit the catalog", required=True,
                            url="https://example.com/diagram", as_of=None)
        plan = RecordedPlan.model_construct(page=page)
        _ground_source(plan, question)
        self.assertIsNone(plan.page)
        plan.page = page.model_copy(update={"source_phrase": "Use the supplied diagram"})
        _ground_source(plan, question)
        self.assertIsNone(plan.page.url)

    @patch("gaia_agent.tools.toolbox.execute_python", return_value="42")
    def test_stored_script_runs_without_randomness_overrides(self, execute):
        store = EvidenceStore()
        script = "from random import randint\nprint(randint(1, 100))"
        file = store.put("roll.py", script)
        action = ResearchStep(action="execute_python", source=file.id, text="", offset=0, video=None)
        tools = Toolbox(store, Mock(deadline=float(10**12), reserve_seconds=30), True)
        tools.script_id = file.id
        row = tools.run(action, WorkingMemory())
        self.assertFalse(row.failed)
        execute.assert_called_once_with(script, {}, timeout=90)

    def test_caption_lookup_uses_only_an_unambiguous_original_link(self):
        url = "https://example.com/watch?v=K1X-abc1234"
        step = ResearchStep(action="read_captions", source="Clip K1X-abc1234",
                            language="English", text="", offset=0, video=None)
        question = f"What was said in {url}."
        resolved = step.with_question(question)
        self.assertEqual((resolved.source, resolved.language), (url, "en"))
        self.assertEqual(step.with_question(question + " Compare https://example.org/").source, step.source)
        self.assertEqual(step.with_question("Visit https://example.org/").source, step.source)
        regional = step.model_copy(update={"language": "en-GB"})
        self.assertEqual(regional.with_question(question).language, "en-gb")
        swapped = step.model_copy(update={"source": "linked clip", "text": url})
        fixed = swapped.with_question(question)
        self.assertEqual(fixed.source, url)
        self.assertTrue(fixed.text)
        self.assertNotIn(question, fixed.text)
        focus = f"Read the subtitle of {url}."
        embedded = step.model_copy(update={"source": "subtitle analysis", "text": focus})
        fixed = embedded.with_question(question)
        self.assertEqual((fixed.source, fixed.text), (url, focus))
        placeholder = step.model_copy(update={"source": "the linked clip"})
        self.assertEqual(placeholder.with_question(question).source, url)
        other = swapped.model_copy(update={"source": "record 79", "text": "https://other.invalid"})
        self.assertEqual(other.with_question(question).source, "record 79")

    def test_planner_cannot_introduce_a_revision_year(self):
        step = ResearchStep(action="read_wikipedia", source="https://en.wikipedia.org/wiki/Moon",
                            text="Diameter", offset=0, video=None, as_of="2001-12-31")
        plan = dict(approach="research", first_lookup=step.model_dump())
        state = dict(question="What is the diameter?", plan=plan, attachment=None, steps=0)
        toolbox = Mock(page=None, allow_code=False)
        self.assertIsNone(initial_lookup(state, toolbox).as_of)
        state["question"] += " Use the 2001 revision."
        self.assertEqual(initial_lookup(state, toolbox).as_of, "2001-12-31")

    def test_empty_zero_window_keeps_mode_and_comparison(self):
        window = VideoOptions(mode="both", start=0, end=0, fps=30, comparison="across_scenes")
        step = ResearchStep(action="analyze_video", source="file_clip", text="", offset=0, video=window)
        result = step.with_question("What changes?").video
        self.assertEqual((result.mode, result.comparison, result.end), ("both", "across_scenes", None))
        self.assertEqual(window.end, 0)

    def test_video_options_follow_the_selected_view(self):
        """The caller's scope survives even if the question suggests other visual checks."""
        selected = VideoOptions(mode="visual", start=1.5, end=3.0, fps=4, comparison="none")
        step = ResearchStep(action="analyze_video", source="file_clip", text="Read the label.",
                            offset=0, video=selected)
        result = step.with_question("What is the maximum number of colors visible at once?")
        self.assertEqual(result.video, selected)
        self.assertEqual(result.text, "Read the label.")
