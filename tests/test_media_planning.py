"""Check first-step selection in both graphs without media downloads or model calls."""

import unittest
from types import SimpleNamespace

from gaia_agent.agents.planning import Plan, _ground_source, initial_lookup
from tests.planning_fixture import configured_recording
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.contracts import ResearchStep
from gaia_agent.tools.failures import operation_keys


class MediaPlanningTests(unittest.TestCase):
    clip = "https://youtu.be/aBcDef_-123"

    def lookup(self, tool, source, *, video=None):
        state = dict(question=f"What changed in {self.clip}?", steps=0, attachment=None,
                     memory=WorkingMemory(), attempts=[])
        plan = Plan(understanding=dict(domains=["media"], goal="Compare observations",
                    terms=[], constraints=[], missing=[]), approach="inspect", difficulty="medium",
                    objective="Inspect the source", actions=4,
                    first_lookup=dict(action=tool, text="Check the change", source=source,
                                      offset=0, video=video))
        toolbox = SimpleNamespace(allow_code=False, tried={})
        state["plan"] = configured_recording(plan, state, toolbox)
        self.missing = state["plan"]["understanding"]["open_questions"]
        return initial_lookup(state, toolbox)

    def test_no_lookup_or_evidence_is_inferred_from_the_task(self):
        # Even a familiar question shape may call for a different method.
        for question in (
            f'What does Lee say in response to "Are you ready?" at {self.clip}?',
            "Who nominated the featured article in May?",
            "How many films did Lee direct between 1990 and 1999? You may use Wikipedia.",
            "Which property holds?\n| x | y |\n|---|---|\n| a | b |",
        ):
            state = dict(question=question, steps=0, attachment=None, memory=WorkingMemory(), attempts=[])
            plan = Plan(understanding=dict(domains=["example"], goal="Interpret", terms=[],
                        constraints=[], missing=[]), approach="reason", difficulty="simple",
                        objective="Check givens", actions=2)
            toolbox = SimpleNamespace(allow_code=False, tried={})
            state["plan"] = configured_recording(plan, state, toolbox)
            self.assertIsNone(initial_lookup(state, toolbox))
            self.assertFalse(state["memory"].entries)
            self.assertIsNone(toolbox.page)
            self.assertIsNone(state["plan"]["count_label"])

    def test_bad_dependencies_cannot_create_cycles_or_force_operations(self):
        state = dict(question="Compare totals", steps=0, attachment=None, memory=WorkingMemory(), attempts=[])
        goals = [dict(target="Total", depends_on=[1, 2], evidence="Ledger rows", method="Add"),
                 dict(target="Difference", depends_on=[0, 1, 1, 9], evidence="Totals", method="Subtract")]
        plan = Plan(understanding=dict(domains=["Arithmetic"], goal="Compare", terms=[],
                                      constraints=[], missing=[]), approach="compute", difficulty="medium",
                    objective="Check totals", actions=3, subgoals=goals)
        toolbox = SimpleNamespace(allow_code=True, tried={})
        state["plan"] = configured_recording(plan, state, toolbox)
        self.assertEqual([g["depends_on"] for g in state["plan"]["subgoals"]], [[], ["g1"]])
        self.assertIsNone(initial_lookup(state, toolbox))
        self.assertFalse(state["memory"].entries)

    def test_preserve_the_chosen_reader_and_video_window(self):
        video = dict(start=12, end=20, fps=4, mode="visual", comparison="fine_distinctions")
        step = self.lookup("analyze_video", self.clip, video=video)
        self.assertEqual((step.video.start, step.video.end), (12, 20))
        self.assertEqual(step.video.comparison, "fine_distinctions")
        page = self.lookup("retrieve_webpage", self.clip, video=video)
        self.assertEqual(page.action, "retrieve_webpage")
        self.assertIsNone(page.video)

    def test_plan_cannot_make_an_invented_url_or_date_mandatory(self):
        url = "https://example.org/manual"
        question = "Use the manual."
        page = SimpleNamespace(url=url, required=True, source_phrase="manual", as_of="2020-01-01")
        plan = SimpleNamespace(page=page, count_label="parts")
        _ground_source(plan, question)
        self.assertIsNone(page.url)
        self.assertIsNone(page.as_of)
        self.assertIsNone(plan.count_label)
        page.url = url
        _ground_source(plan, question + " Refer to " + url)
        self.assertEqual(page.url, url)

    def test_nonvisual_and_external_lookups_are_still_available(self):
        for tool in ("inspect_metadata", "read_captions", "analyze_audio", "web_search"):
            self.assertEqual(self.lookup(tool, self.clip if tool != "web_search" else "").action, tool)
            self.assertFalse(self.missing)

    def test_replan_avoids_a_failed_track_alias_but_allows_other_tracks(self):
        step = ResearchStep(action="analyze_audio", source=self.clip, text="Speech?", offset=0, video=None)
        _, resource = operation_keys(step)
        memory = WorkingMemory()
        failed = memory.add(step.action, "No audio", error={"code": "no_audio"})
        toolbox = SimpleNamespace(allow_code=True, tried={resource: failed.id})
        step.source = "https://www.youtube.com/watch?v=aBcDef_-123"
        step.text = "Which words were spoken?"
        plan = dict(approach="inspect", first_lookup=step.model_dump())
        state = dict(question="What happened?", steps=2, attachment=None, plan=plan, memory=memory)
        self.assertIsNone(initial_lookup(state, toolbox))
        plan["first_lookup"]["action"] = "read_captions"
        self.assertEqual(initial_lookup(state, toolbox).action, "read_captions")

    def test_failed_search_needs_new_keywords_on_replan(self):
        memory = WorkingMemory()
        failed = memory.add("web_search", "No hits", error={"code": "not_found"})
        step = ResearchStep(action="web_search", source="", text="clip credits", offset=0, video=None)
        key, _ = operation_keys(step)
        toolbox = SimpleNamespace(allow_code=True, tried={key: failed.id})
        plan = dict(approach="research", first_lookup=step.model_dump())
        state = dict(question="Who directed it?", steps=2, attachment=None, plan=plan, memory=memory)
        self.assertIsNone(initial_lookup(state, toolbox))
        plan["first_lookup"]["text"] = "official director biography"
        self.assertEqual(initial_lookup(state, toolbox).action, "web_search")
