"""Constrain source identity on a retry without deciding which reading supports the claim."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from openai.lib._pydantic import to_strict_json_schema

from gaia_agent.agents.director import Director
from gaia_agent.agents.llm.state import Action
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import WorkingMemory
from gaia_agent.tools.capabilities import CapabilityRegistry
from tests import test_action_surface as surface
from tests import test_director_workflows as workflow
from tests.test_director_workflows import AGENTS, action, read
from tests.test_named_sources import reading_plan


def id_field(schema):
    match = to_strict_json_schema(schema)["$defs"]["SourceMatch"]
    return match["properties"]["evidence_id"]


class SharedRetry(unittest.TestCase):
    setUp = surface.ActionSurfaceTests.setUp
    respond = surface.ActionSurfaceTests.respond
    run_script = surface.ActionSurfaceTests.run_script

    def test_only_submission_ids_change_after_a_rejected_link(self):
        title = "Garden Schedule"
        question = f"Read the {title}. Which gate opens on Sunday?"
        pages = [b"Sunday: West", b"Garden Schedule. Saturday: East", b"Garden Schedule. Sunday: West"]
        for agent in AGENTS:
            for mode in ("direct", "final"):
                with self.subTest(agent=agent.__name__, mode=mode), patch(
                        "gaia_agent.tools.sources.fetch_url", side_effect=[
                            (body, f"page{i}.txt", "text/plain") for i, body in enumerate(pages)]) as fetch:
                    submit = "finish" if agent is workflow.LLMAgent else "evaluate"
                    proposal = action(submit, text="West", source_matches=[dict(source=title, evidence_id="e1")])
                    correction = action(submit, text="West", source_matches=[dict(source=title, evidence_id="e3")])
                    replies = [reading_plan(title, question), *(read(f"https://example.org/p{i}") for i in range(3)),
                               proposal, correction]
                    if mode == "final":
                        replies.append(dict(decision="keep", answer="West", basis="Sunday opening."))
                    run = self.run_script(agent, replies, question=question, answer_mode=mode)
                    initial, _, original = self.requests[4]
                    retry, _, corrected = self.requests[5]
                    self.assertNotIn("enum", id_field(initial))
                    self.assertEqual(id_field(retry)["enum"], ["e2", "e3"])
                    self.assertEqual(original["evidence"], corrected["evidence"])
                    self.assertEqual(initial.variants.keys(), retry.variants.keys())
                    self.assertEqual(initial.caller_role, retry.caller_role)
                    for label in {"finish", "evaluate"}.intersection(retry.variants):
                        with self.assertRaises(ValueError):
                            retry.model_validate(action(label, text="West", source_matches=[
                                dict(source=title, evidence_id="e1")]))
                    self.assertEqual(retry.model_validate(read("https://example.org/p4")).action, "read_file")
                    self.assertEqual(run["answer"], "West")
                    self.assertEqual(fetch.call_count, 3)
                    if mode == "final":
                        self.assertEqual(self.requests[6][2]["source_matches"], [dict(source=title, evidence_id="e3")])


class InvalidReplyRecovery(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_ineligible_replay_still_needs_a_fresh_valid_choice(self):
        title = "Market Calendar"
        question = f"Consult the {title}. Which day is closed?"
        wrong = action("evaluate", text="Friday", source_matches=[dict(source=title, evidence_id="e1")])
        correct = action("evaluate", text="Friday", source_matches=[dict(source=title, evidence_id="e2")])
        for agent in AGENTS:
            with self.subTest(agent=agent.__name__), patch("gaia_agent.tools.sources.fetch_url", side_effect=[
                    (b"Closed Friday", "notes.txt", "text/plain"),
                    (b"Market Calendar. Closed Friday", "calendar.txt", "text/plain")]) as fetch:
                self.requests.clear()
                self.replies = [reading_plan(title, question), read("https://example.org/a"),
                                read("https://example.org/b"), wrong, wrong, correct]
                result = agent(self.client, max_calls=9, answer_mode="direct")(Task("calendar", question))
                self.assertEqual(result.answer, "Friday")
                self.assertEqual(fetch.call_count, 2)
                self.assertFalse(self.replies)
                for _, request in self.requests[-2:]:
                    self.assertIn("e2", request["citation_rule"])
                    self.assertNotIn("e1", request["citation_rule"])


class RetryEligibility(unittest.TestCase):
    def setUp(self):
        tools = SimpleNamespace(allow_code=False, disabled_features=set(), _dispatch=lambda *_: None,
                                searches=[], read_limits={})
        tools.capabilities = CapabilityRegistry(tools)
        self.director = Director(None, tools)
        self.title = "Station Manual"
        self.memory = WorkingMemory(question="Consult the Station Manual.")
        self.state = dict(question=self.memory.question, memory=self.memory, attempts=[], stalled=1,
                          outcome="stalled", requirements=dict(named_sources=[self.title]))

    def add(self, text, **fields):
        return self.memory.add_observation(
            "retrieve_webpage", text, urls=["https://example.org/manual"], **fields)

    def request(self):
        return self.director._action_request(self.state, "director", "", Action)

    def test_visible_offsets_are_not_mistaken_for_original_spans_and_stale_ids_are_removed(self):
        old = self.add(self.title)
        self.add("New notice", supersedes=old.id)
        self.add(self.title, provenance=dict(scope="search"))
        self.add(self.title, provenance=dict(provisional=True))
        self.add(self.title, provenance=dict(source_spans=[dict(text="No heading")]))
        current = self.add(self.title, provenance=dict(source_spans=[dict(text=self.title, start=0, end=14)]))
        _, context, restricted = self.request()
        self.assertEqual(id_field(restricted)["const"], current.id)
        row = next(item for item in context["evidence"] if item.get("id") == current.id)
        self.assertNotIn("text", row["provenance"]["source_spans"][0])
        self.state["outcome"] = "observed"
        self.assertEqual(id_field(self.request()[2])["type"], "string")

    def test_each_requested_edition_must_be_present_and_visible(self):
        self.state["requirements"]["source_qualifiers"] = {self.title: ["edition 2", "edition 4"]}
        self.add(self.title + " edition 2")
        self.assertEqual(id_field(self.request()[2])["type"], "string")
        self.add(self.title + " edition 4")
        _, context, narrow = self.request()
        self.assertEqual(id_field(narrow)["enum"], ["e1", "e2"])
        visible = context["evidence"]
        self.assertFalse(self.director._title_retry_ids(self.state, visible[1:]))
        self.assertFalse(self.director._title_retry_ids(self.state, [dict(visible[0], partial=True), visible[1]]))

    def test_leave_descriptions_multiple_sources_and_review_unchanged(self):
        self.add(self.title)
        for additional in (dict(described_sources=[self.title]), dict(named_sources=[self.title, "Schedule"]),
                           dict(source_identifiers={self.title: [["Stop", "7"]]})):
            self.state["requirements"] = dict(named_sources=[self.title]) | additional
            self.assertEqual(id_field(self.request()[2])["type"], "string")
        self.state["requirements"] = dict(named_sources=[self.title])
        self.director.answer_mode = "review"
        self.assertNotIn("SourceMatch", to_strict_json_schema(self.request()[2])["$defs"])

    def test_budget_clipping_keeps_the_ordinary_request_without_a_second_summarization(self):
        self.add(self.title)
        findings = self.memory.context.findings

        def limit_retry(role, **options):
            if "const" in id_field(options["schema"]):
                self.assertFalse(options["summarize"])
                options["token_budget"] = 1
            return findings(role, **options)

        with patch.object(self.memory.context, "findings", side_effect=limit_retry) as project:
            _, context, permitted = self.request()
        self.assertEqual(project.call_count, 2)
        self.assertNotIn("citation_rule", context)
        self.assertEqual(id_field(permitted)["type"], "string")
        self.assertEqual(context["evidence"][0]["id"], "e1")
