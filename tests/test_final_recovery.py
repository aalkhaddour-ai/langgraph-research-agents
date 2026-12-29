"""A disrupted final turn cannot upgrade a guess to an answer in either workflow."""

import json
import unittest
from unittest.mock import patch

import httpx

from gaia_agent.agents.conclusion import can_retain_conclusion
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import ArtifactReference, EvidenceStore, WorkingMemory
from gaia_agent.memory.recorder import ExecutionRecorder
from gaia_agent.tools.failures import ToolUnavailable
from tests import test_director_workflows as workflow
from tests.test_director_workflows import AGENTS, action, plan, read
from tests.test_model_recovery import reply


class FinalRecoveryTests(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp

    def deliver(self, request):
        if self.replies and isinstance(self.replies[0], httpx.Response):
            self.requests.append(("interrupted", json.loads(request.content)["input"]))
            return self.replies.pop(0)
        return workflow.DirectorTests.deliver(self, request)

    @staticmethod
    def incomplete():
        return httpx.Response(200, json=reply(status="incomplete", reason="max_output_tokens"))

    def run_case(self, cls, *, evidence_status=None, content="Dispatch register: 0 sent.", value="0",
                 references=("e1",), responses=None, confidence="high", limitations=()):
        store = EvidenceStore()
        file = store.put("dispatch.txt", content)
        support = dict(justification="Use the register entry.", confidence=confidence,
                       supporting_observations=list(references), remaining_uncertainties=list(limitations))
        if evidence_status is not None:
            support["evidence_status"] = evidence_status
        proposal = action("evaluate", text=value, conclusion=support)
        self.replies = [plan(output_contract={"kind": "integer"}), read(file.id), proposal,
                        *(responses or [self.incomplete()])]
        agent = cls(self.client, max_calls=len(self.replies), answer_mode="final")
        result = agent(Task("case", "According to the register how many orders were sent? Return an integer."),
                       store=store, attachments=[ArtifactReference(file.id, required=True)])
        self.assertFalse(self.replies)
        return result, agent.last_run

    def test_incomplete_cannot_promote_an_unassessed_draft(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                result, run = self.run_case(cls, content="Requested 14. Dispatch entry absent.", value="14")
                self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                self.assertEqual(result.metadata["selection_failure"], "incomplete")
                self.assertEqual(run["calls_by_role"]["final_decision"], 1)

    def test_interruption_requires_an_account_of_uncertainty_in_cited_support(self):
        record = ExecutionRecorder.record

        def flag_unreadable_column(recorder, tool, text, **details):
            if tool == "read_file":
                details["uncertainty"] = "One column heading is unreadable."
            return record(recorder, tool, text, **details)

        note = "The unreadable heading belongs to returns. Dispatches are clearly labeled."
        with patch.object(ExecutionRecorder, "record", flag_unreadable_column):
            for cls in AGENTS:
                for limits, expected in (([], ""), (["  "], ""), ([note], "7")):
                    with self.subTest(agent=cls.__name__, limitations=limits):
                        result, run = self.run_case(cls, content="Dispatch register: 7 sent.", value="7",
                                                    evidence_status="sufficient", limitations=limits)
                        self.assertTrue(run["memory"].get_observation("e1").uncertainty)
                        self.assertEqual(result.answer, expected)
                        self.assertFalse(result.metadata["verified"])
                        self.assertEqual(result.metadata["status"], "best_effort" if expected else "unresolved")
                # This restriction applies only if the selector never completed.
                reply_data = dict(decision="keep", answer="7", basis=note, limitation="none")
                kept, _ = self.run_case(cls, content="Dispatch register: 7 sent.", value="7",
                                        evidence_status="sufficient", responses=[reply_data])
                self.assertEqual(kept.answer, "7")

    def test_only_linked_uncertainties_affect_interrupted_selection(self):
        memory = WorkingMemory()
        clear = memory.add_observation("sensor", "Panel A is running.")
        disputed = memory.add_observation("log", "Panel B", uncertainty="Some entries are unreadable.")
        conclusion = dict(evidence_status="sufficient", justification="Panel A is marked active.",
                          supporting_observations=[clear.id], remaining_uncertainties=[])
        context = dict(proposal="active", conclusion=conclusion, allow_best_effort=True)
        state = dict(memory=memory)
        self.assertTrue(can_retain_conclusion(state, context))
        with_input = dict(context, audited_program=dict(answer="active", references=[disputed.id]))
        self.assertFalse(can_retain_conclusion(state, with_input))
        with_source = dict(context, source_matches=[dict(evidence_id=disputed.id)])
        self.assertFalse(can_retain_conclusion(state, with_source))

    def test_incomplete_can_retain_only_an_attested_grounded_conclusion(self):
        for cls in AGENTS:
            for status, refs, expected in (("sufficient", ("e1",), "0"), ("qualified", ("e1",), "0"),
                                           ("sufficient", (), ""), (None, ("e1",), "")):
                with self.subTest(agent=cls.__name__, status=status, refs=refs):
                    result, run = self.run_case(cls, evidence_status=status, references=refs)
                    self.assertEqual(result.answer, expected)
                    self.assertEqual(result.metadata["status"], "best_effort" if expected else "unresolved")
                    self.assertFalse(result.metadata["verified"])
                    self.assertEqual(run["decision_context"]["selection_failure"], "incomplete")

    def test_incomplete_retries_once_when_funded_and_respects_the_recovered_decision(self):
        for cls in AGENTS:
            for terminal in (dict(decision="unresolved", answer="", limitation="conflict", basis="Conflicting entries."),
                             self.incomplete()):
                with self.subTest(agent=cls.__name__, terminal=type(terminal).__name__):
                    result, run = self.run_case(cls, evidence_status="sufficient",
                                                responses=[self.incomplete(), terminal])
                    self.assertEqual(run["calls_by_role"]["final_decision"], 2)
                    self.assertEqual(run["retries"], ["final_decision"])
                    if isinstance(terminal, dict):
                        self.assertEqual(result.answer, "")
                        self.assertIn("Conflicting entries", result.metadata["gaps"])
                        self.assertNotIn("selection_failure", result.metadata)
                    else:
                        self.assertEqual(result.answer, "0")
                        self.assertEqual(result.metadata["status"], "best_effort")

    def test_refusal_or_invalid_response_cannot_be_used_as_approval(self):
        for cls in AGENTS:
            for invalid in (reply(refusal=True), reply("not JSON")):
                with self.subTest(agent=cls.__name__, output=invalid["output"][0]["content"][0]["type"]):
                    result, _ = self.run_case(cls, evidence_status="sufficient",
                                              responses=[httpx.Response(200, json=invalid)])
                    self.assertEqual(result.answer, "")
                    self.assertEqual(result.metadata["selection_failure"], "invalid_response")

    def test_terminal_quota_is_an_outage_even_with_strong_evidence(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                quota = httpx.Response(429, json={"error": {"code": "insufficient_quota", "message": "limit"}})
                with self.assertRaises(ToolUnavailable) as stopped:
                    self.run_case(cls, evidence_status="sufficient", responses=[quota])
                self.assertEqual(stopped.exception.code, "insufficient_quota")

    def test_unavailable_last_turn_can_preserve_a_supported_answer_without_verification(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                failure = httpx.Response(503, json={"error": {"message": "private"}})
                result, run = self.run_case(cls, evidence_status="qualified", responses=[failure])
                self.assertEqual(result.answer, "0")
                self.assertEqual(result.metadata["status"], "best_effort")
                self.assertNotIn("private", str(result.metadata))
                self.assertEqual(run["decision_context"]["selection_failure"], "http_503")
