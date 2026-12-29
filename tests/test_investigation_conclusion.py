"""Both workflows distinguish residual uncertainty from an unanswered requirement."""

import unittest
from unittest.mock import patch

from gaia_agent.agents.answer_selection import final_input
from gaia_agent.agents.conclusion import support_issue
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import ArtifactReference, EvidenceStore, WorkingMemory
from gaia_agent.tools.contracts import InvestigationConclusion
from tests import test_director_workflows as workflow
from tests.test_director_workflows import AGENTS, action, plan, read


def propose(answer, *ids, confidence="high", justification="The observations agree.", uncertainty=()):
    return action("evaluate", text=answer, conclusion=dict(
        confidence=confidence, justification=justification, supporting_observations=list(ids),
        remaining_uncertainties=list(uncertainty)))


class ConclusionTests(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def run_task(self, cls, question, records, steps, *, output="integer"):
        self.requests.clear()
        store = EvidenceStore()
        sources = [store.put(f"record-{i}.txt", text) for i, text in enumerate(records)]
        self.replies = [plan(output_contract={"kind": output}), *(read(f.id) for f in sources), *steps]
        # A blocked step still needs the ordinary request slot before the protected final call.
        reserve = int("step" in steps[-1])
        agent = cls(self.client, max_calls=max(3, len(self.replies) + reserve), answer_mode="final")
        prediction = agent(Task("case", question), store=store,
                           attachments=[ArtifactReference(f.id, required=True) for f in sources])
        self.assertFalse(self.replies)
        return prediction, agent.last_run, self.requests[-1][1]

    def test_receipt_is_not_a_proposal_and_a_material_gap_returns_for_investigation(self):
        question = "Which gate is active according to the final notice?"
        for cls in AGENTS:
            for mode in ("direct", "final", "review"):
                with self.subTest(agent=cls.__name__, mode=mode):
                    self.requests.clear()
                    store = EvidenceStore()
                    draft = store.put("provisional.txt", "Preliminary assignment is west. Await a final notice.")
                    notice = store.put("update.txt", "Final notice. The active gate is east.")
                    uncertain = propose("west", "e1", justification="Only a preliminary assignment is available.")
                    uncertain["step"]["conclusion"]["evidence_status"] = "insufficient"
                    supported = propose("east", "e2", justification="The final notice names east.")
                    supported["step"]["conclusion"]["evidence_status"] = "sufficient"
                    self.replies = [plan(), read(draft.id), uncertain, read(notice.id), supported]
                    if mode == "final":
                        self.replies.append(dict(decision="keep", answer="east", basis="Final notice."))
                    if mode == "review":
                        from tests.test_code_agent import assessment
                        self.replies.append(assessment(ids=["e2"]))
                    agent = cls(self.client, answer_mode=mode)
                    result = agent(Task("revised", question), store=store, attachments=[draft.id, notice.id])
                    self.assertFalse(self.replies)
                    self.assertEqual(result.answer, "east")
                    first = self.requests[2][1]["last_operation"]
                    self.assertEqual(first["status"], "success")
                    self.assertEqual(first["artifact_ids"], [draft.id])
                    self.assertNotIn("result", first)
                    self.assertIn("material gap", str(self.requests[3][1]))
                    self.assertEqual(self.requests[4][1]["last_operation"]["artifact_ids"], [notice.id])
                    self.assertTrue(all(attempt["candidate"] == "east" for attempt in agent.last_run["attempts"]))

    def test_supported_finding_and_limits_survive_the_handoff(self):
        question = "What was the highest load recorded by the meter? Return an integer."
        records = ["Readings by hour: 5, 19, 12. The device does not log continuously."]
        reason = "The maximum recorded load is the second reading."
        limits = ["Unrecorded fluctuations are possible."]
        for cls in AGENTS:
            for decision in ("keep", "unresolved"):
                with self.subTest(agent=cls.__name__, decision=decision):
                    proposal = propose("19", "e1", justification=reason, uncertainty=limits)
                    result, run, context = self.run_task(cls, question, records, [
                        proposal, dict(decision=decision, limitation="residual", basis=limits[0],
                                       answer="19" if decision == "keep" else "")])
                    self.assertEqual(context["proposal"], "19")
                    self.assertEqual(context["conclusion"], proposal["step"]["conclusion"])
                    self.assertTrue(context["allow_best_effort"])
                    self.assertEqual(result.answer, "19")
                    self.assertEqual(result.metadata["investigation_confidence"], "high")
                    self.assertEqual(result.metadata["remaining_uncertainties"], limits)
                    self.assertEqual(result.metadata["status"], "best_effort")
                    self.assertFalse(result.metadata["verified"])
                    self.assertEqual(run["calls_by_role"]["final_decision"], 1)
                    self.assertNotIn("answer_evaluator", run["calls_by_role"])

    def test_confidence_cannot_supply_a_missing_or_conflicting_fact(self):
        question = "How many packages did the courier actually deliver? Use the log."
        for cls in AGENTS:
            for limitation, text, gap in (
                ("missing", "Expected 12. No delivery report.", "Only an estimate is available."),
                ("conflict", "Delivery report 12. Amended report 9, authority disputed.",
                 "Reports disagree on the actual total.")):
                with self.subTest(agent=cls.__name__, limitation=limitation):
                    result, run, context = self.run_task(cls, question, [text], [
                        propose("12", "e1"), dict(decision="unresolved", limitation=limitation,
                                                  answer="", basis=gap)])
                    self.assertEqual(result.answer, "")
                    self.assertEqual(result.metadata["status"], "unresolved")
                    self.assertIn(gap, result.metadata["gaps"])
                    self.assertNotIn("investigation_confidence", result.metadata)
                    self.assertEqual(run["decision_context"]["limitation"], limitation)

    def test_confidence_does_not_follow_a_correction(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                result, run, _ = self.run_task(cls, "How many were delivered?", ["Delivered 27."], [
                    propose("72", "e1"), dict(decision="correct", limitation="none", answer="27",
                                              basis="Transposed digits.", reference="e1", quote="Delivered 27.")])
                self.assertEqual(result.answer, "27")
                self.assertNotIn("investigation_confidence", result.metadata)
                self.assertTrue(run["decision_context"]["correction"]["accepted"])

    def test_invalid_support_is_repaired_inside_the_investigation(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                result, run, context = self.run_task(cls, "Which pier is open?", ["Open pier: East."], [
                    propose("West", "e88"), propose("East", "e1", confidence="medium"),
                    dict(decision="keep", limitation="none", answer="East", basis="Identified by the notice.")],
                    output="word")
                self.assertEqual(result.answer, "East")
                self.assertEqual(context["conclusion"]["supporting_observations"], ["e1"])
                self.assertEqual(result.metadata["investigation_confidence"], "medium")
                self.assertNotIn("e88", str(context))
                self.assertEqual(run["calls_by_role"]["final_decision"], 1)

    def test_budget_can_end_after_readings_before_a_proposal(self):
        question = "Using both logs, how many more units arrived than left? Return an integer."
        for cls in AGENTS:
            for quote, expected in (("Units out 4.", "14"), ("Units out 9.", "")):
                with self.subTest(agent=cls.__name__, quote=quote):
                    result, run, context = self.run_task(cls, question, ["Units in 18.", "Units out 4."], [
                        dict(decision="synthesize", limitation="none", answer="14", basis="18 minus 4.",
                             inputs=[dict(reference="e1", quote="Units in 18."),
                                     dict(reference="e2", quote=quote)])])
                    self.assertNotIn("proposal", context)
                    self.assertEqual(result.answer, expected)
                    self.assertFalse(result.metadata["verified"])
                    self.assertEqual(run["calls_by_role"]["final_decision"], 1)

    def test_interpretations_can_be_reconciled_without_an_invented_source_quote(self):
        question = "Which team is leading in the attached image? Give its color."
        reports = ["Blue looks ahead by lane position.", "Red has passed the finish marker. Blue is short of it."]
        comparison = dict(preferred_id="e2", preferred_excerpt="Red has passed the finish marker.",
                          competing_id="e1", competing_excerpt="Blue looks ahead by lane position.",
                          difference="Position relative to the finish marker resolves the perspective.")
        for cls in AGENTS:
            for change in ({}, {"preferred_excerpt": "Red won the race."}, {"competing_id": "e2"},
                           {"competing_excerpt": "Blue is short of it."}, {"difference": ""}):
                with self.subTest(agent=cls.__name__, change=change):
                    self.requests.clear()
                    store = EvidenceStore()
                    photo = store.put("race.png", b"fixture", mime="image/png")
                    self.replies = [
                        plan(output_contract=dict(kind="word")),
                        action("analyze_image", source=photo.id, text="Identify the team in front."),
                        action("analyze_image", source=photo.id, text="Check positions against the finish marker."),
                        propose("Blue", "e1"),
                        dict(decision="reconcile", answer="Red", basis="Only Red crossed the marker.",
                             limitation="residual", contrast=comparison | change)]
                    agent = cls(self.client, max_calls=9, answer_mode="final")
                    with patch("gaia_agent.tools.toolbox.analyze_image", side_effect=reports):
                        result = agent(Task("race", question), store=store,
                                       attachments=[ArtifactReference(photo.id, required=True)])
                    self.assertFalse(self.replies)
                    self.assertEqual(self.requests[-1][1]["comparable_readings"], [["e1", "e2"]])
                    self.assertEqual(result.answer, "Blue" if change else "Red")
                    self.assertEqual(result.metadata["status"], "best_effort")
                    self.assertFalse(result.metadata["verified"])
                    self.assertEqual("investigation_confidence" in result.metadata, bool(change))
                    self.assertEqual(agent.last_run["decision_context"]["correction"]["accepted"], not change)
                    self.assertEqual(agent.last_run["calls_by_role"]["final_decision"], 1)

    def test_recalled_or_unrelated_material_cannot_create_a_second_interpretation(self):
        for changes in (dict(origin_id="other"), dict(content_id="revision"), dict(provisional=True),
                        dict(excerpt_of="e1"), dict(opaque=True), dict(scope="receipt"),
                        dict(measurement={"answer": "low"}), {}):
            with self.subTest(changes=changes):
                memory = WorkingMemory()
                state = dict(question="Identify the pitch of the note.", attempts=[], memory=memory,
                             steps=2, plan={}, requirements=dict(required_sources=["signal"]))
                provenance = dict(origin_id="signal", content_id="version")
                memory.add_observation("analyze_audio", "Sounds low.", files=["signal"], provenance=provenance)
                memory.add_observation("analyze_audio", "Sounds high." if changes else "Sounds low.", files=["signal"],
                                       provenance=provenance | changes)
                claim = InvestigationConclusion.model_validate(propose("low", "e1")["step"]["conclusion"])
                context = final_input(state, "low", "Done", conclusion=claim)
                self.assertNotIn("comparable_readings", context)

    def test_missing_essential_value_stops_investigation_without_a_guess(self):
        question = "Report the final certified length from the log."
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                result, run, _ = self.run_task(cls, question, ["Proposed length 52. Survey incomplete."], [
                    action("blocked", text="The log has no certified length and is the only permitted source.")])
                self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                self.assertIn("certified length", result.metadata["gaps"])
                self.assertNotIn("final_decision", run["calls_by_role"])

    def test_a_further_reading_can_resolve_a_gap_before_selection(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                result, run, context = self.run_task(
                    cls, "Using both logs, identify the assigned inspector.", [
                        "Inspection A6, inspector pending. See the latest assignment register.",
                        "Register revision B. Inspection A6 assigned to Liu."], [
                        propose("Liu", "e1", "e2", justification="The register assigns the matching inspection."),
                        dict(decision="keep", answer="Liu", limitation="none", basis="Same inspection ID.")],
                    output="word")
                self.assertEqual(result.answer, "Liu")
                self.assertEqual(result.metadata["status"], "unreviewed")
                self.assertEqual(context["conclusion"]["supporting_observations"], ["e1", "e2"])
                self.assertEqual(run["calls_by_role"]["final_decision"], 1)

    def test_proposal_cannot_relax_existing_correction_rules(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                result, run, context = self.run_task(
                    cls, "Which fabric is in stock, linen or wool?", ["Available fabric: wool."], [
                        propose("wool", "e1"), dict(decision="correct", limitation="none", answer="linen",
                            reference="question", quote="linen or wool", basis="First option.")], output="word")
                self.assertTrue(context["allow_best_effort"])
                self.assertEqual(result.answer, "wool")
                self.assertFalse(run["decision_context"]["correction"]["accepted"])

    def test_only_live_readings_count_toward_mandatory_inputs(self):
        memory = WorkingMemory()
        state = dict(question="Compare the status in the manifests.", memory=memory, attempts=[], steps=3, plan={},
                     requirements={"required_sources": ["a", "b"]})
        first = memory.add("read_file", "Active", files=["a"], provenance=dict(whole_file=True))
        second = memory.add("read_file", "Inactive", files=["b"], provenance=dict(whole_file=True))
        receipt = memory.add("download", "Retrieved b", files=["b"], provenance=dict(scope="receipt"))

        def claim(*ids):
            return InvestigationConclusion.model_validate(propose("changed", *ids)["step"]["conclusion"])

        for ids, allowed in (([first.id], False), ([first.id, second.id], True)):
            context = final_input(state, "changed", "inspection complete", conclusion=claim(*ids))
            self.assertEqual(context["allow_best_effort"], allowed)
        self.assertTrue(support_issue(state, claim(receipt.id)))
        memory.reject_observation(second.id, "The entry has been superseded.")
        self.assertTrue(support_issue(state, claim(first.id, second.id)))
        context = final_input(state, "changed", "inspection complete", conclusion=claim(first.id, second.id))
        self.assertFalse(context["allow_best_effort"])
