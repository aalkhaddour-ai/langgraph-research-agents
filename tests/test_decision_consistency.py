"""Both agents can resolve an interpretation without inventing independent evidence."""

import json
import unittest
from unittest.mock import patch

from gaia_agent.agents.answer_selection import final_input
from gaia_agent.agents.conclusion import ReadingContrast, supported_contrast
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import ArtifactReference, ContextConfig, EvidenceStore, WorkingMemory
from gaia_agent.prompts.shared import CHECK_SUPPORT, selection_instructions
from gaia_agent.tools.contracts import InvestigationConclusion
from tests import test_director_workflows as workflow
from tests.test_director_workflows import AGENTS, action, plan
from tests.test_investigation_conclusion import propose


class DecisionConsistencyTests(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp

    def deliver(self, request):
        body = json.loads(request.content)
        self.instructions.append(body["instructions"])
        return workflow.DirectorTests.deliver(self, request)

    def investigate(self, agent_type, question, report, proposal, selection, *, audio=False):
        self.requests.clear()
        self.instructions = []
        store = EvidenceStore()
        name, mime, reader = ("signal.wav", "audio/wav", "analyze_audio") if audio else (
            "diagram.png", "image/png", "analyze_image")
        artifact = store.put(name, b"fixture", mime=mime)
        self.replies = [
            plan(output_contract=dict(kind="word")),
            action(reader, source=artifact.id, text=question),
            proposal, selection,
        ]
        agent = agent_type(self.client, max_calls=6, answer_mode="final")
        with patch("gaia_agent.tools.toolbox." + reader, return_value=report) as inspect:
            result = agent(Task("fixture", question), store=store,
                           attachments=[ArtifactReference(artifact.id, required=True)])
        inspect.assert_called_once()
        self.assertFalse(self.replies)
        self.assertEqual(agent.last_run["calls"], 4)
        self.assertEqual(agent.last_run["calls_by_role"]["final_decision"], 1)
        self.assertNotIn("answer_evaluator", agent.last_run["calls_by_role"])
        self.assertIn(CHECK_SUPPORT.strip(), self.instructions[-2])
        self.assertIn(CHECK_SUPPORT.strip(), self.instructions[-1])
        self.assertIn("cited_interpretations", self.instructions[-1])
        self.assertNotIn("comparable_readings", self.instructions[-1])
        self.assertFalse(result.metadata["verified"])
        return result, agent.last_run["decision_context"]

    def test_decisive_detail_can_correct_an_inference_in_the_same_reading(self):
        question = "Which way does the route go, east or west?"
        report = "The arrowhead is at the east end. The line appears to point west."
        proposal = propose("west", "e1", justification="The reader interprets the line as westbound.")
        contrast = dict(preferred_id="e1", preferred_excerpt="The arrowhead is at the east end.",
                        competing_id="e1", competing_excerpt="The line appears to point west.",
                        difference="The arrowhead determines the direction of travel.")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                result, context = self.investigate(cls, question, report, proposal, dict(
                    decision="reconcile", answer="east", limitation="none", contrast=contrast,
                    basis="The route runs toward the arrowhead at the east end."))
                self.assertEqual(result.answer, "east")
                self.assertEqual(result.metadata["status"], "best_effort")
                self.assertNotIn("investigation_confidence", result.metadata)
                self.assertEqual(context["correction"]["contrast"], contrast)
                self.assertEqual(context["cited_interpretations"], ["e1"])
                self.assertNotIn("comparable_readings", context)
                self.assertEqual(context["evidence"][0]["text"], report)

    def test_an_observed_detail_can_refute_the_investigators_own_justification(self):
        question = "What sound comes first, a horn or a bell?"
        report = "A horn begins before the bell. Background hiss follows."
        conflicting_claim = "The bell precedes the horn."
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                result, context = self.investigate(
                    cls, question, report, propose("bell", "e1", justification=conflicting_claim),
                    dict(decision="reconcile", answer="horn", limitation="residual",
                         basis="The horn starts before the bell despite the background hiss.",
                         contrast=dict(preferred_id="e1", preferred_excerpt="A horn begins before the bell.",
                                       competing_id="conclusion", competing_excerpt=conflicting_claim,
                                       difference="The proposal reverses the recorded sequence.")), audio=True)
                self.assertEqual(result.answer, "horn")
                self.assertTrue(context["correction"]["accepted"])
                self.assertNotIn("investigation_confidence", result.metadata)

    def test_invented_conflict_cannot_replace_the_proposal_or_its_basis(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                result, context = self.investigate(
                    cls, "What color is the pennant?", "The pennant is violet. Its border is white.",
                    propose("violet", "e1", justification="The background of the pennant is violet."),
                    dict(decision="reconcile", answer="green", basis="Unsupported change.", limitation="none",
                         contrast=dict(preferred_id="e1", preferred_excerpt="The pennant is green.",
                                       competing_id="e1", competing_excerpt="The pennant is violet.",
                                       difference="The newer description changes the color.")))
                self.assertEqual(result.answer, "violet")
                self.assertFalse(context["correction"]["accepted"])
                self.assertNotIn("selection_basis", result.metadata)

    def test_uncertainty_can_stay_while_a_material_conflict_blocks_the_same_proposal(self):
        question = "Which exit is marked open?"
        for cls in AGENTS:
            for report, limitation, basis, answer in (
                ("North is marked open. The sign is faded.", "residual", "Faded but legible.", "North"),
                ("The two active signs disagree.", "conflict", "Neither sign has priority.", ""),
            ):
                with self.subTest(agent=cls.__name__, limitation=limitation):
                    result, context = self.investigate(cls, question, report, propose("North", "e1"), dict(
                        decision="keep", answer="North", limitation=limitation, basis=basis, contrast=None))
                    self.assertEqual(result.answer, answer)
                    self.assertEqual(result.metadata["status"], "best_effort" if answer else "unresolved")
                    self.assertNotIn("correction", context)


class ContrastScopeTests(unittest.TestCase):
    def setUp(self):
        self.memory = WorkingMemory()
        self.state = dict(question="Identify the operating state.", memory=self.memory, attempts=[],
                          steps=2, plan={}, requirements=dict(required_sources=["signal"]))
        self.provenance = dict(origin_id="signal", content_id="revision")
        self.detail = "The switch is open"
        self.inference = "The circuit appears closed"
        self.report = self.detail + ". " + self.inference + "."
        self.conclusion = InvestigationConclusion.model_validate(
            propose("closed", "e1", justification="The switch is described as closed.")["step"]["conclusion"])
        self.contrast = ReadingContrast(preferred_id="e1", competing_id="e1", preferred_excerpt=self.detail,
                                        competing_excerpt=self.inference, difference="An open switch breaks the path.")

    def context(self, **overrides):
        return final_input(self.state | overrides, "closed", "Done", conclusion=self.conclusion)

    def test_two_distinct_visible_passages_are_required(self):
        self.memory.add_observation("analyze_audio", self.report, files=["signal"], provenance=self.provenance)
        context = self.context()
        self.assertTrue(supported_contrast(context, self.contrast))
        for change in (dict(preferred_excerpt="Voltage absent"), dict(competing_excerpt=self.detail),
                       dict(competing_excerpt="open"), dict(preferred_excerpt="The switch",
                                                           competing_excerpt="switch is open"),
                       dict(preferred_excerpt="pen"), dict(preferred_id="e9"), dict(competing_id="e9"),
                       dict(competing_id="conclusion", competing_excerpt="The switch is closed."),
                       dict(difference=" ")):
            with self.subTest(change=change):
                self.assertFalse(supported_contrast(context, self.contrast.model_copy(update=change)))
        context["evidence"][0]["text"] = self.detail + ".\n…\nAn unrelated note."
        self.assertFalse(supported_contrast(context, self.contrast))

    def test_a_recall_neither_confirms_nor_replaces_the_original(self):
        self.memory.add_observation("analyze_audio", self.report, files=["signal"], provenance=self.provenance)
        self.memory.add_observation("get_evidence", self.detail, files=["signal"], provenance=dict(excerpt_of="e1"))
        self.conclusion = self.conclusion.model_copy(update=dict(supporting_observations=["e1", "e2"]))
        context = self.context()
        self.assertEqual(context["cited_interpretations"], ["e1"])
        self.assertNotIn("comparable_readings", context)
        self.assertFalse(supported_contrast(context, self.contrast.model_copy(update=dict(preferred_id="e2"))))
        self.assertTrue(supported_contrast(context, self.contrast))

    def test_identical_readings_keep_the_cited_id_without_creating_a_second_witness(self):
        for _ in range(2):
            self.memory.add_observation("analyze_image", self.report, files=["signal"], provenance=self.provenance)
        self.conclusion = self.conclusion.model_copy(update=dict(supporting_observations=["e2"]))
        context = self.context()
        self.assertEqual(context["cited_interpretations"], ["e2"])
        self.assertNotIn("comparable_readings", context)
        cited = self.contrast.model_copy(update=dict(preferred_id="e2", competing_id="e2"))
        self.assertTrue(supported_contrast(context, cited))
        self.assertFalse(supported_contrast(context, cited.model_copy(update=dict(preferred_id="e1"))))

    def test_repeated_words_with_different_spacing_are_not_a_conflict(self):
        repeated = "The switch   is open"
        self.memory.add_observation("analyze_audio", self.detail + ". " + repeated, files=["signal"],
                                    provenance=self.provenance)
        contrast = self.contrast.model_copy(update=dict(competing_excerpt=repeated))
        self.assertFalse(supported_contrast(self.context(), contrast))

    def test_shortened_view_only_allows_visible_details_from_a_complete_reading(self):
        report = self.report + "\n" + "Noise. " * 1200 + "Hidden claim. " + "Static. " * 1200
        for budget in (900, 20):
            with self.subTest(budget=budget):
                memory = WorkingMemory(context=ContextConfig(role_tokens={"final_decision": budget}))
                memory.add_observation("analyze_audio", report, files=["signal"], provenance=self.provenance)
                context = self.context(memory=memory)
                self.assertEqual(context["correction_readings"], [])
                self.assertEqual(memory.get_observation("e1").text, report)
                if not context["evidence"]:
                    self.assertEqual(budget, 20)
                    self.assertNotIn("cited_interpretations", context)
                    self.assertNotIn("reconcile", selection_instructions(context))
                    continue
                self.assertTrue(context["evidence"][0]["partial"])
                self.assertTrue(supported_contrast(context, self.contrast))
                hidden = self.contrast.model_copy(update={"competing_excerpt": "Hidden claim."})
                self.assertFalse(supported_contrast(context, hidden))

    def test_only_an_active_original_can_support_a_reinterpretation(self):
        for change in (dict(provisional=True), dict(opaque=True), dict(scope="properties"),
                       dict(measurement={"answer": "open"}), dict(result_support={"answer": "closed"}),
                       dict(excerpt_of="previous"), dict(discovered_by="web_search"), dict(origin_id="other")):
            with self.subTest(change=change):
                memory = WorkingMemory()
                memory.add_observation("analyze_audio", self.report, files=[change.get("origin_id", "signal")],
                                       provenance=self.provenance | change)
                self.assertNotIn("cited_interpretations", self.context(memory=memory))
        self.memory.add_observation("analyze_audio", self.report, files=["signal"], provenance=self.provenance)
        for change in (dict(arithmetic=True), dict(program=True), dict(web_search=True),
                       dict(named_sources=["recording"]), dict(evidence_need="properties")):
            with self.subTest(change=change):
                self.assertNotIn("cited_interpretations", self.context(requirements=change))
        self.memory.reject_observation("e1", "Superseded")
        self.assertNotIn("cited_interpretations", self.context())
