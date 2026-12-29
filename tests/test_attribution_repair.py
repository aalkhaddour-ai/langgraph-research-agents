"""Use the same attribution boundary for direct and program-led reviews."""

import json
import os
import unittest
from unittest.mock import Mock, patch

from gaia_agent.agents.contracts import Assessment
from gaia_agent.agents.review import assess, review_candidate
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import ArtifactReference, EvidenceStore
from tests.test_code_agent import assessment
from tests.test_director_workflows import AGENTS, action, plan


LINE = "Ferry service | Berth C"
QUESTION = "Which berth serves the ferry?"


def observation(**fields):
    return dict(id="e1", files=["timetable"], tool="read_document", text="Ferry terminal\n" + LINE,
                provenance=dict(extracted_text=True)) | fields


def verdict(*quotes, ids=("e1",), **fields):
    return Assessment.model_validate(assessment(ids=ids) | dict(
        derived_answer="C", grade="proven",
        fact_checks=[dict(fact="The ferry uses berth C.", basis="given", references=list(quotes))]) | fields)


def snapshot(*rows, **fields):
    return dict(question=QUESTION, candidate="C", evidence=list(rows)) | fields


class AttributionRepairTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, SPACE_ID="", PYTHON_DOTENV_DISABLED="1"))

    @patch("gaia_agent.agents.code.controller.PythonWorkspace")
    @patch("gaia_agent.models.Models._parse")
    def test_both_agents_record_only_the_repaired_source_without_a_second_model_call(self, parse, _workspace):
        source = EvidenceStore()
        document = source.put("timetable.txt", QUESTION + "\n" + LINE + "\nReturn only the letter.")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                replies = [dict(outcome=dict(kind="context_required", missing="The task in the timetable",
                                              reason="The user supplied the task.", sources=[document.id])),
                           plan(output_contract=dict(kind="word")), action("evaluate", text="C")]
                reviews = []

                def respond(role, instructions, payload, schema, **options):
                    if role != "answer_evaluator":
                        return schema.model_validate(replies.pop(0))
                    context = json.loads(payload)
                    self.assertIn(document.id, context["requirements"]["instruction_sources"])
                    self.assertIn(LINE, context["evidence"][0]["text"])
                    self.assertNotIn("citation_repairs", payload)
                    reviews.append(context)
                    return schema.model_validate(verdict(LINE).model_dump())

                parse.side_effect = respond
                solver = cls(client=object(), answer_mode="review")
                result = solver(Task("route", "Answer the question in the attached timetable."), store=source,
                                attachments=[ArtifactReference(document.id, role="question")])
                self.assertTrue(result.metadata["verified"], result)
                self.assertEqual(len(reviews), 1)
                attempt, = solver.last_run["attempts"]
                fact, = attempt["assessment"]["fact_checks"]
                self.assertEqual(fact, dict(fact="The ferry uses berth C.", basis="evidence", references=["e1"]))
                self.assertEqual(attempt["citation_repairs"], [
                    dict(fact_index=0, original_basis="given", original_references=[LINE], evidence_id="e1")])

    def test_no_inference_from_partial_ambiguous_stale_or_interpreted_observations(self):
        for row in [
            observation(partial=True), observation(uncertainty="Unreadable row"), observation(omitted_details=True),
            observation(coverage={"complete": False}), observation(kind="hypothesis"), observation(guidance=True),
            observation(failed=True), observation(files=[]), observation(tool="calculate"),
            observation(provenance={}), observation(provenance=dict(extracted_text=True, provisional=True)),
            observation(provenance=dict(extracted_text=True, discovered_by="web_search")),
            observation(provenance=dict(extracted_text=True, scope="receipt")),
            observation(text="Previous service: " + LINE), observation(text=LINE + "\n" + LINE),
        ]:
            with self.subTest(row=row):
                self.assertFalse(review_candidate(verdict(LINE), snapshot(row), None, {}).sufficient)
        for source in [snapshot(observation(), observation(id="e2", files=["copy"])),
                       snapshot(observation(), shown=[]), snapshot(observation(), available={"e1": 2})]:
            with self.subTest(source=source):
                self.assertFalse(review_candidate(verdict(LINE), source, None, {}).sufficient)

    def test_quotes_require_a_single_unambiguous_existing_citation(self):
        data = snapshot(observation())
        raw = verdict("Ferry terminal", LINE)
        self.assertTrue(review_candidate(raw, data, None, {}).sufficient)
        self.assertEqual(raw.fact_checks[0].basis, "given")
        for invalid in [verdict(LINE, ids=()), verdict("C"), verdict("Berth C"), verdict(LINE, "The tide is low."),
                        verdict(LINE, QUESTION), verdict(LINE, derived_answer="D"), verdict(LINE, sufficient=False),
                        verdict(LINE, contradictions="The route is disputed.")]:
            with self.subTest(invalid=invalid):
                self.assertFalse(review_candidate(invalid, data, None, {}).sufficient)
        given = review_candidate(verdict(QUESTION), data, None, {})
        self.assertEqual(given.fact_checks[0].basis, "given")

    def test_uncited_source_repair_identifies_matching_ids_without_inserting_raw_text(self):
        models = Mock()
        data = snapshot(observation(), observation(id="e2", text="Ticket sales"), checks={"sources": "Inspect."},
                        requirements=dict(required_sources=["timetable"], evidence_need="content"))
        raw = verdict(LINE, ids=())
        models.structured.return_value = raw
        checked = assess(models, "", data, None, {})
        self.assertFalse(checked.sufficient)
        self.assertEqual(models.structured.call_count, 2)
        _, feedback, request, _ = models.structured.call_args.args
        self.assertIn("e1", feedback)
        self.assertNotIn("e2", feedback)
        self.assertNotIn(LINE, feedback)
        self.assertNotIn(raw.support, feedback)
        self.assertEqual(request["evidence"], data["evidence"])

    def test_repair_identifies_multiple_paraphrases_without_supplying_premises(self):
        models = Mock()
        data = snapshot(question="A ferry ticket reads C. Which berth is on the ticket?")
        invalid = verdict("Embark at C", ids=())
        invalid.fact_checks.append(invalid.fact_checks[0].model_copy(update={"references": ["Use this pier"]}))
        models.structured.return_value = invalid
        checked = assess(models, "", data, None, {})
        self.assertFalse(checked.sufficient)
        self.assertEqual(models.structured.call_count, 2)
        _, feedback, request, _ = models.structured.call_args.args
        self.assertIn("Fact 1", feedback)
        self.assertIn("Fact 2", feedback)
        self.assertIn("top-level question", feedback)
        self.assertNotIn("Embark at C", feedback)
        self.assertNotIn("Use this pier", feedback)
        self.assertEqual(request["question"], data["question"])

    def test_authorized_web_instructions_are_visible_but_do_not_become_question_givens(self):
        address = "https://example.org/terminal"
        data = snapshot(observation(tool="retrieve_webpage", urls=[address],
                                    provenance=dict(extracted_text=True, task_instruction_source=address)),
                        requirements=dict(instruction_sources=["question", address], required_sources=[address]),
                        checks={"sources": "Inspect."}, available={"e1": 1})
        models = Mock()
        models.structured.return_value = verdict(LINE)
        checked = assess(models, "", data, None, {})
        self.assertTrue(checked.sufficient, checked)
        self.assertEqual(checked.fact_checks[0].basis, "evidence")
        request = models.structured.call_args.args[2]
        self.assertIn(address, request["requirements"]["instruction_sources"])
        self.assertEqual(request["evidence"][0]["provenance"]["task_instruction_source"], address)

    def test_document_reattribution_cannot_waive_the_required_computation(self):
        data = snapshot(observation(), checks=dict(arithmetic="Recompute."))
        models = Mock()
        models.structured.side_effect = lambda role, prompt, context, schema: schema.model_validate(
            verdict(LINE).model_dump() | dict(operands_verified=True, calculation_verified=False))
        checked = assess(models, "", data, None, {})
        self.assertFalse(checked.sufficient)
        self.assertIn("Independent recomputation", checked.gaps)
        self.assertEqual(models.structured.call_count, 1)
