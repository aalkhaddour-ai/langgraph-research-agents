"""A cited input is different from a reproducible final arithmetic result."""

import json
import unittest
from unittest.mock import Mock

from gaia_agent.agents.answer_selection import Selection, decide
from gaia_agent.benchmark.course import Task
from tests import test_director_workflows as workflow
from tests.test_code_agent import check, program


def calculation(identifier, expression, answer, **metadata):
    return dict(id=identifier, tool="calculate", provenance=dict(scope="calculation", expression=expression),
                text=answer, **metadata)


class CalculatedCorrections(unittest.TestCase):
    def select(self, rows, reference, quote, proposed="40", corrected="4"):
        model = Mock()
        model.structured.return_value = Selection(decision="correct", answer=corrected, reference=reference,
                                                  quote=quote, basis="Account for the remaining items.")
        context = dict(question="From ten trays of 4, set aside 12. Give the remaining quantity.",
                       proposal=proposed, plans=[{}], evidence=rows)
        result = decide(model, context)
        return result, context["correction"]

    def test_a_quoted_operand_cannot_displace_a_calculated_proposal(self):
        for value in ("4", "12"):
            answer, correction = self.select([calculation("e1", "10 * 4", "40")],
                                               "question", "ten trays of 4, set aside 12", corrected=value)
            self.assertEqual(answer, "40")
            self.assertFalse(correction["accepted"])
            self.assertIn("calculation", correction["blocker"])

    def test_the_replacement_can_come_from_a_complete_calculation(self):
        corrected = calculation("e2", "10 * 4 - 12", "28")
        for receipt, allowed in ((corrected, True),
                                 (dict(corrected, partial=True), False),
                                 (dict(corrected, inactive_reason="Replaced"), False),
                                 (dict(corrected, subgoal_id="subset"), False),
                                 (dict(corrected, failed=True), False),
                                 (calculation("e2", "0 + 1", "28"), False)):
            with self.subTest(receipt=receipt):
                answer, correction = self.select([calculation("e1", "10 * 4", "40"), receipt],
                                                   "e2", "28", corrected="28")
                self.assertEqual(answer, "28" if allowed else "40")
                self.assertEqual(correction["accepted"], allowed)

    def test_an_independent_calculation_does_not_forbid_extracting_a_literal_label(self):
        answer, correction = self.select([calculation("e1", "3 + 9", "12")],
                                           "question", "trays of 4", proposed="boxes", corrected="trays")
        self.assertEqual(answer, "trays")
        self.assertTrue(correction["accepted"])


class ProgramSelection(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_an_optional_whole_question_program_cannot_be_replaced_by_a_quoted_input(self):
        task = Task("garden", "Calculate the total beds in 7 gardens of 5 beds each plus 3 spare beds.")
        for cls in workflow.AGENTS:
            with self.subTest(agent=cls.__name__):
                self.workspace.run.return_value = json.dumps(dict(answer="38", facts={"beds": 38}))
                self.replies = [
                    workflow.plan(output_contract=dict(kind="integer")),
                    workflow.action("compute", text=task.question, assignment=dict(scope="question", target=task.question)),
                    program("return answer(7*5+3, facts={'beds': 38})"), check(), workflow.action("evaluate", text="38"),
                    dict(decision="correct", answer="3", reference="question", quote="3 spare beds",
                         basis="This is the quantity in the final sentence."),
                ]
                agent = cls(self.client, answer_mode="final")
                result = agent(task)
                self.assertEqual(result.answer, "38")
                self.assertFalse(agent.last_run["decision_context"]["correction"]["accepted"])
                self.assertFalse(self.replies)
