"""A numeric result can support a choice without being the requested choice."""

import json
import unittest
from unittest.mock import Mock

from gaia_agent.agents.answer_selection import Selection, decide
from gaia_agent.benchmark.course import Task
from tests import test_director_workflows as workflow
from tests.test_code_agent import check, program
from tests.test_director_workflows import AGENTS, action, plan


ROOMS = ("Birch seats 36 people and Tamarind seats 50. "
         "For 7 tables of 6, give the name of the smallest suitable room.")
QUOTE = "Birch seats 36 people and Tamarind seats 50."


class CalculationInterpretation(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def run_steps(self, cls, question, kind, expression, *steps, mode="direct"):
        self.requests.clear()
        self.replies = [
            plan(output_contract=dict(kind=kind)),
            action("calculate", text=expression, assignment=dict(scope="question", target=question)),
            *steps,
        ]
        agent = cls(self.client, answer_mode=mode)
        prediction = agent(Task("interpretation", question))
        self.assertFalse(self.replies)
        return prediction.answer, agent.last_run

    def test_return_the_result_to_the_deciding_role_for_an_interpretation(self):
        examples = [
            (ROOMS, "literal", "7*6", "Tamarind"),
            (ROOMS, "word", "7*6", "Tamarind"),
            ("Choose East Bay for a load over 30 kg, West Bay otherwise. Which bay for six 8 kg crates?",
             "text", "6*8", "East Bay"),
            ("Will 3 groups of 9 people fit a bus with 32 seats?", "yes_no", "3*9", "Yes"),
            ("List the positive divisors of the sum of 5 and 6.", "list", "5+6", "1, 11"),
            ("The access code is the product of 7 and 9. Return the code exactly.", "literal", "7*9", "63"),
        ]
        for cls in AGENTS:
            for question, kind, expression, result in examples:
                with self.subTest(agent=cls.__name__, kind=kind, result=result):
                    answer, _ = self.run_steps(cls, question, kind, expression, action("evaluate", text=result))
                    self.assertEqual(answer, result)
                    self.assertEqual(self.requests[1][0], self.requests[2][0])
                    self.assertEqual(self.requests[2][1]["evidence"][0]["provenance"]["expression"], expression)

    def test_a_scalar_result_also_needs_a_director_decision(self):
        for cls in AGENTS:
            for kind in ("integer", "count", None):
                with self.subTest(agent=cls.__name__, kind=kind):
                    question = "What is the total number of stamps in 3 packs of 8?"
                    answer, _ = self.run_steps(cls, question, kind, "3*8", action("evaluate", text="24"))
                    self.assertEqual(answer, "24")
                    self.assertEqual(len(self.requests), 3)
            with self.subTest(agent=cls.__name__, kind="decimal"):
                answer, _ = self.run_steps(cls, "How much is one quarter of 9?", "decimal", "9/4",
                                           action("evaluate", text="2.25"))
                self.assertEqual(answer, "2.25")
                self.assertEqual(len(self.requests), 3)

    def test_final_can_replace_an_explicit_numeric_proposal_with_a_quoted_label(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                answer, run = self.run_steps(
                    cls, ROOMS, "literal", "7*6", action("evaluate", text="42"),
                    dict(decision="correct", answer="Tamarind", reference="question", quote=QUOTE,
                         basis="42 exceeds 36, so the room with capacity 50 is required."),
                    mode="final")
                self.assertEqual(answer, "Tamarind")
                context = run["decision_context"]
                self.assertEqual(context["proposal"], "42")
                self.assertTrue(context["correction"]["accepted"])

    def test_a_quoted_label_cannot_displace_an_audited_program_result(self):
        task = Task("depot", "The depot is named East. Its entry code is the sum of 11 and 9. Give the exact code.")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.workspace.run.return_value = json.dumps(dict(answer="20", facts={"sum": 20}))
                self.replies = [
                    plan(output_contract=dict(kind="literal")),
                    action("compute", text=task.question, assignment=dict(scope="question", target=task.question)),
                    program("return answer(11+9, facts={'sum': 11+9})"), check(), action("evaluate", text="20"),
                    dict(decision="correct", answer="East", reference="question", quote="The depot is named East.",
                         basis="This is the depot name."),
                ]
                agent = cls(self.client, answer_mode="final")
                self.assertEqual(agent(task).answer, "20")
                self.assertFalse(agent.last_run["decision_context"]["correction"]["accepted"])
                self.assertFalse(self.replies)

    def test_a_label_requires_compatible_output_and_its_own_verbatim_support(self):
        for kind, value, quote, extra, accepted in (
            ("text", "Tamarind", QUOTE, {}, True),
            ("word", "Tamarind", QUOTE, {}, True),
            (None, "Tamarind", QUOTE, {}, False),
            ("integer", "Tamarind", QUOTE, {}, False),
            ("word", "Tamarind", "Birch seats 36", {}, False),
            ("literal", "Tam", QUOTE, {}, False),
            ("literal", "Tamarind", "Tamarind seats 60", {}, False),
            ("literal", "Tamarind", QUOTE, dict(source_matches=[]), False),
            ("literal", "Tamarind", QUOTE, dict(correction_readings=[]), False),
            ("literal", "Tamarind", QUOTE, dict(allow_best_effort=False), False),
            ("literal", "7", "7 tables", {}, False),
            ("text", "7 tables", "7 tables", {}, False),
            ("integer", "6", "tables of 6", {}, False),
        ):
            with self.subTest(kind=kind, replacement=value, quote=quote, extra=extra):
                model = Mock()
                model.structured.return_value = Selection(decision="correct", answer=value, reference="question",
                                                          quote=quote, basis="Use the supported room name.")
                row = dict(id="e1", tool="calculate", text="42",
                           provenance=dict(scope="calculation", expression="7*6"))
                context = dict(question=ROOMS, proposal="42", plans=[dict(output_contract=dict(kind=kind))],
                               evidence=[row], **extra)
                self.assertEqual(decide(model, context), value if accepted else "42")
                self.assertEqual(context["correction"]["accepted"], accepted)
