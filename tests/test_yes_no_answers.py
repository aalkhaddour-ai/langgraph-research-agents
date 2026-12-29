"""Verify single-verdict contracts in both graphs with synthetic responses."""

import json
import unittest

from jsonschema import Draft202012Validator
from openai.lib._pydantic import to_strict_json_schema

from gaia_agent import LLMAgent
from gaia_agent.agents.formatting import formatter, output_issue, planned_answer
from gaia_agent.agents.planning import OutputContract, planner_schema
from gaia_agent.agents.planning.contracts import ContractCorrection
from gaia_agent.agents.planning.revisions import correction_decision
from gaia_agent.benchmark.course import Task
from tests import test_director_workflows as workflow
from tests.test_code_agent import assessment, check, program
from tests.test_director_workflows import AGENTS, action, plan


VERDICT = dict(kind="yes_no")
QUESTION = "The gate opens on Friday only. Is it open on Monday?"


def propose(agent, answer):
    return action("finish" if agent is LLMAgent else "evaluate", text=answer)


class VerdictFormatting(unittest.TestCase):
    def test_planner_can_request_one_verdict_without_list_or_precision_fields(self):
        contract = OutputContract(**VERDICT).model_dump()
        wire = Draft202012Validator(to_strict_json_schema(planner_schema())["$defs"]["OutputContract"])
        self.assertTrue(wire.is_valid(contract))
        for field in ("item_count", "decimal_places"):
            proposed = dict(contract, **{field: 2})
            self.assertFalse(wire.is_valid(proposed))
            with self.assertRaises(ValueError):
                OutputContract.model_validate(proposed)

    def test_a_replan_must_ground_an_explicit_verdict_in_the_task(self):
        for quote in ("Answer yes or no.", 'Choose "No" or "Yes".', "Use yes/no."):
            correction = ContractCorrection(reason="Restore the requested choices.", quote=quote)
            source = dict(question=QUESTION + " " + quote)
            self.assertTrue(correction_decision({}, VERDICT, correction, source)["accepted"])
            self.assertFalse(correction_decision({}, VERDICT, correction, dict(question=QUESTION))["accepted"])
            remove = ContractCorrection(reason="Change format.", unsupported_assumption="One verdict")
            self.assertFalse(correction_decision(VERDICT, {}, remove, source)["accepted"])

    def test_never_extract_a_verdict_from_qualified_or_contradictory_text(self):
        for answer in ("No, unless a permit is granted.", "Yes under summer hours", "Yes and no",
                       "No. Explanation: Closed.", "Best guess: Yes", "No (low confidence)",
                       "<answer>Yes</answer> but actually no", "Maybe", "Nope"):
            with self.subTest(answer=answer):
                result = formatter(dict(question=QUESTION, answer=answer, plan=dict(output_contract=VERDICT),
                                        verified=True))
                self.assertEqual(result["answer"], answer)
                self.assertFalse(result["verified"])
                self.assertIn("Yes or No", result["output_validation"]["issue"])

    def test_other_deliverables_keep_the_entire_answer(self):
        for kind, question, answer in (
            ("text", "Is it open? Explain.", "No, the venue is closed for repair."),
            ("text", "When can I enter?", "Yes if accompanied, otherwise no."),
            ("list", "Is it open on Monday and Friday respectively?", "No, Yes"),
            ("literal", "Which book starts with No?", "No Country for Old Men"),
            ("literal", "Which programme is on?", "Yes, Minister"),
            ("literal", "Use uppercase YES or NO.", "NO"),
        ):
            with self.subTest(kind=kind, answer=answer):
                contract = dict(output_contract=dict(kind=kind))
                self.assertEqual(planned_answer(answer, question, contract), answer)
                self.assertFalse(output_issue(answer, question, contract))


class VerdictGraphs(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_computation_keeps_the_reason_and_submits_only_the_verdict(self):
        question = "Do 19 items fit into four boxes of capacity four each?"
        data = dict(answer="No", facts={"capacity": 16, "items": 19})
        code = ('capacity = 4 * 4\nreturn answer("Yes" if 19 <= capacity else "No", '
                'facts={"capacity": capacity, "items": 19})')
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.workspace.run.return_value = json.dumps(data)
                self.replies = [
                    plan(output_contract=VERDICT),
                    action("compute", text=question, assignment=dict(scope="question", target=question)),
                    program(code), check(), action("evaluate", text="No"),
                    dict(assessment(ids=["e1"] if cls is LLMAgent else []), derived_answer="No",
                         support="19 exceeds the total capacity of 16."),
                ]
                agent = cls(self.client, answer_mode="review")
                result = agent(Task("capacity", question))
                self.assertTrue(result.metadata["verified"])
                self.assertEqual(result.answer, "No")
                self.assertEqual(agent.last_run["executions"][0]["result"]["facts"], data["facts"])
                self.assertEqual(agent.last_run["attempts"][0]["candidate"], "No")
                self.assertFalse(self.replies)

    def test_unqualified_verdict_in_all_modes(self):
        for cls in AGENTS:
            for mode in ("review", "direct", "final"):
                for question, draft, expected in ((QUESTION, "no.", "No"), ("Is 9 odd?", "YES", "Yes")):
                    with self.subTest(agent=cls.__name__, mode=mode, expected=expected):
                        self.replies = [plan(output_contract=VERDICT), propose(cls, draft)]
                        if mode == "review":
                            self.replies.append(dict(assessment(), derived_answer=expected))
                        elif mode == "final":
                            self.replies.append(dict(answer=expected))
                        agent = cls(self.client, answer_mode=mode)
                        result = agent(Task("verdict", question))
                        self.assertEqual(result.answer, expected)
                        self.assertEqual(result.metadata["verified"], mode == "review")
                        self.assertTrue(agent.last_run["output_validation"]["valid"])
                        self.assertFalse(self.replies)

    def test_mistaken_approval_requires_a_fresh_verdict(self):
        verbose = "No for ordinary visitors, yes with a special permit."
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.replies = [
                    plan(output_contract=VERDICT),
                    propose(cls, verbose), dict(assessment(), derived_answer=verbose),
                    propose(cls, "No"),
                    dict(assessment(), derived_answer="No", support="The gate opens on Friday only."),
                ]
                agent = cls(self.client, force_best_answer=False)
                result = agent(Task("gate", QUESTION))
                rejected, accepted = agent.last_run["attempts"]
                self.assertFalse(rejected["assessment"]["sufficient"])
                self.assertIn("Yes or No", rejected["assessment"]["gaps"])
                self.assertEqual(accepted["assessment"]["support"], "The gate opens on Friday only.")
                self.assertTrue(result.metadata["verified"])
                self.assertEqual(result.answer, "No")
                self.assertFalse(self.replies)

    def test_unreviewed_paths_do_not_strip_conditions_when_every_choice_is_invalid(self):
        answer = "<answer>No</answer> unless the manager is there."
        for cls in AGENTS:
            for mode in ("direct", "final"):
                with self.subTest(agent=cls.__name__, mode=mode):
                    self.replies = [plan(output_contract=VERDICT), propose(cls, answer)]
                    if mode == "final":
                        self.replies.append(dict(answer=answer))
                    result = cls(self.client, answer_mode=mode)(Task("gate", QUESTION))
                    self.assertEqual(result.answer, answer)
                    self.assertFalse(result.metadata["verified"])
                    self.assertIn("Yes or No", result.metadata["format_issue"])
                    self.assertFalse(self.replies)
