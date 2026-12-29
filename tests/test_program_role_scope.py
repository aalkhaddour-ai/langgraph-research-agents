"""Verify the assignment in actual writer, audit and delegated research requests."""

import json
import unittest

from gaia_agent import LLMAgent
from gaia_agent.agents.code import prompts
from gaia_agent.benchmark.course import Task
from gaia_agent.prompts.shared import ANSWER_FORMAT
from gaia_agent.prompts.shared import TASK_SCOPE
from tests import test_director_workflows as workflow
from tests.test_code_agent import check, program
from tests.test_director_workflows import AGENTS, action, plan


TASK = Task("capacity", "A machine processes 31 samples a day. Can it process 220 samples in 7 days? Answer Yes or No.")
GOAL = dict(id="capacity", target="How many samples can be processed in 7 days?",
            success_criteria="Report the number of samples.", depends_on=[])


class ProgramRoleScope(unittest.TestCase):
    def setUp(self):
        workflow.DirectorTests.setUp(self)
        self.instructions = {}

    def deliver(self, request):
        body = json.loads(request.content)
        self.instructions[body["text"]["format"]["name"]] = body["instructions"]
        return workflow.DirectorTests.deliver(self, request)

    def test_numeric_intermediate_and_whole_verdict_have_distinct_targets(self):
        for cls in AGENTS:
            for scope in ("subgoal", "research", "question"):
                with self.subTest(agent=cls.__name__, scope=scope):
                    self.requests.clear()
                    whole = scope == "question"
                    target = TASK.question if whole else GOAL["target"]
                    assignment = dict(scope=scope, target=target,
                                      subgoal_id=GOAL["id"] if scope == "subgoal" else None)
                    result = "'Yes' if 31 * 7 >= 220 else 'No'" if whole else "31 * 7"
                    self.workspace.run.return_value = json.dumps(dict(answer="No" if whole else "217",
                                                                      facts={"capacity": 217}))
                    self.replies = [
                        plan(subgoals=[GOAL], output_contract=dict(kind="yes_no")),
                        action("compute", text=target, assignment=assignment),
                        program(f"return answer({result}, facts={{'capacity': 31 * 7}})"), check(),
                    ]
                    self.replies.append(action("evaluate", text="No"))
                    self.assertEqual(cls(self.client, answer_mode="direct")(TASK).answer, "No")
                    self.assertFalse(self.replies)
                    report = self.requests[-1][1]["last_operation"]
                    self.assertEqual(report["scope"], scope)
                    self.assertEqual(report["result"], "No" if whole else "217")
                    if not whole:
                        self.assertEqual(report["requested_task"], target)
                        self.assertEqual(report["references"], ["e1"])
                        self.assertFalse(report["scope_matches_task"])
                    requests = dict(self.requests)
                    for role in ("Program", "ExecutionAudit"):
                        self.assertEqual(requests[role]["question"], TASK.question)
                        self.assertEqual(requests[role].get("assignment"), assignment)
                        self.assertIn("assignment.target", self.instructions[role])
                        self.assertNotIn("Solve the original task", self.instructions[role])
                    self.assertEqual(ANSWER_FORMAT in self.instructions["Program"], whole)
                    self.assertEqual(bool(requests["ExecutionAudit"].get("presentation")), whole)
                    self.assertIn("Use calculate with question scope", self.instructions[self.requests[1][0]])

    def test_required_program_without_an_explicit_compute_step_keeps_the_question(self):
        task = Task("range", "Use Python to calculate the range of 10, 8, 24. Return the number.")
        expected = dict(scope="question", target=task.question, subgoal_id=None)
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                self.workspace.run.return_value = json.dumps(dict(answer="16"))
                self.replies = [plan(output_contract=dict(kind="integer"))]
                if cls is LLMAgent:
                    self.replies.append(action("evaluate", text="16"))
                self.replies.extend([program("return answer(max(10,8,24) - min(10,8,24))"), check(),
                                     action("evaluate", text="16")])
                self.assertEqual(cls(self.client, answer_mode="direct")(task).answer, "16")
                requests = dict(self.requests)
                self.assertEqual(requests["Program"]["assignment"], expected)
                self.assertEqual(requests["ExecutionAudit"]["assignment"], expected)
                self.assertFalse(self.replies)

    def test_researcher_does_not_assign_its_own_calculator_scope(self):
        target = GOAL["target"]
        self.replies = [
            plan(), action("investigate", text=target, assignment=dict(scope="research", target=target)),
            action("calculate", text="31*7"), action("completed", text="217 samples (e1)."),
            action("evaluate", text="No"),
        ]
        self.assertEqual(LLMAgent(self.client, answer_mode="direct")(TASK).answer, "No")
        delegate = self.instructions["ResearchStep"]
        self.assertIn("calculate", delegate)
        self.assertIn("Leave assignment null", delegate)
        self.assertNotIn("Use calculate with question scope", delegate)
        self.assertNotIn("Solve the original task", delegate)
        self.assertIn(TASK_SCOPE, delegate)
        self.assertTrue(all(data["question"] == target for role, data in self.requests if role == "ResearchStep"))

    def test_specialist_writers_and_blind_reader_keep_source_protections(self):
        for guide in (prompts.METHOD, prompts.GRID, prompts.STATE_READER):
            self.assertIn(TASK_SCOPE, guide)
            self.assertNotIn("Solve the original task", guide)
        for guide in (prompts.METHOD, prompts.GRID):
            self.assertIn("assignment.target", guide)
        self.assertNotIn("assignment.target", prompts.STATE_READER)
