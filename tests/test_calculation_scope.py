"""A calculator result can be a useful input without settling the whole question."""

import json
import unittest

from gaia_agent.agents.delegation import eligible_candidate
from gaia_agent.benchmark.course import Task
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.contracts import Assignment, ScopedCandidate
from tests import test_director_workflows as workflow
from tests.test_code_agent import check, program
from tests.test_director_workflows import AGENTS, action, plan


TASK = Task("runtime", "Three 8-minute scenes and two 5-minute breaks. How many minutes in total?")
GOALS = [
    dict(id="scenes", target="Find the scene duration", depends_on=[], success_criteria="Total scene minutes."),
    dict(id="breaks", target="Find the break duration", depends_on=[], success_criteria="Total break minutes."),
    dict(id="duration", target="Combine durations", depends_on=["scenes", "breaks"],
         success_criteria="End-to-end duration in minutes."),
]


def calculate(expression, *, goal=None, task=TASK):
    assignment = (dict(scope="subgoal", target=goal["target"], subgoal_id=goal["id"]) if goal
                  else dict(scope="question", target=task.question))
    return action("calculate", text=expression, assignment=assignment)


class CalculationScope(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def run_steps(self, cls, steps, expected, *, task=TASK, goals=GOALS, mode="direct"):
        self.requests.clear()
        self.replies = [plan(subgoals=goals, output_contract=dict(kind="integer")), *steps]
        if mode == "final":
            self.replies.append(dict(decision="keep", answer=expected, basis="The durations add up."))
        agent = cls(self.client, answer_mode=mode)
        prediction = agent(task)
        self.assertEqual(prediction.answer, expected)
        self.assertFalse(self.replies)
        return agent.last_run

    def test_partial_calculation_with_a_whole_question_label_returns_for_a_decision(self):
        for cls in AGENTS:
            for mode in ("direct", "final"):
                with self.subTest(agent=cls.__name__, mode=mode):
                    self.run_steps(cls, [calculate("3 * 8"), action("evaluate", text="34")], "34", mode=mode)
                    self.assertEqual(self.requests[1][0], self.requests[2][0])
                    self.assertEqual(self.requests[2][1]["evidence"][0]["text"], "24")
                    if mode == "final":
                        self.assertEqual(self.requests[-1][1]["proposal"], "34")

    def test_resolved_dependencies_still_need_a_director_proposal(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.run_steps(cls, [calculate("3*8", goal=GOALS[0]), calculate("2*5"),
                                     action("evaluate", text="34")], "34")
                self.assertEqual(len(self.requests), 4)
                self.run_steps(cls, [calculate("3*8", goal=GOALS[0]), calculate("2*5", goal=GOALS[1]),
                                     calculate("24+10"), action("evaluate", text="34")], "34")
                self.assertEqual(len(self.requests), 5)
                self.assertEqual(self.requests[-1][1]["last_operation"]["result"], "34")

    def test_failed_calculation_reports_failure_and_no_proposal(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.run_steps(cls, [calculate("1/0"), calculate("24+10"), action("evaluate", text="34")], "34")
                report = self.requests[2][1]["last_operation"]
                self.assertEqual(report["status"], "failure")
                self.assertIn("failure", report)
                self.assertFalse(report["observation_ids"])
                self.assertNotIn("result", report)
                self.assertNotIn("requested_task", report)
                self.assertEqual(self.requests[3][1]["last_operation"]["result"], "34")

    def test_one_step_arithmetic_returns_a_result_and_its_basis(self):
        task = Task("area", "How many square metres are in a rectangle of length 7 m and width 9 m?")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.run_steps(cls, [calculate("7*9", task=task), action("evaluate", text="63")],
                               "63", task=task, goals=[])
                self.assertEqual(len(self.requests), 3)
                report = self.requests[-1][1]["last_operation"]
                self.assertEqual(report["result"], "63")
                self.assertEqual(report["requested_task"], "7*9")
                self.assertEqual(report["observation_ids"], ["e1"])
                self.assertEqual(report["scope"], "question")

    def test_the_director_can_decline_a_valid_whole_task_result_and_change_course(self):
        task = Task("margin", "Bought for 80, sold for 115. What is the profit?")
        for cls in AGENTS:
            for mode in ("direct", "final"):
                with self.subTest(agent=cls.__name__, mode=mode):
                    self.run_steps(cls, [calculate("115+80", task=task), calculate("115-80", task=task),
                                         action("evaluate", text="35")], "35", task=task, goals=[], mode=mode)
                    for i, value in ((2, "195"), (3, "35")):
                        self.assertEqual(self.requests[i][1]["last_operation"]["result"], value)
                        self.assertEqual(self.requests[i][0], self.requests[1][0])
                    if mode == "final":
                        self.assertEqual(self.requests[-1][1]["proposal"], "35")

    def test_audited_full_program_can_resolve_all_dependencies_together(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.workspace.run.return_value = json.dumps(dict(answer="34", facts=dict(minutes=34)))
                self.run_steps(cls, [
                    action("compute", text=TASK.question, assignment=dict(scope="question", target=TASK.question)),
                    program("return answer(3*8 + 2*5, facts={'minutes': 3*8 + 2*5})"), check(),
                    action("evaluate", text="34"),
                ], "34")
                self.assertEqual(self.requests[-2][0], "ExecutionAudit")
                self.assertEqual(self.requests[-1][1]["last_operation"]["result"], "34")

    def test_nonfinal_or_unrelated_observations_do_not_close_a_dependency(self):
        assignment = Assignment(scope="question", target=TASK.question)
        for incomplete in (dict(kind="gap"), dict(kind="contradiction"), dict(provenance=dict(provisional=True)),
                           dict(coverage=dict(complete=False)), dict(provenance=dict(scope="computation"))):
            with self.subTest(finding=incomplete):
                memory = WorkingMemory()
                memory.add_observation("calculate", "24", subgoal_id="scenes")
                memory.add_observation("calculate", "10", subgoal_id="earlier_plan")
                memory.add_observation("reader", "10", subgoal_id="breaks", **incomplete)
                latest = memory.add_observation("calculate", "24", provenance=dict(scope="calculation"))
                candidate = ScopedCandidate(assignment=assignment, answer="24", references=[latest.id])
                state = dict(question=TASK.question, plan=dict(subgoals=GOALS), memory=memory)
                self.assertIsNone(eligible_candidate(state, candidate, assignment))

    def test_only_active_and_uncontested_dependencies_support_the_shortcut(self):
        memory = WorkingMemory()
        state = dict(question=TASK.question, plan=dict(subgoals=GOALS), memory=memory)
        assignment = Assignment(scope="question", target=TASK.question)
        memory.add_observation("calculate", "24", subgoal_id="scenes")
        prior = memory.add_observation("calculate", "10", subgoal_id="breaks")
        latest = memory.add_observation("calculate", "34", provenance=dict(scope="calculation"))
        candidate = ScopedCandidate(assignment=assignment, answer="34", references=[latest.id])
        self.assertEqual(eligible_candidate(state, candidate, assignment), "34")
        conflict = memory.add_observation("reader", "The interval changed.", kind="contradiction",
                                          subgoal_id="breaks")
        self.assertIsNone(eligible_candidate(state, candidate, assignment))
        memory.reject_observation(conflict.id, "The revision applied to a different production.")
        self.assertEqual(eligible_candidate(state, candidate, assignment), "34")
        memory.reject_observation(prior.id, "The duration was misread.")
        self.assertIsNone(eligible_candidate(state, candidate, assignment))
