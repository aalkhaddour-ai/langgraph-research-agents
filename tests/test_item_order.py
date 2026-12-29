"""List presentation must preserve rankings computed from separate evidence."""

import unittest

from gaia_agent.agents.formatting import output_issue, planned_answer
from gaia_agent.agents.planning import execution_plan, record_plan
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import WorkingMemory
from tests import test_director_workflows as workflow
from tests.test_code_agent import assessment
from tests.test_director_workflows import AGENTS, action, plan
from tests.test_planning_revisions import task_plan


class ItemOrderTests(unittest.TestCase):
    def test_external_key_does_not_change_item_type_or_reorder_identifiers(self):
        for question, answer, wrong_order in (
            ("List the aliases in order of increasing priority.", "Ivory, Granite", "numeric"),
            ("Return the identifiers in numeric order of the associated scores.", "091, 007", "numeric"),
            ("Give the handles sorted alphabetically by surname.", "Z, D", "alphabetical"),
            ("List the codes by increasing duration.", "098, 012", "numeric"),
            ("Return the tags by turnover.", "99, 02", "numeric"),
            ("Sort the aliases by popularity.", "Yellow, Blue", "numeric"),
            ("Return the names ordered by their three-digit codes.", "Wren, Finch", "numeric"),
            ("Give the teams in order of the number of matches.", "Lemon, Navy", "numeric"),
            ("In order of decreasing capacity, list two vessel IDs.", "080, 015", "numeric"),
            ("By increasing travel time, return the route labels.", "Hill, Coast", "numeric"),
            ("In descending order of age, give the two names.", "Yara, Amir", "alphabetical"),
        ):
            with self.subTest(question=question):
                proposed = dict(kind="list", item_count=2, ordering=wrong_order)
                state = dict(question=question, memory=WorkingMemory(), attempts=[])
                state.update(record_plan(task_plan(output=proposed), state, []))
                self.assertNotIn("ordering", state["plan"]["output_contract"])
                self.assertNotIn("sort_order", execution_plan(state))
                for current in (dict(output_contract=proposed), execution_plan(state)):
                    self.assertEqual(planned_answer(answer, question, current), answer)
                    self.assertFalse(output_issue(answer, question, current))
                    self.assertTrue(output_issue("A", question, current))

    def test_order_of_numeric_values_still_requires_numbers_and_stable_sort(self):
        for question in ("List the values in numeric order.", "Give the numbers in ascending order.",
                         "Return the numbers sorted by their numeric value.",
                         "List the numbers by increasing value.",
                         "List numbers multiplied by three in numeric order.",
                         "List numbers in numeric order from a table sorted by title.",
                         "The table is in order of height, return the measurements in numeric order.",
                         "Rank the records by cost. Return the scores in numerical order."):
            with self.subTest(question=question):
                current = dict(output_contract=dict(kind="list", ordering="numeric"))
                self.assertEqual(planned_answer("10,+2,-1.7,02", question, current), "-1.7, +2, 02, 10")
                self.assertTrue(output_issue("1, X", question, current))
                self.assertTrue(output_issue("1, -2", question, current))

    def test_key_constraints_are_distinct_from_the_requested_item_shape(self):
        question = "Return two uppercase letters per item sorted by four-digit codes, separated by semicolons."
        current = dict(output_contract=dict(kind="list", ordering="numeric"))
        self.assertEqual(planned_answer("cb;aa", question, current), "CB; AA")
        self.assertTrue(output_issue("AB; 0042", question, current))

    def test_only_caller_authorized_material_can_change_item_order(self):
        for role in ("input", "question"):
            with self.subTest(role=role):
                state = dict(question="Find the requested sequence.", memory=WorkingMemory(), attempts=[],
                             attachments=[dict(id="file_x", role=role)])
                state["memory"].add("read_document", "List the identifiers ordered by priority.",
                                    files=["file_x"], provenance={"extracted_text": True})
                current = task_plan(output=dict(kind="list", ordering="numeric"))
                state.update(record_plan(current, state, []))
                answer = planned_answer("051, 009", state["question"], execution_plan(state))
                self.assertEqual(answer, "051, 009" if role == "question" else "009, 051")


class ItemOrderGraphs(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_both_agents_keep_labels_in_requested_sequence_without_format_repair(self):
        question = "Queue Delta has 2 entries and Ash has 8. Return two names in ascending order of queue size."
        for agent_class in AGENTS:
            for mode in ("direct", "review", "final"):
                with self.subTest(agent=agent_class.__name__, mode=mode):
                    self.replies = [plan(output_contract=dict(kind="list", ordering="numeric")),
                                    action("evaluate", text="Delta, Ash")]
                    if mode == "review":
                        self.replies.append(assessment())
                    elif mode == "final":
                        self.replies.append(dict(answer="Delta, Ash"))
                    agent = agent_class(self.client, answer_mode=mode, max_calls=4 if mode == "review" else 3)
                    result = agent(Task("queue", question))
                    self.assertEqual(result.answer, "Delta, Ash")
                    self.assertTrue(agent.last_run["output_validation"]["valid"])
                    self.assertFalse(agent.last_run.get("format_rejections"))
                    self.assertFalse(self.replies)
                    self.assertEqual(agent.last_run["calls"], 2 + int(mode != "direct"))
