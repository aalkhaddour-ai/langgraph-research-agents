"""A fresh planner decision has a real cost and cannot invent missing sources."""

import unittest
from unittest.mock import patch

from jsonschema import Draft202012Validator
from openai.lib._pydantic import to_strict_json_schema

from gaia_agent.agents.planning import OutputContract, planner_schema
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import ArtifactReference, EvidenceStore
from tests import test_director_workflows as workflow
from tests.test_code_agent import assessment
from tests.test_director_workflows import AGENTS, action, plan, read
from tests.test_named_sources import source_plan
from tests.test_planning_revisions import subgoal


def needs_context(*sources, missing="The requested fact"):
    return dict(outcome=dict(kind="context_required", missing=missing,
                             reason="Need more information.", sources=list(sources)))


def conflicting_format():
    # Each field is valid in isolation. Their combination must fail schema validation.
    return plan(output_contract=dict(kind="text", separator="newline", labels=["discarded-label"]))


class OutputContractSchema(unittest.TestCase):
    def test_wire_disallows_conflicting_fields_before_the_planner_responds(self):
        schema = to_strict_json_schema(planner_schema())["$defs"]["OutputContract"]
        wire = Draft202012Validator(schema)
        defaults = OutputContract().model_dump()
        for kind in (None, "word", "count", "integer", "text", "list", "literal", "decimal"):
            for field, value in (("separator", "newline"), ("ordering", "numeric"),
                                 ("item_count", 2), ("decimal_places", 0)):
                with self.subTest(kind=kind, field=field):
                    ordinary = dict(defaults, kind=kind)
                    self.assertTrue(wire.is_valid(ordinary))
                    proposed = dict(ordinary, **{field: value})
                    valid = kind == ("decimal" if field == "decimal_places" else "list")
                    self.assertEqual(wire.is_valid(proposed), valid)
                    if valid:
                        self.assertEqual(OutputContract.model_validate(proposed).model_dump(), proposed)
                    elif kind is not None:
                        with self.assertRaises(ValueError):
                            OutputContract.model_validate(proposed)


class PlannerCorrection(unittest.TestCase):
    """Use both graphs with the real structured response parser and a mock HTTP transport."""

    deliver = workflow.DirectorTests.deliver

    def setUp(self):
        workflow.DirectorTests.setUp(self)
        self.fetch = self.enterContext(patch("gaia_agent.tools.sources.fetch_url"))
        self.task = Task("marker", "The left marker is violet. What color is the left marker?")

    def test_replan_can_replace_a_target_or_fall_back_to_the_previous_valid_plan(self):
        task = Task("dock", "Which bay is open after the renovation?")
        url = "https://example.org/bays.txt"
        self.fetch.return_value = (b"Open bay: Cedar.", "bays.txt", "text/plain")
        initial = plan(subgoals=[subgoal("bay", target="Find the original bay")])
        for cls in AGENTS:
            for ambiguous in (False, True):
                with self.subTest(agent=cls.__name__, duplicate_target=ambiguous):
                    self.requests.clear()
                    revised = ([subgoal("a", target="Find the original bay"),
                                subgoal("b", target="Find the original bay")] if ambiguous else
                               [subgoal("bay", target="Check the current bay")])
                    self.replies = [initial, read(url), action("replan", text="Use the new operating dates."),
                                    plan(subgoals=revised), action("evaluate", text="Cedar")]
                    agent = cls(self.client, answer_mode="direct")
                    self.assertEqual(agent(task).answer, "Cedar")
                    self.assertFalse(self.replies)
                    self.assertEqual(len(agent.last_run["plans"]), 1 if ambiguous else 2)
                    context = self.requests[-1][1]
                    self.assertIn("Cedar", context["evidence"][0]["text"])
                    if ambiguous:
                        self.assertIn("Replan rejected", context["notice"])
                        self.assertEqual(context["plan"]["subgoals"][0]["id"], "bay")
                    else:
                        self.assertNotEqual(context["plan"]["subgoals"][0]["id"], "bay")

    def test_bad_contract_or_unavailable_fact_gets_one_fresh_interpretation(self):
        for agent in AGENTS:
            for first, fallback in ((conflicting_format(), True), (needs_context(), False)):
                with self.subTest(agent=agent.__name__, first=first["outcome"]["kind"]):
                    self.requests.clear()
                    self.replies = [first, plan(output_contract=dict(kind="text")),
                                    action("evaluate", text="violet"), assessment()]
                    solver = agent(self.client, answer_mode="review", max_calls=4 + int(fallback), force_best_answer=fallback)
                    result = solver(self.task)
                    self.assertEqual(result.answer, "violet")
                    self.assertTrue(result.metadata["verified"])
                    self.assertFalse(self.replies)
                    self.assertEqual(solver.last_run["calls"], 4)
                    self.assertEqual([name for name, _ in self.requests[:2]], ["Plan", "Plan"])
                    correction = self.requests[1][1]
                    self.assertEqual(correction["question"], self.task.question)
                    self.assertFalse(correction["evidence"])
                    self.assertNotIn("discarded-label", str(self.requests[1:]))
                    self.assertEqual(len(solver.last_run["plans"]), 1)
                    self.assertFalse(solver.last_run["memory"].entries)
                    self.fetch.assert_not_called()

    def test_source_name_stays_a_requirement_until_an_explicit_read(self):
        title = "Harbor timetable"
        task = Task("departure", f"Use the {title} to identify the final departure platform.")
        address = "https://example.org/departures.txt"
        self.fetch.return_value = (b"Harbor timetable. Last departure from platform F.", "departures.txt", "text/plain")
        for agent in AGENTS:
            with self.subTest(agent=agent.__name__):
                self.requests.clear()
                self.fetch.reset_mock()
                check = dict(assessment(ids=["e1"]), source_matches=[dict(source=title, evidence_id="e1")])
                self.replies = [needs_context(title), source_plan(title), read(address),
                                action("evaluate", text="F"), check]
                solver = agent(self.client, answer_mode="review")
                result = solver(task)
                self.assertEqual(result.answer, "F")
                self.assertTrue(result.metadata["verified"])
                self.assertFalse(self.replies)
                self.assertEqual([name for name, _ in self.requests[:2]], ["Plan", "Plan"])
                self.assertFalse(self.requests[2][1]["evidence"])
                self.assertEqual(solver.last_run["requirements"]["named_sources"], [title])
                self.fetch.assert_called_once()

    def test_explicit_multiline_list_needs_no_correction(self):
        task = Task("plants", "Return the names Larch and Sycamore in that order, one per line.")
        for agent in AGENTS:
            with self.subTest(agent=agent.__name__):
                self.requests.clear()
                self.replies = [plan(output_contract=dict(kind="list", item_count=2, separator="newline")),
                                action("evaluate", text="Larch\nSycamore")]
                solver = agent(self.client, answer_mode="direct")
                self.assertEqual(solver(task).answer, "Larch\nSycamore")
                self.assertEqual(solver.last_run["calls"], 2)
                self.assertFalse(self.replies)

    def test_changing_the_failure_does_not_restart_the_correction_allowance(self):
        for agent in AGENTS:
            for first in (needs_context(), conflicting_format()):
                for second in (needs_context(), conflicting_format()):
                    with self.subTest(agent=agent.__name__, first=first["outcome"]["kind"],
                                      second=second["outcome"]["kind"]):
                        self.requests.clear()
                        self.replies = [first, second]
                        solver = agent(self.client, profile="persistent")
                        with self.assertRaises(ValueError) as error:
                            solver(self.task)
                        self.assertNotIn("discarded-label", str(error.exception))
                        self.assertEqual([name for name, _ in self.requests], ["Plan", "Plan"])
                        self.assertIsNone(solver.last_run)
                        self.fetch.assert_not_called()

    def test_correction_cannot_consume_proposal_review_or_selection(self):
        for agent in AGENTS:
            for first in (needs_context(), conflicting_format()):
                with self.subTest(agent=agent.__name__, first=first["outcome"]["kind"]):
                    self.requests.clear()
                    self.replies = [first]
                    solver = agent(self.client, answer_mode="review", max_calls=4)
                    with self.assertRaises(ValueError):
                        solver(self.task)
                    self.assertEqual([name for name, _ in self.requests], ["Plan"])
                    self.assertIsNone(solver.last_run)

    def test_nonexistent_file_id_is_not_a_research_topic(self):
        run_tool = self.enterContext(patch("gaia_agent.tools.toolbox.Toolbox.run"))
        for agent in AGENTS:
            with self.subTest(agent=agent.__name__):
                self.requests.clear()
                self.replies = [needs_context("file_unavailable")]
                solver = agent(self.client)
                with self.assertRaises(ValueError):
                    solver(self.task)
                self.assertEqual([name for name, _ in self.requests], ["Plan"])
                self.assertIsNone(solver.last_run)
                run_tool.assert_not_called()
                self.fetch.assert_not_called()

    def test_missing_or_ambiguous_task_document_blocks_before_planning(self):
        task = Task("assignment", "Answer the question in the attached document.")
        store = EvidenceStore()
        other = store.put("archive.txt", "What was the old label? Old label: black.")
        current = store.put("current.txt", "What is the current label? Current label: green.")
        for agent in AGENTS:
            for inputs in ([], [other, current]):
                with self.subTest(agent=agent.__name__, count=len(inputs)):
                    self.requests.clear()
                    self.replies = [needs_context(), plan(), action("evaluate", text="invented")]
                    solver = agent(self.client, answer_mode="direct")
                    with self.assertRaises(ValueError):
                        solver(task, store=store, attachments=inputs)
                    self.assertFalse(self.requests)
                    self.assertIsNone(solver.last_run)
                    self.fetch.assert_not_called()
            with self.subTest(agent=agent.__name__, designated=True):
                self.replies = [needs_context(), plan(), action("evaluate", text="green")]
                solver = agent(self.client, answer_mode="direct")
                inputs = [other, ArtifactReference(current.id, role="question")]
                self.assertEqual(solver(task, store=store, attachments=inputs).answer, "green")
                reading, = solver.last_run["memory"].get_observations()
                self.assertEqual(list(reading.files), [current.id])
                self.assertFalse(self.replies)

    def test_quoted_and_negated_instructions_do_not_require_a_document(self):
        for agent in AGENTS:
            for question, answer in (
                ('A sign says "Answer the question in the attached document." What is its last word?', "document"),
                ("Do not answer the question in the attached document. The signal is amber. What color is it?", "amber"),
            ):
                with self.subTest(agent=agent.__name__, question=question):
                    self.requests.clear()
                    self.replies = [needs_context(), plan(), action("evaluate", text=answer)]
                    solver = agent(self.client, answer_mode="direct")
                    self.assertEqual(solver(Task("quoted", question)).answer, answer)
                    self.assertFalse(self.replies)
                    self.assertFalse(solver.last_run["memory"].entries)
                    self.fetch.assert_not_called()
