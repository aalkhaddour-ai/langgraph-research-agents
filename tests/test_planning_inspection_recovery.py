"""Planning inspections share the same recovery and protected calls in both graphs."""

import json
import os
import unittest
from unittest.mock import Mock, patch

from gaia_agent.agents.code.controller import CodeAgentController
from gaia_agent.agents.llm.controller import LLMAgentController
from gaia_agent.agents.planning import planning_inspection, record_plan
from gaia_agent.benchmark.course import Task
from gaia_agent.budget import BudgetExhausted, BudgetProfile, RunBudget
from gaia_agent.memory import ArtifactReference, EvidenceStore
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.toolbox import Toolbox
from tests.test_code_agent import assessment
from tests.test_director_workflows import AGENTS, action, plan
from tests.test_planning_revisions import task_plan


CONTROLLERS = (LLMAgentController, CodeAgentController)


def request(*sources):
    return dict(kind="context_required", missing="The requested value",
                reason="The original wording determines the task.", sources=list(sources))


class PlanningInspectionRecovery(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, SPACE_ID="", PYTHON_DOTENV_DISABLED="1"))
        self.enterContext(patch("gaia_agent.agents.code.controller.PythonWorkspace"))
        self.store = EvidenceStore()
        self.models = Mock()
        self.toolbox = Toolbox(self.store, self.models, allow_code=True)
        self.state = dict(question="Find the depot name.", memory=WorkingMemory(), attachments=[],
                          steps=0, attempts=[], outcome="inspection_needed")

    def run_script(self, solver, task, attachments, replies):
        requests = []

        def respond(models, role, instructions, payload, schema, **options):
            models.budget.charge_model_request(role)
            requests.append(json.loads(payload))
            return schema.model_validate(replies.pop(0))

        with patch("gaia_agent.models.Models._parse", autospec=True, side_effect=respond):
            result = solver(task, store=self.store, attachments=attachments)
        self.assertFalse(replies)
        return result, requests

    def test_exact_reserve_allows_a_local_read_and_complete_review(self):
        source = self.store.put("dispatch.txt", "Which depot is listed here? Depot: Kestral.")
        for agent in AGENTS:
            for fallback in (True, False):
                with self.subTest(agent=agent.__name__, fallback=fallback):
                    replies = [dict(outcome=request("e900", "file_unknown", source.id)),
                               plan(), action("evaluate", text="Kestral"), assessment(ids=["e1"])]

                    solver = agent(client=object(), answer_mode="review", max_calls=len(replies) + int(fallback),
                                   force_best_answer=fallback)
                    result, _ = self.run_script(solver, Task("dispatch", "Answer the question in this file."),
                                                [ArtifactReference(source.id, role="question")], replies)
                    self.assertTrue(result.metadata["verified"])
                    self.assertEqual(result.answer, "Kestral")
                    self.assertEqual(solver.last_run["calls"], 4)

    def test_optional_replan_can_recover_from_an_unavailable_source(self):
        source = self.store.put("depot.txt", "The depot is in Dover.")
        for agent in AGENTS:
            with self.subTest(agent=agent.__name__):
                replies = [plan(), action("read_file", source=source.id, offset=0),
                           action("replan", text="Check whether further instructions are available."),
                           dict(outcome=request("e400")), action("evaluate", text="Dover")]
                solver = agent(client=object(), answer_mode="direct")
                result, requests = self.run_script(solver, Task("depot", "Where is the depot?"), [source], replies)
                self.assertEqual(result.answer, "Dover")
                self.assertIn("Replanning blocked", requests[-1]["notice"])
                self.assertEqual(len(solver.last_run["plans"]), 1)
                self.assertIsNone(solver.last_run["pending_context"])
                self.assertEqual(len(solver.last_run["memory"].get_observations()), 1)

    def test_choose_an_affordable_reader_without_losing_the_replanning_reserve(self):
        photo = self.store.put("label.png", b"fixture", mime="image/png")
        notes = self.store.put("notes.txt", "The new label says Plymouth.")
        self.state.update(attachments=[photo.summary(), notes.summary()], pending_context=request(photo.id, notes.id))
        for controller in CONTROLLERS:
            with self.subTest(controller=controller.__name__):
                self.models.budget = RunBudget(BudgetProfile(max_calls=4))
                director = controller(self.models, self.toolbox, answer_mode="review")
                dispatch = director.next_step(self.state)
                self.assertEqual(dispatch[director.inspection_key].source, notes.id)
                self.models.budget.charge_model_request("earlier")
                with self.assertRaisesRegex(ValueError, "Insufficient budget"):
                    director.next_step(self.state)

    def test_reader_and_retry_cannot_use_planner_or_submission_calls(self):
        photo = self.store.put("label.png", b"fixture", mime="image/png")
        self.state.update(attachments=[photo.summary()], pending_context=request(photo.id))
        for controller in CONTROLLERS:
            for spare_calls in (0, 1, 2):
                with self.subTest(controller=controller.__name__, spare_calls=spare_calls):
                    budget = self.models.budget = RunBudget(BudgetProfile(max_calls=4 + spare_calls))
                    director = controller(self.models, self.toolbox, answer_mode="review")
                    if not spare_calls:
                        with self.assertRaisesRegex(ValueError, "Insufficient budget"):
                            director.next_step(self.state)
                        continue
                    dispatch = director.next_step(self.state)
                    self.assertEqual(dispatch["route"], "tool_executor")

                    def read_image(*args):
                        budget.charge_model_request("reader")
                        if spare_calls > 1:
                            budget.charge_model_request("reader", retry=True)
                        with self.assertRaises(BudgetExhausted):
                            budget.charge_model_request("reader", retry=True)
                        return "The sign reads Avon."

                    with patch("gaia_agent.tools.toolbox.analyze_image", side_effect=read_image):
                        result = director.tool_executor(self.state | dispatch)
                    self.assertEqual(result["outcome"], "inspected")
                    self.assertEqual(budget.remaining_model_calls(), 4)
                    self.assertEqual(director.next_step(self.state | result)["route"], "planner")
                    self.toolbox.tried.clear()

    def test_ambiguous_names_and_stale_hints_do_not_hide_an_explicit_id(self):
        sheets = [self.store.put("alias.csv", text) for text in ("label,name", "label,city")]
        self.state.update(attachments=[item.summary() for item in sheets],
                          pending_context=request("alias.csv", "file_unknown", "e80", sheets[1].id))
        step = planning_inspection(self.state, self.toolbox)
        self.assertEqual((step.action, step.source), ("analyze_spreadsheet", sheets[1].id))

    def test_ordinary_reader_preserves_the_next_proposal_and_review(self):
        photo = self.store.put("depot.png", b"fixture", mime="image/png")
        for agent in AGENTS:
            with self.subTest(agent=agent.__name__):
                solver = agent(client=object(), max_calls=5, force_best_answer=False)
                replies = [plan(), action("analyze_image", source=photo.id, text="Identify the depot"),
                           action("evaluate", text="Avon"), assessment(ids=["e1"])]

                def read_image(store, file, query, ask):
                    budget = ask.func.__self__.budget
                    budget.charge_model_request("reader")
                    with self.assertRaises(BudgetExhausted):
                        budget.charge_model_request("reader", retry=True)
                    return "The sign reads Avon."

                with patch("gaia_agent.tools.toolbox.analyze_image", side_effect=read_image):
                    result, _ = self.run_script(solver, Task("sign", "Read the attached file."),
                                                [ArtifactReference(photo.id, required=True)], replies)
                self.assertTrue(result.metadata["verified"])
                self.assertEqual(solver.last_run["calls"], 5)

    def test_stale_hint_can_fall_back_to_the_designated_task_only(self):
        other = self.store.put("other.txt", "unrelated")
        task = self.store.put("orders.md", "Find the depot name.")
        self.state.update(attachments=[other.summary(), dict(task.summary(), role="instructions")],
                          pending_context=request("e200"))
        self.assertEqual(planning_inspection(self.state, self.toolbox).source, task.id)

    def test_unavailable_hints_do_not_trigger_guesses_or_an_unrelated_read(self):
        other = self.store.put("other.txt", "unrelated")
        self.state.update(attachments=[other.summary()], pending_context=request("file_unavailable", "e404"))
        for controller in CONTROLLERS:
            with self.subTest(controller=controller.__name__):
                director = controller(self.models, self.toolbox)
                with self.assertRaisesRegex(ValueError, "Planning blocked.*No further authorized"):
                    director.next_step(self.state)
                active = self.state | record_plan(task_plan(), self.state, director.plans)
                active["pending_context"] = self.state["pending_context"]
                result = director.next_step(active)
                self.assertIsNone(result["pending_context"])
                self.assertNotIn("plan", result)
                self.assertIn("No further authorized", result["notice"])
                self.assertIn(result["route"], {"researcher", "director"})
                stopped = director.next_step(active | dict(outcome="stop", reason="No more specialist calls."))
                self.assertIsNone(stopped["pending_context"])
                self.assertIn("No more specialist calls", stopped["notice"])
                active["requirements"]["required_sources"] = [other.id]
                recovery = director.next_step(active)
                self.assertIn("Required source", recovery["notice"])
                blocked = director._decide(active | recovery)
                self.assertEqual((blocked["answer"], blocked["submission_status"]), ("", "unresolved"))
                self.assertIn(other.id, blocked["reason"])
                self.models.structured.assert_not_called()
                self.assertFalse(self.toolbox.tried)
