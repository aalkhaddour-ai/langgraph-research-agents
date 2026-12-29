"""Reproduce the rejection, repeated proposal and recovery sequence with unrelated tasks."""

import json
import unittest
from unittest.mock import Mock, patch

from gaia_agent import CodeAgent, LLMAgent
from gaia_agent.agents.settings import SearchConfig
from gaia_agent.agents.llm.controller import LLMAgentController
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import EvidenceStore
from gaia_agent.memory.working_memory import WorkingMemory
from tests import test_director_workflows as workflow
from tests.test_code_agent import assessment, check, program
from tests.test_director_workflows import AGENTS, action, plan, read


class ReviewRecovery(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_untried_coverage_gap_gets_one_opportunity_to_inspect(self):
        source = EvidenceStore()
        card = source.put("register.txt", "The final entry is cobalt.")
        rejected = dict(assessment("Partial list"), objection="coverage", next_check="Check the last entry.")
        candidate = action("evaluate", text="red")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                self.replies = [plan(), candidate, rejected, candidate, action("blocked", text="No result."),
                                read(card.id), action("evaluate", text="cobalt"), assessment(ids=["e1"])]
                agent = cls(self.client, answer_mode="review", search=SearchConfig(allowance=0))
                result = agent(Task("register", "Which color is last?"), store=source, file_id=card.id)
                self.assertIn("No evidence operation", self.requests[5][1]["notice"])
                self.assertEqual(result.answer, "cobalt")
                self.assertTrue(result.metadata["verified"])
                self.assertFalse(self.replies)

    def test_reassessment_is_bounded_and_respects_disabled_search(self):
        rejected = dict(assessment("Missing dates"), objection="comparison", next_check="Compare the dates.")
        candidate = action("evaluate", text="Tuesday")
        blocked = action("blocked", text="Only a confidential ledger records the dates.")
        for cls in AGENTS:
            for allowance in (0, 3):
                with self.subTest(agent=cls.__name__, allowance=allowance):
                    self.requests.clear()
                    self.replies = [plan(), candidate, rejected, candidate, blocked]
                    if allowance:
                        self.replies.append(blocked)
                    self.replies.append(dict(answer="Tuesday", basis="Unconfirmed"))
                    agent = cls(self.client, answer_mode="review", search=SearchConfig(allowance=allowance))
                    result = agent(Task("delivery", "Which day is more likely?"))
                    self.assertFalse(result.metadata["verified"])
                    self.assertFalse(self.replies)
                    self.assertFalse(agent.last_run["memory"].events)

    def test_subgoal_method_is_local_and_the_assembled_answer_gets_review(self):
        target = dict(id="subtotal", target="Count the crates", depends_on=[], success_criteria="Supply the count")
        assignment = dict(scope="subgoal", target=target["target"], subgoal_id=target["id"])
        method = dict(inputs="crates", algorithm="Multiply rows by columns", validation="Count again",
                      capabilities=[], solver_command=None)
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                self.workspace.run.return_value = json.dumps(dict(answer="12", facts={"crates": 12}))
                self.replies = [plan(subgoals=[target]), action("compute", text=target["target"],
                                method=method, assignment=assignment), program("return answer(4 * 3)"), check(),
                                action("evaluate", text="14"), assessment(ids=["e1"])]
                agent = cls(self.client, answer_mode="review")
                result = agent(Task("stock", "Four rows of three crates plus two loose items. How many in all?"))
                self.assertEqual(self.requests[2][1]["method"]["algorithm"], method["algorithm"])
                proof = self.requests[-1][1]["evidence"][0]["provenance"]
                self.assertEqual(proof["scope"], "prerequisite")
                self.assertNotIn("computation", proof)
                self.assertNotIn("bound_inputs", proof["prerequisite"])
                self.assertEqual(result.answer, "14")
                self.assertTrue(result.metadata["verified"])
                self.assertIsNone(agent.last_run.get("assignment_method"))
                self.assertNotIn("method", agent.last_run["execution"])
                self.assertFalse(self.replies)

    def test_rewording_a_failed_revision_does_not_reset_the_repair_window(self):
        source = EvidenceStore()
        memo = source.put("legend.txt", "The symbol means west.")
        problems = ["No legend", "Missing key", "Legend unreadable", "Unknown mark"]
        self.workspace.run.side_effect = [json.dumps(dict(problem=p)) for p in problems]
        self.replies = [plan(), action("compute", text="Determine direction"),
                        *(program(f"return revise({p!r})") for p in problems), read(memo.id),
                        action("evaluate", text="west"), assessment(ids=["e1"])]
        agent = CodeAgent(self.client, answer_mode="review")
        result = agent(Task("bearing", "Which direction does the mark indicate?"), store=source, file_id=memo.id)
        self.assertIn("Repeated execution failure", self.requests[6][1]["notice"])
        self.assertEqual(result.answer, "west")
        self.assertTrue(result.metadata["verified"])
        self.assertFalse(self.replies)

    def test_delegated_revision_loop_returns_control_to_parent(self):
        question = "Only the late shift starts on Thursday. Which shift starts on Thursday?"
        problems = ["No shift data", "Need the roster", "Missing start day", "Insufficient dates"]
        self.workspace.run.side_effect = [json.dumps(dict(problem=p)) for p in problems]
        self.replies = [plan(), action("compute", text=question, assignment=dict(scope="question", target=question)),
                        *(program(f"return revise({p!r})") for p in problems),
                        action("finish", text="late"), assessment()]
        agent = LLMAgent(self.client, answer_mode="review")
        result = agent(Task("roster", question))
        self.assertIn("Repeated execution failure", self.requests[6][1]["notice"])
        self.assertEqual(self.requests[6][0], "Action")
        self.assertEqual(result.answer, "late")
        self.assertFalse(self.replies)

    def test_host_veto_gives_both_agents_a_specific_correction(self):
        task = Task("color", "The badge is amber. What color is the badge?")
        verbose = "The answer is amber, according to the description."
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                self.replies = [
                    plan(), action("evaluate", text=verbose),
                    dict(assessment(), derived_answer="amber", next_check="none"),
                    action("finish" if cls is LLMAgent else "evaluate", text="amber"),
                    dict(assessment(), derived_answer="amber"),
                ]
                agent = cls(self.client, answer_mode="review")
                result = agent(task)
                self.assertEqual(result.answer, "amber")
                self.assertTrue(result.metadata["verified"])
                self.assertIn("only the requested answer", self.requests[3][1]["next_step"])
                self.assertFalse(agent.last_run["attempts"][0]["assessment"]["sufficient"])
                self.assertFalse(self.replies)

    def test_duplicate_and_invalid_reply_do_not_discard_review_or_repeat_review(self):
        question = Task("status", "Which color marks the revised batch?")
        check = "Inspect the corrected batch record for its color."
        store = EvidenceStore()
        card = store.put("revision.txt", "The revised batch is marked green.")
        rejected = dict(assessment("Old version"), objection="coverage", next_check=check)
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                proposal = action("evaluate", text="red")
                self.replies = [
                    plan(), proposal, rejected, proposal, action("done"),
                    read(card.id), action("evaluate", text="green"), assessment(ids=["e1"]),
                ]
                agent = cls(self.client, answer_mode="review")
                result = agent(question, store=store, file_id=card.id)
                self.assertEqual(result.answer, "green")
                self.assertTrue(result.metadata["verified"])
                self.assertFalse(self.replies)
                for _, request in self.requests[3:6]:
                    self.assertIn(check, request["next_step"])
                self.assertNotIn(check, self.requests[-2][1].get("next_step", ""))
                self.assertNotIn(check, str(self.requests[-1][1]))
                self.assertEqual(len(agent.last_run["attempts"]), 2)

    def test_concrete_blocker_allows_only_unverified_selection(self):
        blocker = "The older revision is unavailable and there is no alternate source."
        duplicate = action("evaluate", text="A")
        for cls in AGENTS:
            for strict in (False, True):
                with self.subTest(agent=cls.__name__, strict=strict):
                    self.requests.clear()
                    self.replies = [plan(), duplicate, assessment("Unconfirmed"), duplicate,
                                    action("blocked", text=blocker)]
                    agent = cls(self.client, answer_mode="review", force_best_answer=not strict)
                    task = Task("sample", "Which version is likely?")
                    if strict:
                        with self.assertRaisesRegex(ValueError, "No verified candidate"):
                            agent(task)
                    else:
                        self.replies.append(dict(answer="A", basis="Only a guess"))
                        result = agent(task)
                        self.assertFalse(result.metadata["verified"])
                        self.assertIn(blocker, agent.last_run["decision_context"]["stopped"])
                    self.assertEqual(self.requests[4][0], "EvidenceAction")
                    self.assertFalse(self.replies)

    def test_recovery_excludes_submission_until_evidence_changes(self):
        source = EvidenceStore()
        note = source.put("log.txt", "The shipment arrived on Tuesday.")
        candidate = action("evaluate", text="Tuesday")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                self.replies = [plan(), candidate, assessment("Need a timestamp"), candidate,
                                action("blocked", text="  "), candidate, read(note.id),
                                candidate, assessment(ids=["e1"])]
                agent = cls(self.client, answer_mode="review")
                result = agent(Task("delivery", "Which day did the shipment arrive?"),
                               store=source, file_id=note.id)
                self.assertTrue(result.metadata["verified"])
                self.assertEqual([name for name, _ in self.requests[4:7]], ["EvidenceAction"] * 3)
                self.assertEqual(len(agent.last_run["attempts"]), 2)
                self.assertFalse(self.replies)

    def test_plan_number_alone_cannot_reopen_rejected_answer(self):
        candidate = action("evaluate", text="north")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                self.replies = [
                    plan(), candidate, assessment("Need a reading"), action("replan", text="Check direction"),
                    plan(), candidate, action("blocked", text="No map is available."),
                    dict(answer="north", basis="Unconfirmed estimate"),
                ]
                agent = cls(self.client, answer_mode="review")
                result = agent(Task("map", "Which direction faces the entrance?"))
                self.assertFalse(result.metadata["verified"])
                self.assertEqual(len(agent.last_run["attempts"]), 1)
                self.assertEqual(self.requests[6][0], "EvidenceAction")
                self.assertFalse(self.replies)

    def test_stalled_after_a_search_must_not_prompt_for_another_proposal(self):
        model = Mock()
        controller = LLMAgentController(model, Mock(allow_code=False))
        assessment_data = dict(assessment("Incomplete"), next_check="Check the author list.")
        state = dict(question="Who wrote this?", plan={}, attempts=[
            dict(candidate="Eva", assessment=assessment_data, evidence_ids=[], step=1)
        ], operation=Mock(tool="web_search"), outcome="stalled", steps=2, stalled=1,
                     memory=WorkingMemory())
        with patch.object(controller, "_select") as select:
            controller._choose(state)
            self.assertIn("Check the author list.", select.call_args.kwargs["next_step"])
            self.assertNotIn("Propose the bare answer", select.call_args.kwargs["next_step"])
            self.assertEqual(select.call_args.args[2].__name__, "EvidenceAction")
