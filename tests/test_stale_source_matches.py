"""A citation is part of one proposal. Recovery cannot assign it to a new result."""

import json
import unittest
from unittest.mock import patch

from gaia_agent import CodeAgent
from gaia_agent.benchmark.course import Task
from gaia_agent.budget import BudgetProfile
from tests import test_director_workflows as workflow
from tests.test_code_agent import check, program
from tests.test_director_workflows import AGENTS, action, plan, read


TITLE = "Service calendar"
QUESTION = "Use the Service calendar to get the event start. Return exactly two digits."


def calendar_plan():
    initial = plan(output_contract=dict(kind="literal"))
    initial["outcome"]["source_mentions"] = [
        dict(name=TITLE, role="required_reading", task_quote="Use the Service calendar")
    ]
    return initial


def proposed(value, reading):
    return action("evaluate", text=value, source_matches=[dict(source=TITLE, evidence_id=reading)])


class ProposalBindings(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def recover(self, mode, invalid, *, matching):
        self.requests.clear()
        answer = "17"
        initial = (b"Service calendar. The start is not yet listed.", "draft.txt", "text/plain")
        title = TITLE if matching else "Unrelated timetable"
        later = (f"{title}. Doors open at {answer}".encode(), "announcement.txt", "text/plain")
        self.workspace.run.return_value = json.dumps(dict(answer=answer, evidence=["e2"], facts={"hour": answer}))
        code = ("row = inputs['observations'][-1]\n"
                "hour = row['text'].split()[-1]\n"
                "return answer(hour, [row['id']], {'hour': hour})")
        keep = dict(decision="keep", answer=answer, basis="The new reading confirms the computed hour.")

        def rebind():
            # A premature selection would otherwise fail inside the mocked provider
            # before the test could inspect the actual routing and stale citation.
            if self.requests[-1][0] == "Selection":
                return keep
            if matching:
                return proposed(answer, "e2")
            return action("blocked", text="The only published hour belongs to a different schedule.")

        self.replies = [
            calendar_plan(), read("https://example.org/draft.txt"), proposed(invalid, "e1"),
            read("https://example.org/announcement.txt"),
            action("compute", text=QUESTION, assignment=dict(scope="question", target=QUESTION)),
            program(code), check(), rebind,
        ]
        if matching and mode == "final":
            self.replies.append(keep)
        agent = CodeAgent(self.client, answer_mode=mode, max_calls=12)
        with patch("gaia_agent.tools.sources.fetch_url", side_effect=[initial, later]) as fetch:
            result = agent(Task("schedule", QUESTION))
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(self.requests[6][0], "ExecutionAudit")
        self.assertEqual([name for name, _ in self.requests[7:]],
                         ["Research", "Selection"] if matching and mode == "final" else ["Research"])
        self.assertFalse(self.replies)
        return result, agent.last_run

    def test_unrelated_computation_cannot_inherit_a_non_answer_citation(self):
        for mode in ("direct", "final"):
            with self.subTest(mode=mode):
                result, _ = self.recover(mode, "Unknown", matching=False)
                self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))

    def test_new_computed_value_can_receive_its_own_citation_after_recovery(self):
        for mode in ("direct", "final"):
            for invalid in ("Unknown", "7"):
                with self.subTest(mode=mode, invalid=invalid):
                    result, run = self.recover(mode, invalid, matching=True)
                    self.assertEqual(result.answer, "17")
                    self.assertEqual([m.evidence_id for m in run["source_matches"]], ["e2"])
                    if invalid == "7":
                        self.assertEqual(run["format_rejections"][0]["candidate"], invalid)
                    if mode == "final":
                        self.assertEqual(self.requests[-1][1]["source_matches"],
                                         [dict(source=TITLE, evidence_id="e2")])

    def test_final_abstention_has_no_submitted_citation_in_either_workflow(self):
        profile = BudgetProfile(max_calls=None, timeout=None, window_steps=10, reassess_at=4)
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                self.replies = [calendar_plan(), read("https://example.org/year.txt"), proposed("15", "e1"),
                                dict(decision="unresolved", answer="", basis="The schedule belongs to a prior year.")]
                agent = cls(self.client, answer_mode="final", profile=profile)
                data = (b"Service calendar. Last year the doors opened at 15.", "year.txt", "text/plain")
                with patch("gaia_agent.tools.sources.fetch_url", return_value=data):
                    result = agent(Task("schedule", QUESTION))
                self.assertEqual(self.requests[-1][1]["source_matches"], [dict(source=TITLE, evidence_id="e1")])
                self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                self.assertFalse(agent.last_run.get("source_matches"))
                self.assertGreater(agent.last_run["windows"], 0)
                self.assertFalse(self.replies)

    def test_first_valid_proposal_keeps_its_binding_without_extra_research(self):
        for mode in ("direct", "final"):
            with self.subTest(mode=mode):
                self.requests.clear()
                self.replies = [calendar_plan(), read("https://example.org/notice.txt"), proposed("09", "e1")]
                if mode == "final":
                    self.replies.append(dict(decision="keep", answer="09", basis="Published opening time."))
                agent = CodeAgent(self.client, answer_mode=mode)
                data = (b"Service calendar. Doors open at 09.", "notice.txt", "text/plain")
                with patch("gaia_agent.tools.sources.fetch_url", return_value=data):
                    result = agent(Task("schedule", QUESTION))
                self.assertEqual(result.answer, "09")
                self.assertEqual([m.evidence_id for m in agent.last_run["source_matches"]], ["e1"])
                self.assertEqual(len(self.requests), 3 + int(mode == "final"))
                self.assertFalse(self.replies)
