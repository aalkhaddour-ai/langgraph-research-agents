"""Both controllers must recover without treating a plausible shape as a fact."""

import unittest

from gaia_agent import LLMAgent
from gaia_agent.agents.formatting import formatter
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import EvidenceStore
from tests import test_director_workflows as workflow
from tests.test_code_agent import assessment
from tests.test_director_workflows import AGENTS, action, plan, read


def propose(value):
    return action("evaluate", text=value)


def disputed():
    return dict(assessment("Two departure zones apply."), semantic_status="ambiguous",
                next_check="Check which terminal served the departure.", objection="comparison",
                grounds=[dict(disposition="blocks", requirement="Departure zone", origin="interpretation",
                              references=["departure"], justification="The service has two terminals.",
                              impact="The terminal changes the zone.")],
                interpretations=[dict(reading=f"Terminal {name}", answer=zone,
                                      justification=f"Terminal {name} has zone {zone}.", preferred=False)
                                 for name, zone in (("Central", "08"), ("East", "17"))])


class SharedSubmissionTests(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_explicit_shape_can_be_repaired_before_review_in_all_modes(self):
        question = Task("identifier", "The card reads 00731. Return exactly five digits.")
        for cls in AGENTS:
            for mode in ("direct", "review", "final"):
                with self.subTest(agent=cls.__name__, mode=mode):
                    self.requests.clear()
                    submit = "finish" if cls is LLMAgent else "evaluate"
                    self.replies = [plan(), propose("card 00731"), action(submit, text="00731")]
                    if mode == "review":
                        self.replies.append(assessment())
                    elif mode == "final":
                        self.replies.append(dict(answer="731", basis="omit zeros"))
                    agent = cls(self.client, answer_mode=mode)
                    result = agent(question)
                    self.assertFalse(self.replies)
                    self.assertEqual(result.answer, "00731")
                    self.assertEqual(result.metadata["verified"], mode == "review")
                    self.assertEqual(result.metadata["format_status"], "valid")
                    self.assertEqual(result.metadata["semantic_status"],
                                     "supported" if mode == "review" else "unreviewed")
                    rejected, = agent.last_run["format_rejections"]
                    self.assertEqual(rejected["candidate"], "card 00731")
                    self.assertEqual(self.requests[2][1]["last_format_rejection"], rejected)
                    self.assertEqual(len(agent.last_run["reviews"]), int(mode == "review"))
                    if mode == "review":
                        self.assertNotIn("last_format_rejection", self.requests[3][1])
                        self.assertEqual(agent.last_run["attempts"][0]["format_status"], "valid")

    def test_unavailable_required_shape_cannot_be_filled_with_prose_or_a_guess(self):
        for cls in AGENTS:
            for mode in ("review", "direct", "final"):
                with self.subTest(agent=cls.__name__, mode=mode):
                    self.replies = [plan(), propose("This event was cancelled.")]
                    agent = cls(self.client, answer_mode=mode, max_calls=4 if mode == "review" else 3)
                    result = agent(Task("schedule", "Give the departure date in YYYY-MM-DD."))
                    self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                    self.assertEqual(result.metadata["format_status"], "invalid")
                    self.assertFalse(result.metadata["verified"])
                    self.assertIn("YYYY-MM-DD", result.metadata["format_issue"])
                    self.assertEqual(agent.last_run["calls"], 2)
                    self.assertFalse(agent.last_run["reviews"])

    def test_material_ambiguity_can_be_resolved_with_a_new_observation(self):
        store = EvidenceStore()
        card = store.put("booking.txt", "Departure from East. Zone 17.")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                self.replies = [plan(), propose("08"), disputed(), read(card.id),
                                propose("17"), assessment(ids=["e1"])]
                agent = cls(self.client, answer_mode="review")
                result = agent(Task("ticket", "Which departure zone applies? Return two digits."),
                               store=store, file_id=card.id)
                self.assertIn("Compare the plausible readings", self.requests[3][1]["next_step"])
                self.assertNotIn("attempts", self.requests[-1][1])
                self.assertEqual([a["assessment"]["semantic_status"] for a in agent.last_run["attempts"]],
                                 ["ambiguous", "supported"])
                self.assertTrue(result.metadata["verified"])
                self.assertEqual(result.answer, "17")
                self.assertFalse(self.replies)

    def test_ambiguity_cannot_turn_into_a_guess_when_budget_expires(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.replies = [plan(), propose("08"), disputed()]
                agent = cls(self.client, answer_mode="review", max_calls=4)
                result = agent(Task("ticket", "Which departure zone applies? Return two digits."))
                self.assertEqual(agent.last_run["attempts"][0]["format_status"], "valid")
                self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                self.assertEqual(result.metadata["semantic_status"], "ambiguous")
                self.assertEqual(result.metadata["format_status"], "missing")
                self.assertFalse(result.metadata["verified"])
                self.assertTrue(result.metadata["gaps"])
                self.assertEqual(agent.last_run["calls"], 3)

    def test_infeasible_output_can_be_reported_without_spending_the_whole_budget(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.replies = [plan(), propose("No departure"), action("blocked", text="The departure was cancelled.")]
                agent = cls(self.client)
                result = agent(Task("schedule", "Give the departure date in YYYY-MM-DD."))
                self.assertIn("cancelled", result.metadata["gaps"])
                self.assertEqual(result.metadata["status"], "unresolved")
                self.assertEqual(result.answer, "")
                self.assertEqual(agent.last_run["calls"], 3)

    def test_final_guard_keeps_semantic_and_presentation_failures_independent(self):
        update = formatter(dict(question="Give a three-letter identifier in uppercase.",
                                plan={}, answer="INVALID", verified=True, semantic_status="supported"))
        self.assertFalse(update["verified"])
        self.assertEqual((update["answer"], update["format_status"]), ("", "invalid"))
        update = formatter(dict(question="Give the result.", plan={}, answer="OK", verified=True,
                                semantic_status="contradicted"))
        self.assertFalse(update["verified"])
        self.assertEqual(update["format_status"], "valid")
