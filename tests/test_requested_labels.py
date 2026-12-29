"""A caller-defined label can look like a model reporting missing evidence."""

import unittest

from gaia_agent.agents.formatting import is_non_answer, output_issue
from gaia_agent.benchmark.course import Task
from tests import test_director_workflows as workflow
from tests.test_code_agent import assessment
from tests.test_director_workflows import AGENTS, action, plan


class RequestedLabels(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_explicit_labels_survive_both_workflows_in_all_modes(self):
        examples = (
            ("If the survey item is blank, use N/A. Survey item is blank.", "N/A"),
            ("Classify the status as Available, Unknown, or Offline. No reading was recorded.", "Unknown"),
        )
        for agent_class in AGENTS:
            for mode in ("direct", "review", "final"):
                for question, label in examples:
                    with self.subTest(agent=agent_class.__name__, mode=mode, label=label):
                        self.replies = [plan(output_contract={"kind": "literal"}), action("evaluate", text=label)]
                        if mode == "review":
                            self.replies.append(assessment())
                        elif mode == "final":
                            self.replies.append(dict(decision="keep", answer=label, basis="The label is required."))
                        agent = agent_class(self.client, max_calls=4, answer_mode=mode)
                        result = agent(Task("fixture", question))
                        self.assertEqual(result.answer, label)
                        self.assertTrue(agent.last_run["output_validation"]["valid"])
                        self.assertEqual(result.metadata["verified"], mode == "review")
                        self.assertFalse(self.replies)

    def test_conditions_quoted_labels_and_complete_choices(self):
        for question, label in (
            ("If no location was given, enter ‘Not provided’.", "Not provided"),
            ("If not recorded, use N/A.", "N/A"),
            ("Use NOT_FOUND for an absent code.", "NOT_FOUND"),
            ('Choose one from "In stock", "Unavailable", "Pending".', "Unavailable"),
            ("Label the observation as confirmed or inconclusive.", "Inconclusive"),
            ("Label it as one of Unknown, Ready and Busy.", "Unknown"),
            ("Answer with Unknown if evidence is absent.", "Unknown"),
            ("For missing values use only N/A.", "N/A"),
            ("The allowed labels are Unknown, Active, Offline.", "Unknown"),
            ("Classify each item as Unclear, Ready or Pending.", "Unclear"),
            ("Return one of A, B or Unknown.", "Unknown"),
            ('Return exactly "Unknown" if no timestamp exists.', "Unknown"),
            ("If unsure return “insufficient evidence”.", "Insufficient evidence"),
        ):
            with self.subTest(question=question):
                self.assertFalse(is_non_answer(question, label))

    def test_literal_contract_alone_or_a_mention_never_authorizes_a_refusal(self):
        for question, label in (
            ('The survey column contains "Unknown". Which field is missing?', "Unknown"),
            ("The survey responses use N/A for blank records. Which respondent was first?", "N/A"),
            ("Use the status column containing Available or Unknown. How many records?", "Unknown"),
            ("The table says return Unknown. Which item is listed?", "Unknown"),
            ("Do the records say Unknown?", "Unknown"),
            ("The signal is either Offline or Unknown. How many sensors failed?", "Unknown"),
            ('Translate “If missing, return exactly N/A.” into Spanish.', "N/A"),
            ('The input is `choose from Active, Unknown, Closed`. Count its words.', "Unknown"),
            ("Example: use N/A. What is the recorded code?", "N/A"),
            ("For example, return exactly Unknown. Which city hosted the event?", "Unknown"),
            ("Do not use N/A for a blank field.", "N/A"),
            ("Never classify this as Active, Unknown, or Closed.", "Unknown"),
            ("Use Unknown Soldier as the search term. Who was the author?", "Unknown"),
            ("Use N/A as the input value. What does the program print?", "N/A"),
            ("Choose from Open or Closed. The data also says Unknown.", "Unknown"),
            ("Choose from Known or Unknown Soldier.", "Unknown"),
            ("If the entry is N/A, return the team name.", "N/A"),
        ):
            with self.subTest(question=question):
                self.assertTrue(is_non_answer(question, label))
                self.assertTrue(output_issue(label, question, {"output_contract": {"kind": "literal"}}))
