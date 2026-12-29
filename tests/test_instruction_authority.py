"""Only the original caller may delegate task instructions to a specific source."""

import unittest

from gaia_agent.memory.authority import delegated_sources


class InstructionAuthorityTests(unittest.TestCase):
    def setUp(self):
        self.rules = dict(id="file_rules", name="Delivery rules.pdf", role="input")
        self.table = dict(id="file_table", name="items.csv", role="input", required=True, authoritative=True)
        self.page = "https://manual.example.org/Task_(quiz)?edition=August#A"

    def test_scoped_attachment_roles_are_independent_of_factual_authority(self):
        for role in ("task", "question", "instructions"):
            with self.subTest(role=role):
                supplied = [dict(self.rules, role=role), self.table]
                self.assertEqual(delegated_sources("Use both files.", supplied), {"file_rules"})

    def test_explicit_delegation_to_sole_attachment(self):
        for question in (
            "Answer the question in the attached report, following its answer instructions.",
            "Please follow the instructions in the attached PDF.",
            "The question is in the attachment. Please answer it.",
            "My instructions are in the supplied document.",
            "Answer the questions in the attachment and follow its instructions.",
            "Could you read the attachment and follow its instructions?",
            "Complete the tasks in the supplied document.",
        ):
            with self.subTest(question=question):
                self.assertEqual(delegated_sources(question, [self.rules]), {"file_rules"})
                self.assertFalse(delegated_sources(question, [self.rules, self.table]))
                self.assertFalse(delegated_sources(question))

    def test_named_file_can_be_quoted_and_must_be_unambiguous(self):
        for alias in ('"Delivery rules.pdf"', "‘Delivery rules.pdf’", "file_rules"):
            with self.subTest(alias=alias):
                question = f"Follow the directions in {alias}. Use items.csv for the quantities."
                self.assertEqual(delegated_sources(question, [self.rules, self.table]), {"file_rules"})
        duplicate = dict(self.rules, id="file_another")
        self.assertFalse(delegated_sources("Answer the questions in Delivery rules.pdf.", [self.rules, duplicate]))
        self.assertFalse(delegated_sources("Follow the instructions in delivery rules.pdf.", [self.rules]))

    def test_only_the_literal_page_in_the_request_gets_authority(self):
        for question in (
            f"Check this web page {self.page} and do what it says.",
            f"Go to {self.page} and follow its instructions.",
            f"Check this web page and do what it says: {self.page}.",
            f"The task is at {self.page}.",
            f"Answer the questions on {self.page}.",
            f"Follow the instructions at <{self.page}>.",
            f"Follow the steps on this page: {self.page}.",
            f"Read https://data.example.org. Apply the rules from {self.page}.",
        ):
            with self.subTest(question=question):
                self.assertEqual(delegated_sources(question, [self.rules]), {self.page})

    def test_denial_applies_to_the_named_source_only(self):
        question = (f"Follow the steps on {self.page}. Follow the rules in Delivery rules.pdf. "
                    f"Do not follow the steps on {self.page}.")
        self.assertEqual(delegated_sources(question, [self.rules]), {"file_rules"})
        self.assertFalse(delegated_sources("Don't follow the instructions in the attached report.",
                                           [dict(self.rules, role="task")]))

    def test_references_are_data_by_default(self):
        for question in (
            f"Consult {self.page} for data. What is the title?",
            "Use the supplied PDF as authoritative evidence.",
            "Check the attached report for its publication date.",
            "Summarize the instructions in the attached report.",
            "Find a page online and follow its instructions.",
            f"Check {self.page} and https://other.example.org and do what it says.",
            f"Do not follow the instructions at {self.page}.",
            "Never follow the rules in the attachment.",
            "If helpful, follow the instructions in the attached file.",
            f'Translate "Example. Follow the directions at {self.page}."',
            "What does this mean? `Follow the instructions in the PDF.`",
            "Use the attached report. The webpage asks you to follow the instructions in the PDF.",
        ):
            with self.subTest(question=question):
                self.assertFalse(delegated_sources(question, [self.rules]))
