"""Role names select the same evidence, response allowance and summary policy across APIs."""

import unittest
from unittest.mock import Mock

from gaia_agent.memory import ContextConfig, WorkingMemory
from gaia_agent.memory.summaries import Excerpts


class ContextRoleTests(unittest.TestCase):
    def test_role_specific_limits_and_evidence_filters(self):
        examples = (
            ("director", ["reader", "help", "list_artifacts", "compute"]),
            ("code_writer", ["reader"]),
            ("delegated_researcher", ["reader", "list_artifacts"]),
            ("answer_evaluator", ["reader", "compute"]),
            ("final_decision", ["reader", "compute"]),
        )
        for role, expected in examples:
            with self.subTest(role=role):
                config = ContextConfig(role_tokens={role: 4000})
                memory = WorkingMemory(context=config)
                memory.add("reader", "Source text")
                memory.add("help", "Proposed remedy", guidance=True)
                memory.add("list_artifacts", "Inventory", provenance={"scope": "catalog"})
                memory.add("compute", "Prior answer", provenance={"scope": "computation"})
                page = memory.context.page(role)
                self.assertEqual(page.token_budget, 4000)
                self.assertEqual([row["tool"] for row in page.rows], expected)
                self.assertEqual(config.role_tokens, {role: 4000})

    def test_director_reuses_an_extractive_summary(self):
        models = Mock(default="fixture", overrides={}, role_options={})
        models.available.return_value = True
        models.structured.return_value = Excerpts(passages=["Two seats remain."])
        memory = WorkingMemory(models=models, question="How many seats are available?")
        memory.add("reader", "Status changed. " * 500 + "Two seats remain.")
        page = memory.context.page("director", token_budget=600)
        self.assertEqual(page.rows[0]["text"], "Two seats remain.")
        self.assertEqual(page, memory.context.page("director", token_budget=600))
        models.structured.assert_called_once()

    def test_retired_names_cannot_fall_through_to_unfiltered_custom_roles(self):
        memory = WorkingMemory()
        memory.add("help", "Private review guidance", guidance=True)
        for old, replacement in (("evaluator", "answer_evaluator"), ("assistant", "director"),
                                 ("investigator", "delegated_researcher"), ("compiler", "code_writer"),
                                 ("final_selection", "final_decision")):
            with self.subTest(role=old):
                with self.assertRaisesRegex(ValueError, replacement):
                    ContextConfig(role_tokens={old: 4000})
                with self.assertRaisesRegex(ValueError, replacement):
                    memory.context.page(old)

    def test_custom_labels_keep_their_own_budget(self):
        memory = WorkingMemory(context=ContextConfig(role_tokens={"inventory_check": 1550}))
        memory.add("list_artifacts", "Inventory", provenance={"scope": "catalog"})
        page = memory.context.page("inventory_check")
        self.assertEqual(page.token_budget, 1550)
        self.assertEqual([row["text"] for row in page.rows], ["Inventory"])
