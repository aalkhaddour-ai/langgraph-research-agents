"""Verify numeric rendering against the question, independently of planner confidence."""

import unittest
from unittest.mock import Mock

from openai.lib._pydantic import to_strict_json_schema

from gaia_agent.agents.formatting import OutputFormat, output_issue, planned_answer
from gaia_agent.agents.planning import Plan
from tests.planning_fixture import configured_recording
from gaia_agent.memory.working_memory import WorkingMemory
from tests.test_output_paths import plan


class UnitRequests(unittest.TestCase):
    amount = dict(kind="decimal", unit="EUR", unit_symbol="€", decimal_places=2)

    def test_scale_and_pricing_context_do_not_request_display(self):
        question = "The menu lists €9.50. Give the total in EUR with two decimals."
        for quote in (None, "", "   ", "EUR", "€", "Print the currency symbol"):
            with self.subTest(quote=quote):
                # Old traces can carry a guessed display flag.
                spec = dict(self.amount, include_unit=True, unit_request=quote)
                contract = dict(output_format=spec)
                self.assertEqual(planned_answer("€12.5", question, contract), "12.50")
                self.assertTrue(output_issue("€12.50", question, contract))
                self.assertFalse(output_issue("12.50", question, contract))

    def test_declared_unit_on_a_scalar_mislabeled_as_text(self):
        spec = dict(kind="text", unit="GBP", unit_symbol="£")
        contract = dict(output_format=spec)
        question = "Give the total in GBP."
        self.assertEqual(planned_answer("£1,250.60", question, contract), "1250.60")
        self.assertEqual(planned_answer("12 GBP", question, contract), "12")
        for value in ("£5 to £9", "Book of GBP", "007", "£5 per day", "11 kg"):
            self.assertEqual(planned_answer(value, question, contract), value)
        spec["unit_request"] = "Show the unit"
        self.assertEqual(planned_answer("£2", question + " Show the unit.", contract), "£2")
        self.assertEqual(planned_answer("£2", question, contract), "2")
        spec["kind"] = "literal"
        self.assertEqual(planned_answer("£2", question, contract), "£2")

    def test_exact_quote_must_actually_request_display(self):
        for question, quote, expected in (
            ("Give your answer in USD with two decimal places.", "in USD", "12.50"),
            ("Give your answer in US dollars.", "Give your answer in US dollars.", "12.50"),
            ("Return the result as a dollar amount.", "Return the result as a dollar amount.", "12.50"),
            ("Use the $60 rate.", "Use the $60 rate.", "12.50"),
            ("Do not include a sign.", "include a sign", "12.50"),
            ("No symbol, please.", "No symbol", "12.50"),
            ("Include a currency symbol.", "Include a currency symbol", "$12.50"),
            ("Prefix your answer with $.", "Prefix your answer with $", "$12.50"),
            ("Output with its label.", "with its label", "$12.50"),
        ):
            with self.subTest(question=question):
                spec = dict(self.amount, unit="USD", unit_symbol="$", unit_request=quote)
                self.assertEqual(planned_answer("$12.5", question, dict(output_format=spec)), expected)

    def test_grounded_display_survives_replanning(self):
        quote = "Include the currency symbol"
        question = "Price in EUR? Include the\ncurrency symbol."
        state = dict(question=question, memory=WorkingMemory(), attempts=[], steps=0)
        toolbox = Mock(allow_code=False, disabled_features=())
        for spec in (dict(self.amount, unit_request=quote), dict(kind="integer")):
            saved = configured_recording(Plan(**plan(spec)), state, toolbox)
            self.assertTrue(saved["output_format"]["include_unit"])
            self.assertEqual(planned_answer("€12.5", question, saved), "€12.50")
            self.assertTrue(output_issue("12.50", question, saved))
            state["plan"] = saved

    def test_task_document_display_rule_survives_review_and_formatting(self):
        from gaia_agent.agents.answer_selection import final_input
        from gaia_agent.agents.formatting import formatter
        from gaia_agent.agents.planning import execution_plan, record_plan
        from gaia_agent.agents.review.checks import review_candidate
        from gaia_agent.agents.contracts import Assessment
        from tests.test_planning_revisions import task_plan
        from tests.test_code_agent import assessment

        quote = "Include the currency symbol"
        contract = dict(self.amount, unit_request=quote)
        data_only = "What price does the file list?"
        delegated = "Answer the question in this file."
        for question, role, reading, expected in (
            (data_only, "question", quote, "€12.50"),
            (data_only, "input", quote, "12.50"),
            (delegated, "input", quote, "€12.50"),
            (delegated, "task", "Do not include the currency symbol", "12.50"),
        ):
            with self.subTest(question=question, role=role, reading=reading):
                state = dict(question=question, attempts=[], steps=1,
                             attachments=[dict(id="file_x", role=role)], memory=WorkingMemory())
                state["memory"].add("read_document", reading, files=["file_x"],
                                    provenance={"extracted_text": True})
                state.update(record_plan(task_plan(output=contract), state, []))
                for contract_view in (execution_plan(state), final_input(state, expected, "")["plans"][0]):
                    self.assertEqual(planned_answer("€12.5", state["question"], contract_view), expected)
                snapshot = dict(question=state["question"], candidate=expected, requirements=state["requirements"],
                                output_contract=contract, evidence=state["memory"].context.rows("answer_evaluator"))
                judgment = review_candidate(Assessment(**assessment(ids=["e1"])), snapshot, None,
                                            execution_plan(state))
                self.assertTrue(judgment.sufficient, judgment)
                self.assertTrue(formatter(dict(state, answer=expected, verified=True))["verified"])

    def test_multiword_unit_does_not_invalidate_a_number(self):
        question = "Give the distance in nautical miles."
        contract = dict(output_format=dict(kind="decimal", unit="nautical miles"))
        self.assertFalse(output_issue("42", question, contract))
        self.assertEqual(planned_answer("42 nautical miles", question, contract), "42")
        for unsafe in ("- miles", "1 mile", "miles\nor"):
            contract["output_format"]["unit"] = unsafe
            self.assertTrue(output_issue("42", question, contract))

    def test_only_the_quote_is_a_planner_choice(self):
        properties = to_strict_json_schema(OutputFormat)["properties"]
        self.assertIn("unit_request", properties)
        self.assertNotIn("include_unit", properties)
        contract = dict(output_format=dict(kind="integer"))
        self.assertEqual(planned_answer("1998", "In what year?", contract), "1998")
