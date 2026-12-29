"""Use synthetic claims to test the shared answer checks and final selection."""

import unittest
from unittest.mock import Mock

from gaia_agent.agents.contracts import Assessment
from gaia_agent.agents.answer_selection import Selection, decide
from gaia_agent.agents.formatting import (
    OutputFormat, format_candidate, formatter, is_non_answer, output_issue, planned_answer,
)
from gaia_agent.agents.review import checked_review
from gaia_agent.tools.contracts import PageEvidence
from gaia_agent.models import BudgetExhausted


class AnswerFormatTests(unittest.TestCase):
    """Keep local corrections narrow and independent of the model's confidence."""

    def test_numeric_contracts_are_exact_and_idempotent(self):
        for raw, expected, spec in [
            ("-00014.00", "-14", dict(kind="integer")),
            ("£9,876.1", "9876.10", dict(kind="decimal", decimal_places=2, unit="£")),
            ("+.50", "0.50", dict(kind="decimal")),
            ("9007199254740993.100", "9007199254740993.10", dict(kind="decimal", decimal_places=2)),
            ("18.00 km", "18 km", dict(kind="integer", unit="km", unit_request="Print the unit")),
        ]:
            plan = dict(output_format=spec)
            with self.subTest(raw=raw):
                question = "Value? Print the unit." if spec.get("unit_request") else "Value?"
                self.assertEqual(planned_answer(raw, question, plan), expected)
                self.assertEqual(output_issue(expected, question, plan), "")

    def test_uncertain_values_or_unsafe_units_cannot_pass_as_numbers(self):
        for raw, unit in [("0.001", ""), ("about 2", ""), ("12,34", ""), ("1 or 2", ""),
                          ("-7", "-"), ("12", "1"), ("€12", "£"), ("100%", None)]:
            plan = dict(output_format=dict(kind="decimal", decimal_places=2, unit=unit))
            result = formatter(dict(question="Value?", plan=plan, answer=raw, verified=True))
            self.assertEqual(result["answer"], raw)
            self.assertFalse(result["verified"])
            self.assertFalse(result["output_validation"]["valid"])

    def test_equivalent_label_and_symbol_are_plan_scoped(self):
        spec = dict(kind="decimal", unit="GBP", unit_symbol="£", decimal_places=2)
        plan = dict(output_format=spec)
        for raw in ("£1,271.5", "1271.50 GBP", "1271.5"):
            self.assertEqual(planned_answer(raw, "Value?", plan), "1271.50")
        for raw in ("€1271.50", "1271.50 kg", "GBP 12.30 GBP"):
            self.assertTrue(output_issue(raw, "Value?", plan))
        spec["unit_symbol"] = "-"
        self.assertTrue(output_issue("-2.00", "Value?", plan))

    def test_single_plain_word_in_free_text_preserves_identifiers_and_names(self):
        plan = dict(output_format=dict(kind="text"))
        for raw, expected in [("Done.", "Done"), ("“Prêt.”", "Prêt"), ("A.", "A."),
                              ("East Ridge", "East Ridge"), ("C.O.", "C.O."), ("T2.", "T2.")]:
            self.assertEqual(planned_answer(raw, "Answer?", plan), expected)
        literal = dict(output_format=dict(kind="literal"))
        self.assertEqual(planned_answer("Done.", "Transcribe.", literal), "Done.")

    def test_lists_preserve_sequence_unless_a_sort_is_requested(self):
        spec = dict(kind="list", item_count=3, separator="; ")
        plan = dict(output_format=spec)
        self.assertEqual(planned_answer("10;02;2", "Which?", plan), "10; 02; 2")
        plan["sort_order"] = "numeric"
        self.assertEqual(planned_answer("10;02;2", "Which?", plan), "02; 2; 10")
        for text in ("10;;2", "10; 2", "2, 4, 6", "2; 4; 5; 6"):
            self.assertTrue(output_issue(text, "Which?", plan))

    def test_strict_schema_uses_printable_separator_names(self):
        options = OutputFormat.model_json_schema()["properties"]["separator"]["anyOf"][0]["enum"]
        self.assertTrue(all(option.isprintable() for option in options))
        for separator, raw, expected in [("newline", "Z\nA", "A\nZ"), (" | ", "Z|A", "A | Z")]:
            spec = OutputFormat(kind="list", separator=separator)
            plan = dict(output_format=spec.model_dump(), sort_order="alphabetical")
            self.assertEqual(planned_answer(raw, "Which?", plan), expected)

    def test_one_word_and_verbatim_outputs_have_distinct_rules(self):
        word = dict(output_format=dict(kind="word"))
        exact = dict(output_format=dict(kind="literal"))
        self.assertEqual(planned_answer('“Voilà.”', "What word?", word), "Voilà")
        for text in ("A.B.", "Why?", "008", "C++", "Final answer: verbatim"):
            self.assertEqual(planned_answer(text, "Copy it", exact), text)
        for text in ("two words", "a,b", "The word was green.", '"unpaired'):
            self.assertTrue(output_issue(text, "What word?", word))

    def test_formatting_does_not_infer_facts_or_expand_names(self):
        for question, answer in [
            ("Give the full name of the city.", "St. Paul"),
            ("Give the full name of the agency.", "WTO"),
            ("Just the city name.", "University of York, York"),
            ("Give the first name.", "Ana May"),
        ]:
            self.assertEqual(format_candidate(answer, question), answer)

    def test_only_planned_counts_lose_decimal_zeros(self):
        question = "What is the number of parcels?"
        for text, expected in (("0.00", "0"), ("07.0", "7"), ("11.00 parcels", "11"),
                               ("The number of parcels is 5.0.", "5"), ("9007199254740993.0", "9007199254740993")):
            self.assertEqual(format_candidate(text, question, "parcels", answer_type="count"), expected)
        for text in ("007", "20.00", "V1.0", "10.0, 9.0"):
            self.assertEqual(format_candidate(text, question, answer_type="as_requested"), text)

    def test_counts_are_never_rounded_or_extracted_from_estimates(self):
        question = "How many parcels?"
        for text in ("7.00000000000000001", "-1", "at least 8", "5 or 6", "5.5 parcels"):
            self.assertEqual(format_candidate(text, question, "parcels", answer_type="count"), text)
            review = checked_review(self.approval(), {}, None, question, text, answer_type="count")
            self.assertFalse(review.sufficient)
            self.assertIn("integer", review.gaps)

    def test_status_is_distinct_from_a_requested_label(self):
        for text in ("Insufficient evidence.", "Cannot be verified from the given evidence.",
                     "I am unable to determine the answer.", "The provided data are insufficient.",
                     "NOT_FOUND", "Unknown", "Not enough information", "N/A"):
            self.assertTrue(is_non_answer("Who won?", text), text)
        for text in ("None", "0", "No", "Unknown Soldier", "No solution"):
            self.assertFalse(is_non_answer("What is it?", text), text)
        for question in ('If unsure return "insufficient evidence".', "Is there enough data?",
                         "Can this be determined from the provided information?"):
            self.assertFalse(is_non_answer(question, "Insufficient evidence"))
        self.assertTrue(is_non_answer("Make a guess even with insufficient evidence.",
                                      "Insufficient evidence"))
        self.assertTrue(is_non_answer('Never answer "unknown".', "Unknown"))

    @staticmethod
    def approval(*ids):
        return Assessment(supporting_evidence=list(ids), sufficient=True, confidence="high",
                          support="Claimed approval", concerns=[], gaps="", contradictions="")

    def test_evaluator_cannot_certify_a_refusal(self):
        result = checked_review(self.approval(), {}, None, "Which city?", "Insufficient evidence")
        self.assertFalse(result.sufficient)
        self.assertTrue(result.gaps)

    def test_only_cited_observations_can_satisfy_an_explicit_source(self):
        url = "https://example.org/manual"
        page = PageEvidence(required=True, source_phrase=url, url=url, as_of=None)
        snapshot = dict(evidence=[
            dict(id="e1", provenance={"requested_page": True}),
            dict(id="e2", provenance={"requested_page": False}),
        ])
        for citation in ("e1", "e2", "unknown"):
            result = checked_review(self.approval(citation), snapshot, page, "Use " + url, "A")
            self.assertEqual(result.sufficient, citation == "e1")
        page.required = False
        self.assertTrue(checked_review(self.approval("e2"), snapshot, page, "See " + url, "A").sufficient)


class DecisionTests(unittest.TestCase):
    """The reserved final call may provide an answer or rely on earlier work."""

    def setUp(self):
        self.models = Mock()
        self.context = dict(question="Which city? Give the full name.", attempts=[])

    def test_same_call_supplies_a_guess_without_any_prior_candidates(self):
        self.models.structured.return_value = Selection(answer="Insufficient evidence", best_guess="Lisbon")
        self.assertEqual(decide(self.models, self.context), "Lisbon")
        self.models.structured.assert_called_once()
        self.assertEqual(self.models.structured.call_args.kwargs, {"final": True})

    def test_count_decision_keeps_the_original_contract_after_replanning(self):
        context = dict(question="How many parcels?", plans=[dict(answer_type="count"), {}],
                       attempts=[dict(candidate="9.00", assessment=None)])
        self.models.structured.return_value = Selection(answer="7.5")
        self.assertEqual(decide(self.models, context), "9")
        self.models.structured.return_value = Selection(answer="8.0", basis="One parcel was counted twice.")
        self.assertEqual(decide(self.models, context), "8")

    def test_latest_validated_revision_supersedes_the_initial_form(self):
        context = dict(self.context, plans=[dict(output_contract=dict(kind="count")),
                                           dict(output_contract=dict(kind="decimal", decimal_places=2))])
        self.models.structured.return_value = Selection(answer="7.5")
        self.assertEqual(decide(self.models, context), "7.50")

    def test_correction_is_bound_to_a_visible_current_observation(self):
        for quote, overrides, expected in (
                ("Balance 2.", {}, "2"), ("Balance 20.", {}, "5"),
                ("Balance 2.75.", {}, "5"), ("Balance -2.", {}, "5"),
                ("Balance 2.", {"kind": "hypothesis"}, "5"),
                ("Balance 2.", {"inactive_reason": "Corrected"}, "5"),
                ("Balance 2.", {"provenance": {"scope": "receipt"}}, "5")):
            with self.subTest(quote=quote, overrides=overrides):
                context = dict(question="What is the balance?", proposal="5",
                               evidence=[dict(id="e1", text=quote, **overrides)])
                self.models.structured.return_value = Selection(
                    answer="2", reference="e1", quote=quote, basis="Use the reported balance.")
                self.assertEqual(decide(self.models, context), expected)
                self.assertEqual(context["correction"]["accepted"], expected == "2")
                self.assertEqual(context["correction"]["original"], "5")

    def test_prior_candidates_outrank_refusals_and_contradictions(self):
        self.context["attempts"] = [
            dict(candidate="Oslo", assessment=dict(confidence="medium", supporting_evidence=["e1"])),
            dict(candidate="Berlin", assessment=dict(confidence="high", contradictions="Wrong year")),
            dict(candidate="Unknown", assessment=dict(confidence="high", sufficient=True)),
        ]
        self.models.structured.return_value = Selection(answer="Insufficient evidence", best_guess="Bern")
        self.assertEqual(decide(self.models, self.context, "Unknown"), "Oslo")
        self.models.structured.side_effect = BudgetExhausted()
        self.assertEqual(decide(self.models, self.context), "")
        self.assertEqual(self.context["selection_failure"], "budget_exhausted")

    def test_extract_a_concrete_answer_without_reporting_confidence(self):
        self.models.structured.return_value = Selection(answer="Best guess: Lisbon (low confidence)")
        self.assertEqual(decide(self.models, self.context), "Lisbon")

    def test_metadata_cannot_override_the_final_choice(self):
        self.context.update(attempts=[dict(candidate="A")], evidence=[
            dict(text="A or B", provenance={"ranking": {"answer": "A"}}),
        ])
        self.models.structured.return_value = Selection(answer="B", basis="The second record matches the requested period.")
        self.assertEqual(decide(self.models, self.context), "B")

    def test_timeout_preserves_attempt_history_without_submitting_an_unassessed_value(self):
        spec = dict(kind="decimal", decimal_places=2)
        context = dict(question="Give the price.", plans=[dict(output_format=spec)],
                       attempts=[dict(candidate="12.345", assessment=None)])
        self.models.structured.side_effect = BudgetExhausted()
        self.assertEqual(decide(self.models, context), "")
        self.assertEqual(context["attempts"][0]["candidate"], "12.345")
        self.assertEqual(context["selection_decision"], "unresolved")
        self.models.structured.assert_called_once()

    def test_relaxed_presentation_still_rejects_nonanswers_and_partial_tags(self):
        self.context["plans"] = [dict(output_format=dict(kind="decimal"))]
        self.models.structured.return_value = Selection(answer="Unknown", best_guess="<answer>3")
        with self.assertRaisesRegex(ValueError, "No concrete answer"):
            decide(self.models, self.context)

    def test_no_invented_answer_when_every_option_is_missing(self):
        self.models.structured.return_value = Selection(answer="Unknown", best_guess="Cannot determine")
        with self.assertRaisesRegex(ValueError, "No concrete answer"):
            decide(self.models, self.context, fallback="Insufficient data")
        self.models.structured.assert_called_once()
