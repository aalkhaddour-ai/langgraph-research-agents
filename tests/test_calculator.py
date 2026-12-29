"""Use the real calculator, memory and graphs without a network or Python workspace."""

import json
import os
import unittest
from unittest.mock import Mock, patch

from gaia_agent import CodeAgent, LLMAgent
from gaia_agent.agents.contracts import Assessment
from gaia_agent.agents.planning import Method, Plan
from tests.planning_fixture import configured_recording
from gaia_agent.agents.review import assess, research_candidate, review_candidate
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import EvidenceStore
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.calculator import calculate, same_amounts, sum_terms
from tests.test_output_paths import plan


class CalculatorTests(unittest.TestCase):
    def test_exact_or_explicitly_rounded(self):
        for expression, result in (
            ("(47 − 13) × 2", "68"), ("-1.6 / 4", "-0.4"), ("0.10 + 0.20", "0.3"),
            ("1/3", "1/3"), ("round(2 / 3, 3)", "0.667"), ("round(2.5, 0)", "3"),
            ("round(12345 / 7, -2)", "1800"),
        ):
            with self.subTest(expression=expression):
                self.assertEqual(calculate(expression), result)

    def test_exact_ties_round_outward_at_any_place(self):
        for value, places, expected in (
            ("2.345", 2, "2.35"), ("16500", -3, "17000"), ("5/2", 0, "3"),
            ("1/8", 2, "0.13"), ("2.499999999999999999999999999999", 0, "2"),
            ("2.500000000000000000000000000001", 0, "3"),
        ):
            for sign in ("", "-"):
                with self.subTest(value=value, places=places, sign=sign):
                    self.assertEqual(calculate(f"round({sign}{value}, {places})"), sign + expected)
        self.assertEqual(calculate("round_even(2.345, 2)"), "2.34")
        self.assertEqual(calculate("round_even(-250, -2)"), "-200")

    def test_grouped_answer_unit_and_rounding_increment_are_distinct(self):
        # Use the actual expression and presentation pipeline, including
        # quantities supplied at the output scale and left unchanged.
        for question, unit, expression, expected in (
            ("How many dozen, rounded to a whole dozen?", "dozen", "round(78/12, 0)", "7"),
            ("Express the total in millions.", "million", "round(4500000/1000000, 0)", "5"),
            ("Add the amounts already in millions.", "million", "2 + 3", "5"),
            ("Round the total to the nearest million.", "units", "round(4500000, -6)", "5000000"),
        ):
            with self.subTest(question=question):
                memory = WorkingMemory()
                state = dict(question=question, memory=memory, plan=dict(
                    calculator=True, output_format=dict(kind="integer", unit=unit)))
                row = memory.add("calculate", calculate(expression),
                                 provenance=dict(scope="calculation", expression=expression))
                self.assertEqual(research_candidate(state, row), expected)

    def test_no_programs_or_unbounded_operations(self):
        for expression in ("15", "2**100000", "3 / 0", "1 + True", "5.__class__", "round(1, 200)", "round(1,-31)",
                           "__import__('os')", "3e999999999 + 1", "3+2;pass", "4+" * 270 + "4"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                calculate(expression)

    def test_expression_budget_counts_work_and_stays_bounded(self):
        # A binary sum has n numbers and n-1 operations.
        self.assertEqual(calculate("+".join(["0.5"] * 64)), "32")
        with self.assertRaises(ValueError):
            calculate("+".join(["1"] * 65))
        for expression in ("15-3", "7+3*2", "round(15+7, 0)", "7+(15/3)"):
            self.assertEqual(sum_terms(expression), ())
        signed = sum_terms("3+(-5+.50)")
        self.assertTrue(same_amounts(signed, ["0.50", "3.0", "-5"]))
        for bad in (["0.5", "3", "5"], ["1/2", "3", "-5"], ["3", "-5", "1e999999999"]):
            self.assertFalse(same_amounts(signed, bad))

    def test_a_sum_needs_the_same_source_amounts_even_if_the_total_matches(self):
        source = dict(id="e1", tool="read_file", text="Lengths: 4, 0, 4, 6", provenance={})
        plan = dict(calculator=True, evidence_need="content")
        for expression, expected in (("4+0+4+6", True), ("6+4+(4+0)", True),
                                     ("6+4+4", False), ("4+4+0", False), ("5+0+3+6", False)):
            total = calculate(expression)
            row = dict(id="e2", tool="calculate", text=total, provenance=dict(scope="calculation", expression=expression))
            snapshot = dict(question="Sum the measured lengths.", candidate=total, evidence=[source, row])
            models = Mock()

            def reviewer(role, instructions, payload, schema):
                self.assertNotIn("expression", payload["evidence"][1]["provenance"])
                return schema(source_terms=["4", "0", "4", "6"], sufficient=True, confidence="high",
                              supporting_evidence=["e1", "e2"], support="Added lengths", derived_answer=total,
                              concerns=[], gaps="", contradictions="")

            models.structured.side_effect = reviewer
            checked = assess(models, "", snapshot, None, plan)
            self.assertEqual(checked.sufficient, expected, expression)
            self.assertEqual(row["provenance"]["expression"], expression)
            models.structured.assert_called_once()
            if not expected:
                self.assertEqual(checked.objection, "coverage")

    def test_inventory_is_specific_to_direct_sums_over_observations(self):
        source = dict(id="e1", tool="read_file", text="Lengths: 8, 3", provenance={})
        for expression, sources in (("8-3", [source]), ("(8+3)/2", [source]), ("8+3", [])):
            result = calculate(expression)
            row = dict(id="e2", tool="calculate", text=result,
                       provenance=dict(scope="calculation", expression=expression))
            models = Mock()
            models.structured.return_value = Assessment(
                sufficient=True, confidence="high", supporting_evidence=["e2"], support="Computed",
                derived_answer=result, concerns=[], gaps="", contradictions="")
            assess(models, "", dict(question="Use 8 and 3", candidate=result, evidence=[*sources, row]),
                   None, dict(calculator=True))
            _, _, payload, schema = models.structured.call_args.args
            self.assertNotIn("source_terms", schema.model_fields)
            self.assertEqual(payload["evidence"][-1]["provenance"]["expression"], expression)

    @patch.dict(os.environ, SPACE_ID="", PYTHON_DOTENV_DISABLED="1")
    @patch("gaia_agent.models.Models._parse")
    def test_both_agents_use_calculator_after_givens_or_a_read(self, parse):
        for agent_class in (LLMAgent, CodeAgent):
            for path in ("givens", "read", "corrected", "early"):
                with self.subTest(agent=agent_class.__name__, path=path):
                    roles = []
                    store = EvidenceStore()
                    file = store.put("timer.txt", b"Elapsed 78 seconds. Paused 20 seconds.")
                    task = Task("timer", "Find active seconds. " + (
                        "Elapsed 78 seconds including 20 paused." if path == "givens" else "Use the timer log."))

                    def reply(role, instructions, payload, schema, **options):
                        roles.append(role)
                        snapshot = json.loads(payload)
                        if role == "planner":
                            action = (dict(action="calculate", text="78-20") if path in ("givens", "early") else
                                      dict(action="read_file", source=file.id, offset=0))
                            return schema(understanding=dict(domains=["time"], goal=task.question, terms=[],
                                          constraints=[], missing=[]), approach="compute", difficulty="simple",
                                          actions=3, objective="Find elapsed time less pauses", first_lookup=action,
                                          derivation="formal_solver" if path == "corrected" else "arithmetic",
                                          evidence_need="givens" if path == "givens" else "content")
                        if role == "capability_planner":
                            self.assertEqual(path, "corrected")
                            return schema(inputs="Two durations", algorithm="Subtract paused duration",
                                          validation="Check units", arithmetic_only=True, requires_solver=False,
                                          capabilities=[])
                        if role in ("director", "researcher"):
                            choices = schema.variants
                            self.assertNotIn("compute", choices)
                            if snapshot.get("last_operation", {}).get("tool") == "calculate":
                                self.assertEqual(snapshot["last_operation"]["result"], "58")
                                self.assertIn("evaluate", choices)
                                return schema(action="evaluate", text="58", source="", offset=0, video=None)
                            self.assertNotIn("evaluate", choices)
                            if path == "early" and "calculate" not in choices:
                                return schema(action="read_file", source=file.id, offset=0, text="", video=None)
                            self.assertIn("calculate", choices)
                            self.assertNotIn("derivation", snapshot["plan"])
                            self.assertIn("Paused 20", snapshot["evidence"][0]["text"])
                            return schema(action="calculate", text="78-20", source="", offset=0, video=None)
                        self.assertEqual(role, "answer_evaluator")
                        rows = snapshot["evidence"]
                        self.assertEqual(rows[-1]["provenance"]["expression"], "78-20")
                        self.assertEqual(snapshot["candidate"], "58")
                        return schema(sufficient=True, supporting_evidence=[r["id"] for r in rows],
                                      fact_checks=[dict(fact="Active duration is 58.", basis="evidence",
                                                        references=[rows[-1]["id"]])],
                                      confidence="high", derived_answer="58", support="78-20=58",
                                      concerns=[], gaps="", contradictions="")

                    parse.side_effect = reply
                    result = agent_class(client=object(), answer_mode="review")(task, store=store, file_id=file.id)
                    self.assertTrue(result.metadata["verified"])
                    self.assertEqual(result.answer, "58")
                    self.assertEqual(len(roles), {"givens": 3, "read": 4, "corrected": 5, "early": 5}[path])

    def test_calculation_cannot_substitute_for_source_or_approve_another_answer(self):
        row = dict(id="e1", tool="calculate", text="9", provenance=dict(scope="calculation", expression="3*3"))
        for need, answer in (("content", "9"), ("givens", "8")):
            snapshot = dict(question="Find the product.", candidate=answer, evidence=[row])
            review = Assessment(sufficient=True, supporting_evidence=["e1"], support="OK", confidence="high",
                                concerns=[], gaps="", contradictions="")
            checked = review_candidate(review, snapshot, None, dict(evidence_need=need, calculator=True))
            self.assertFalse(checked.sufficient)

    def test_replay_the_expression_before_crediting_its_result(self):
        source = dict(id="e1", tool="read_file", text="Time: 50, break: 15", provenance={})
        valid = dict(id="e2", tool="calculate", text="35", provenance=dict(scope="calculation", expression="50-15"))
        for change in ({}, dict(partial=True), dict(failed=True),
                       dict(provenance=dict(scope="calculation", expression="50-16")),
                       dict(provenance=dict(scope="calculation", expression="50/0")),
                       dict(provenance=dict(scope="calculation", expression="50-15", provisional=True))):
            with self.subTest(change=change):
                snapshot = dict(question="Find active time.", candidate="35", evidence=[source, valid | change])
                verdict = Assessment(sufficient=True, supporting_evidence=["e1", "e2"], support="OK",
                                     derived_answer="35", confidence="high", concerns=[], gaps="", contradictions="",
                                     fact_checks=[dict(fact="Times from log", basis="evidence", references=["e1"]),
                                                  dict(fact="Difference", basis="evidence", references=["e2"])])
                checked = review_candidate(verdict, snapshot, None, dict(evidence_need="content", calculator=True))
                self.assertEqual(checked.sufficient, not change)

    def test_one_calculation_cannot_supply_a_collection_or_word(self):
        for kind in ("list", "word"):
            for path in ("arithmetic", "general_reasoning"):
                with self.subTest(path=path, kind=kind):
                    state = dict(question="Calculate the requested results.", memory=WorkingMemory(),
                                 attempts=[], steps=0, attachment=dict(id="file", name="sheet.csv"))
                    tools = Mock(allow_code=True, disabled_features=())
                    tools.models.structured.return_value = Method(
                        inputs="values", algorithm="Sum each column", validation="Check totals",
                        arithmetic_only=True, requires_solver=False, capabilities=[])
                    request = Plan(**plan(dict(kind=kind), derivation=path, evidence_need="content"))
                    result = configured_recording(request, state, tools)
                    self.assertFalse(result.get("calculator"))
                    self.assertNotEqual(result.get("derivation"), "arithmetic")

    def test_external_source_is_required_even_after_a_web_proposal(self):
        memory = WorkingMemory()
        plan = dict(calculator=True, derivation="direct", evidence_need="content")
        state = dict(question="What was the price change? Show the currency symbol.", plan=plan, memory=memory)
        proposal = memory.add("web_search", "Lead", guidance=True, provenance={"proposal": "22"})
        self.assertFalse(research_candidate(state, proposal))
        value = memory.add("calculate", calculate("50-18"), provenance={"scope": "calculation"})
        self.assertFalse(research_candidate(state, value))
        memory.add("read_file", "Price changed from 18 to 50 GBP.")
        plan["output_format"] = dict(kind="decimal", unit_symbol="£", decimal_places=2,
                                     unit_request="Show the currency symbol", include_unit=True)
        self.assertEqual(research_candidate(state, value), "£32.00")

    def test_intermediate_fraction_does_not_trigger_integer_review(self):
        memory = WorkingMemory()
        state = dict(question="Round to the nearest ten.", memory=memory,
                     plan=dict(calculator=True, output_format=dict(kind="integer")))
        for expression, expected in (("109/3", ""), ("round(109/3,-1)", "40")):
            row = memory.add("calculate", calculate(expression),
                             provenance=dict(scope="calculation", expression=expression))
            self.assertEqual(research_candidate(state, row), expected)
