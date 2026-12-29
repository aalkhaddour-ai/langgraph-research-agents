"""Regression cases for workflow decisions without network, Docker or model credentials."""

import os
import unittest
from unittest.mock import Mock, patch

import httpx
from openai.lib._pydantic import to_strict_json_schema

from gaia_agent.agents.code.preflight import contract_issue
from gaia_agent.agents.code.execution import parse_output
from gaia_agent.agents.formatting import planned_answer
from gaia_agent.agents.planning import planner_schema
from gaia_agent.agents.review import assess, complete_selection
from gaia_agent.agents.answer_selection import decide, Selection
from gaia_agent.models import Models
from gaia_agent.tools.contracts import LOOKUP_ARGS, VisualClasses
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.frame_identity import identify_frames


class WorkflowTests(unittest.TestCase):
    def test_planner_contract_is_capability_independent(self):
        schema = to_strict_json_schema(planner_schema())
        self.assertNotIn("SolverStep", schema["$defs"])
        self.assertEqual(list(schema["properties"]), ["outcome"])
        self.assertEqual(set(schema["$defs"]["Plan"]["properties"]),
                         {"understanding", "output_contract", "subgoals"})

    def test_strict_lookup_arguments(self):
        from gaia_agent.agents.llm.state import Action
        from gaia_agent.tools.capabilities import CapabilityRegistry

        schema = CapabilityRegistry(Mock(allow_code=True, disabled_features=())).schema(Action)
        for name, args in LOOKUP_ARGS.items():
            fields = set(schema.variants[name].model_fields) - {"action", "assignment", "measurement"}
            self.assertEqual(fields, set(args))
        self.assertEqual(LOOKUP_ARGS["analyze_spreadsheet"], ["source"])

    def test_no_unexplained_replacement_at_budget_limit(self):
        model = Mock()
        model.structured.return_value = Selection(answer="another")
        context = dict(question="Which?", attempts=[dict(candidate="first", assessment=None)])
        self.assertEqual(decide(model, context), "first")

    def test_classification_preserves_duplicates_and_exclusions(self):
        row = dict(item="a", included=True, basis="selected")
        excluded = dict(item="b", included=False, basis="out of scope")
        items = ["a", "a", "b"]
        self.assertTrue(complete_selection(items, [row, row, excluded]))
        self.assertFalse(complete_selection(items, [row, excluded, excluded]))
        self.assertFalse(complete_selection(items, [row, row, dict(excluded, basis=" ")]))

    def test_missing_and_raw_returns(self):
        for body in ["answer(1)", "return 'a'", "return {'code': 1}", "def inner(): return answer(1)"]:
            self.assertTrue(contract_issue("def solve(inputs):\n    " + body))
        self.assertFalse(contract_issue("def solve(inputs):\n    return answer(len(inputs))"))

    def test_reserved_helpers_checked_only_in_the_solve_scope(self):
        for name in ("answer", "need", "revise"):
            for keyword in ("def", "async def"):
                with self.subTest(name=name, keyword=keyword):
                    issue = contract_issue(f"""def solve(inputs):
    if inputs:
        {keyword} {name}(data): return data
    return answer(len(inputs))""")
                    self.assertIn(f"Line 3 redefines the supplied {name}", issue)
        self.assertFalse(contract_issue('''def solve(inputs):
    """def answer(text) in this docstring is harmless."""
    class Record:
        def answer(self): return 42
    def inner():
        def need(): return len(inputs)
        return need()
    return answer(Record().answer() + inner())'''))

    def test_join_detection_is_scoped_to_the_outer_return(self):
        for value in ["', '.join(inputs)", "b''.join(inputs)", "answer(1) if inputs else ''.join(inputs)"]:
            self.assertIn("Wrap", contract_issue("def solve(inputs): return " + value))
        for value in ["answer(', '.join(inputs))", "inputs['adapter'].join(inputs)"]:
            self.assertFalse(contract_issue("def solve(inputs): return " + value))

    def test_runtime_diagnostics_name_fields_without_echoing_data(self):
        for field in ("evidence", "facts", "answer"):
            with self.assertRaises(ToolFailure) as error:
                parse_output('{"' + field + '": [123, {"private": true}]}')
            self.assertIn(field, str(error.exception))
            self.assertNotIn("private", str(error.exception))

    def test_format_only_explicitly_separated_explanation(self):
        plan = {"output_format": {"kind": "integer"}}
        self.assertEqual(planned_answer("12.0\nBasis: measured", "Value?", plan), "12")
        self.assertEqual(planned_answer("12 or 13", "Value?", plan), "12 or 13")

    def test_recovery_requires_visible_local_features(self):
        model = Mock()
        model.identify_frames.return_value = VisualClasses(groups=[
            dict(label="blue", status="uncertain", refs=[1], basis="dark")])
        observed = [dict(seconds=1, labels=["dark"], uncertain=[]), dict(seconds=2, labels=[], uncertain=[])]
        rows, proof = identify_frames(model, dict(unit="color", grouping="hue"), observed,
                                      guide=[{"label": "blue"}])
        self.assertEqual([row["labels"] for row in rows], [[], []])
        self.assertEqual([row["uncertain"] for row in rows], [["blue"], []])

    def test_citation_repair_is_local_and_bounded(self):
        model = Mock()
        snapshot = dict(question="Read the label", candidate="lime", evidence=[
            dict(id="e1", provenance=dict(scope="content"))])
        def respond(role, prompt, context, schema):
            self.assertEqual(role, "answer_evaluator")
            self.assertIs(context, snapshot)
            basis = "given" if model.structured.call_count == 1 else "evidence"
            return schema(sufficient=True, supporting_evidence=["e1"], support="label", concerns=[],
                          confidence="high", gaps="", contradictions="", derived_answer="lime",
                          fact_checks=[dict(fact="label", basis=basis, references=["e1"])])
        model.structured.side_effect = respond
        self.assertTrue(assess(model, "", snapshot, None, {}).sufficient)
        self.assertEqual(model.structured.call_count, 2)

    def test_no_partial_classification_credit(self):
        model = Mock()
        def respond(role, prompt, context, schema):
            return schema(sufficient=True, supporting_evidence=[], support="label", concerns=[],
                          confidence="high", gaps="", contradictions="", classifications=[
                              dict(item="a", included=True, basis="selected")])
        model.structured.side_effect = respond
        snapshot = dict(question="Pick from a and b", candidate="a", evidence=[])
        review = assess(model, "", snapshot, None, dict(selection_inputs=["a", "b"]))
        self.assertFalse(review.sufficient)
        self.assertEqual(model.structured.call_count, 2)


class TavilyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"GAIA_SEARCH_PROVIDER": "tavily",
            "TAVILY_SEARCH_API_KEY": "synthetic-token", "PYTHON_DOTENV_DISABLED": "1"}, clear=True))
        self.stream = self.enterContext(patch("gaia_agent.tools.search_providers.httpx.stream"))
        self.receipts = self.enterContext(patch("gaia_agent.tools.search_providers.expenses.append"))
        self.enterContext(patch("gaia_agent.tools.search_providers.rate_limits.wait", return_value=5))
        self.enterContext(patch("gaia_agent.tools.search_providers.rate_limits.note", return_value=0))
        self.models = Models(None, "local-test", {}, False, max_calls=5, timeout=30)

    def test_tavily_screened_and_isolated(self):
        url = "https://example.org/guide"
        self.stream.return_value.__enter__.return_value = httpx.Response(200, json=dict(results=[
            dict(title="Guide", url=url, content="First"), dict(title="Bad", url=url+"2", content="answer keys")]))
        self.assertEqual(self.models.search("museum")[1], [url])
        self.assertEqual(self.models.search_batch(["museum"])[0][0].provider, "tavily")
        self.assertEqual(self.stream.call_args.args, ("POST", "https://api.tavily.com/search"))
        options = self.stream.call_args.kwargs
        self.assertFalse(options["follow_redirects"] or options["trust_env"])
        self.assertEqual(options["headers"]["Authorization"], "Bearer synthetic-token")
        self.assertNotIn("synthetic-token", str((options["json"], self.models.search_events, self.receipts.call_args)))
        self.assertEqual(self.models.calls, 0)

    def test_rejected_key_stops_further_calls(self):
        self.stream.return_value.__enter__.return_value = httpx.Response(401)
        for _ in range(2):
            with self.assertRaises(ToolFailure):
                self.models.search("museum")
        self.stream.assert_called_once()
