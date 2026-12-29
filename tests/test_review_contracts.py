"""Offline behavior checks with synthetic data, independent of benchmark answers."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from gaia_agent.agents.code.controller import CodeAgentController
from gaia_agent.agents.code.state import Output
from gaia_agent.agents.contracts import Assessment
from gaia_agent.agents.planning import planner_schema
from gaia_agent.agents.review import Recheck, assess, disputed_items, review_candidate
from gaia_agent.memory import EvidenceStore, LoadResult
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.models import _result
from gaia_agent.tools.contracts import ResearchStep
from gaia_agent.tools.documents import analyze_spreadsheet
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.toolbox import Toolbox
from scripts.run_trials import feature_settings
from tests.test_llm_agent import choose, review
from tests.test_model_recovery import reply


class ReviewContracts(unittest.TestCase):
    def test_one_format_for_both_sides(self):
        amount = dict(kind="decimal", unit="EUR", unit_symbol="€", decimal_places=2)
        for question, spec, answer, derived in [
            ("Price in EUR, two decimals?", amount, "12.50", "€12.5"),
            ("Include the symbol", dict(amount, unit_request="Include the symbol"), "€12.50", "€12.5"),
            ("In what year?", dict(kind="integer"), "1998", "1998"),
        ]:
            model = Mock()
            snapshot = dict(question=question, candidate=answer, evidence=[])
            model.structured.return_value = Assessment(**review(True), derived_answer=derived)
            self.assertTrue(assess(model, "", snapshot, None, dict(output_format=spec)).sufficient)
            self.assertEqual(model.structured.call_args.args[2]["presentation"]["output_format"], spec)
            model.structured.return_value = Assessment(**review(True), derived_answer="€13.50")
            self.assertFalse(assess(model, "", snapshot, None, dict(output_format=spec)).sufficient)

    def test_independent_recheck_only_disputed_items(self):
        for predicate, item in [("Mammals", "bat"), ("Vegetables as a cook sees them", "tomato")]:
            model = Mock()
            controller = CodeAgentController(model, Mock())
            controller.selection_proposal = item + ", x"
            model.structured.return_value = Recheck(classifications=[
                dict(item=item, included=True, basis="meets criterion")])
            memory = WorkingMemory()
            memory.add("execute_python", "unsubstantiated assertion")
            state = dict(plan=dict(selection_inputs=[item, "x"], selection_rule=predicate), memory=memory)
            rows = [dict(item=k, included=k == "x", basis="generated") for k in (item, "x")]
            result = controller._selection(state, Output(answer="x", facts={"classifications": rows}))
            self.assertTrue(result.problem)
            self.assertEqual(model.structured.call_args.args[2], dict(rule=predicate, items=[item], evidence=[]))
        self.assertEqual(disputed_items({}, "15", []), [])

    def test_changed_column_survives_extraction(self):
        for name in ("Soda", "Lemonade"):
            store = EvidenceStore()
            sheet = store.put("sales.csv", f"Town,{name},Soup\nA,7,3\nB,4,6")
            self.assertEqual(analyze_spreadsheet(store, sheet), f"Town | {name} | Soup\nA | 7 | 3\nB | 4 | 6")

    def test_comparison_strength(self):
        for score, other, accepted in [(3, 0.1, True), (0.4, 0.3, False), (2, 1.99, False)]:
            checks = dict(score_basis="normalized advantage", comparisons=[
                dict(budget=b, choice="move", score=score, runner_up=other) for b in (2, 4, 8)])
            snapshot = dict(candidate="move", question="Choose best move", code="solve()", evidence=[],
                            facts=dict(checks=checks))
            verdict = review_candidate(Assessment(**review(True), grade="strong"), snapshot, None,
                                       dict(method={"algorithm": "search", "ranked_search": True}))
            self.assertEqual(verdict.sufficient, accepted)
            self.assertTrue(verdict.concerns if accepted else verdict.next_check)
        snapshot = dict(question="Color of the picture?", candidate="red", evidence=[])
        self.assertTrue(review_candidate(Assessment(**review(True), grade="proven"), snapshot, None, {}).sufficient)

    def test_rewritten_code_does_not_reset_an_objection(self):
        model = Mock()
        controller = CodeAgentController(model, Mock(page=None))
        model.structured.side_effect = [
            Assessment(**review(False, gap), objection="coverage", next_check="Count inputs")
            for gap in ("Incomplete", "Not all rows", "Scope unknown")]
        state = dict(steps=1, question="How many rows?", attachment=None, attempts=[], memory=WorkingMemory(),
                     plan={}, output=Output(answer="8"), program=Mock(code="first"))
        controller.executions.append(dict(step=1))
        first = controller.answer_evaluator(state)
        state.update(attempts=first["attempts"], program=Mock(code="second"))
        repeated = controller.answer_evaluator(state)
        self.assertEqual(repeated["outcome"], "evaluated")
        self.assertEqual(repeated["stalled"], 1)
        state["memory"].add("read_file", "new record")
        with_evidence = controller.answer_evaluator(state)
        self.assertEqual(with_evidence["outcome"], "evaluated")
        self.assertEqual(with_evidence["stalled"], 0)

    def test_action_order(self):
        response = reply(json.dumps(choose("inspect_file", source="file_1")))
        response["output"].extend(reply(json.dumps(choose("done")))["output"])
        with self.assertRaises(ValueError):
            _result(response, ResearchStep)  # Two unphased decisions are ambiguous.
        response["output"][0]["phase"] = "commentary"
        self.assertEqual(_result(response, ResearchStep).action, "done")

    @patch("gaia_agent.tools.toolbox.execute_python")
    def test_script_timeout_and_provenance(self, run):
        store = EvidenceStore()
        script = store.put("total.py", "print(2+3)")
        web = store.acquire("https://example.org/other.py", lambda: LoadResult(data=b"print(3+2)"), name="other.py")
        tools = Toolbox(store, Mock(deadline=1e12, reserve_seconds=30), True)
        memory = WorkingMemory()
        def execute(file):
            return tools.run(ResearchStep(**choose("execute_python", source=file.id)), memory)
        self.assertTrue(execute(script).failed)  # No explicit output request.
        tools.script_id = web.id
        self.assertTrue(execute(web).failed)
        run.assert_not_called()
        tools = Toolbox(store, Mock(deadline=1e12, reserve_seconds=30), True)
        tools.script_id = script.id
        run.side_effect = ToolFailure("timeout", "Timed out")
        self.assertTrue(execute(script).failed)
        run.assert_called_once_with("print(2+3)", {}, timeout=90)
        self.assertEqual(memory.entries[-1].tool, "read_file")
        self.assertFalse(memory.view()[-1]["partial"])
        self.assertNotIn("ScriptOutput", planner_schema().model_json_schema()["$defs"])

    def test_list_audit_cannot_cite_its_own_table(self):
        model = Mock()
        model.available.return_value = False
        def respond(role, prompt, context, schema):
            self.assertNotIn("facts", context)
            self.assertNotIn("code", context)
            self.assertEqual(context["evidence"], [])
            return schema(**review(True), derived_answer="one",
                          fact_checks=[dict(fact="category", basis="evidence", references=["facts"])],
                          classifications=[dict(item="one", included=True, basis="claimed")])
        model.structured.side_effect = respond
        snapshot = dict(question="Select from one", candidate="one", code="table", facts={"one": True},
                        evidence=[dict(id="e1", tool="execute_python", provenance={"computation": {"code": "table"}})])
        result = assess(model, "", snapshot, None, dict(selection_inputs=["one"]))
        self.assertFalse(result.sufficient)
        self.assertTrue(result.next_check)

    def test_features_pinned(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            feature_settings(root, ["video"])
            self.assertEqual(feature_settings(root), ["video"])
            with self.assertRaises(ValueError):
                feature_settings(root, [])
