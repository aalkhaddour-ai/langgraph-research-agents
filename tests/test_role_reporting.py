"""Exercise display labels and historical IDs using only synthetic requests."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import httpx
from openai import OpenAI

from gaia_agent.benchmark import notebook
from gaia_agent.benchmark.course import Task
from gaia_agent.tracing.roles import model_role_counts, retry_roles
from scripts.langfuse_trials import spans
from scripts.workflow_comparison import role_report
from tests.test_director_workflows import action, plan


class RoleReportingTests(unittest.TestCase):
    def test_budget_aliases_combine_without_changing_the_ledger(self):
        raw = dict(assistant=1, director=2, compiler=2, evaluator=1, investigator=1,
                   final_decision=2, researcher=1, custom_reader=3)
        self.assertEqual(model_role_counts(raw), dict(
            director=3, code_writer=2, answer_evaluator=1, delegated_researcher=1,
            final_decision=2, researcher=1, custom_reader=3))
        self.assertEqual(raw["assistant"], 1)
        self.assertEqual(raw["director"], 2)
        self.assertEqual(retry_roles(["assistant", "compiler", "assistant"], raw),
                         ["director", "code_writer", "final_decision"])

    def test_comparison_preserves_raw_roles_and_does_not_infer_old_final_calls(self):
        old = [dict(role="assistant"), dict(role="assistant")]
        self.assertEqual(role_report(old), dict(roles={"assistant": 2}))
        rows = [dict(role="assistant", model_role=role) for role in ("director", "final_decision")]
        self.assertEqual(role_report([rows[0], old[1]]), dict(roles={"assistant": 2}))
        self.assertEqual(role_report(rows), dict(roles={"assistant": 2},
                                                 calls_by_model_role={"director": 1, "final_decision": 1}))

    def test_notebook_and_runtime_distinguish_retries_of_a_final_selection(self):
        for agent, role in (("llm", "director"), ("code", "researcher")):
            replies = [plan(), None, action("evaluate", text="indigo"), None, dict(answer="indigo")]

            def respond(request):
                reply = replies.pop(0)
                if reply is None:
                    return httpx.Response(503, headers={"Retry-After": "1"}, json={"error": {"message": "busy"}})
                message = dict(type="message", role="assistant", content=[
                    dict(type="output_text", text=json.dumps(reply))])
                return httpx.Response(200, json=dict(status="completed", output=[message]))

            with (
                self.subTest(agent=agent),
                patch.dict(os.environ, SPACE_ID="", PYTHON_DOTENV_DISABLED="1", OPENAI_MODEL="test-model"),
                OpenAI(api_key="fixture", base_url="https://mock.invalid/v1",
                       http_client=httpx.Client(transport=httpx.MockTransport(respond))) as client,
                patch.object(notebook.config, "load_config", return_value=None),
                patch.object(notebook.config, "create_client", return_value=client),
                patch.object(notebook.course, "get_questions", return_value=[Task("synthetic", "Name a color.")]),
                patch.object(notebook.course, "get_reference_answer", return_value=None),
                patch("gaia_agent.agents.code.controller.PythonWorkspace"),
                patch("gaia_agent.models.sleep"),
                redirect_stdout(io.StringIO()) as output,
            ):
                _, _, log = notebook.run_question(0, agent=agent, search_provider="public")
                self.assertFalse(replies)
                self.assertEqual(log.investigation["retries"], [role, "final_decision"])
                self.assertEqual(log.investigation["calls_by_role"], {"planner": 1, role: 2, "final_decision": 2})
                self.assertEqual(log.investigation["calls_by_model_role"],
                                 {"planner": 1, role: 2, "final_decision": 2})
                self.assertIn(f"Model retries → {role}, final_decision", output.getvalue())
                self.assertIn(f"Retry → {role} · HTTP 503", output.getvalue())
                self.assertIn("Retry → final_decision · HTTP 503", output.getvalue())
                self.assertIn(f"planner 1 · {role} 2 · final_decision 2", output.getvalue())

    def test_langfuse_summary_uses_display_counts_but_keeps_historical_rows_intact(self):
        row = dict(model="mock", agent="llm", mode="on", error="", calls_by_role={"compiler": 1})
        event = dict(kind="llm", name="code_writer", started_at="2026-01-02T03:04:05Z",
                     duration_ms=10, status=200, input={}, output={})
        for current in (False, True):
            if current:
                row["calls_by_model_role"] = {"code_writer": 1}
            root, _ = spans(dict(name="fixture", commit="sample"), "demo/llm/00",
                            {"question": "Name a color."}, row, [event])
            report = next(attr["value"]["stringValue"] for attr in root["attributes"]
                          if attr["key"] == "langfuse.observation.output")
            self.assertEqual(json.loads(report)["calls_by_role"], {"code_writer" if current else "compiler": 1})
            self.assertEqual(row["calls_by_role"], {"compiler": 1})
