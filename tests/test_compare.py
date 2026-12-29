"""Simulate course questions and four independent agents without model or network calls."""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import requests
from openai import AuthenticationError
from pydantic import SecretStr

from gaia_agent import Prediction
from gaia_agent.benchmark import compare, course
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.failures import ToolUnavailable


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, OPENAI_API_KEY="synthetic-key", OPENAI_MODEL="fixture"))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = root / "comparison-v2.jsonl"
        self.enterContext(patch.object(compare.config, "RESULTS_DIR", root))
        self.load = self.enterContext(patch.object(compare.config, "load_config"))
        self.project_key = self.enterContext(patch.object(compare.config, "project_key", return_value=None))
        self.client = self.enterContext(patch.object(compare.config, "create_client"))
        self.questions = self.enterContext(patch.object(course, "get_questions", return_value=[
            course.Task("a", "One?"), course.Task("b", "Two?"),
        ]))
        self.reference = self.enterContext(patch.object(course, "get_reference_answer", return_value="Yes"))
        self.submit = self.enterContext(patch.object(course, "submit_answers"))
        self.out = self.enterContext(patch("sys.stdout", new_callable=io.StringIO))
        self.err = self.enterContext(patch("sys.stderr", new_callable=io.StringIO))
        self.factory = self.enterContext(patch.object(compare, "create_agent", side_effect=self.solver))
        self.answers = [Prediction(" YES "), Prediction("no"), Prediction("yes"), Prediction("yes")]

    def solver(self, name, client, **kwargs):
        """Add private diagnostic text to verify that the report stores counts only."""
        agent = MagicMock()
        memory = WorkingMemory()
        memory.add("read_file", "private observation", error={"code": "invalid_input"})
        agent.last_run = dict(memory=memory, calls=1, verified=True, executions=[])
        agent.search_events = []
        agent.tool_retries = []
        agent.usage = [dict(input_tokens=42, cached_tokens=7, output_tokens=5,
                            reasoning_tokens=3, summaries=["private reasoning summary"])]
        agent.side_effect = [self.answers.pop(0)]
        return agent

    def rows(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def test_equal_budgets_and_delayed_scoring(self):
        def reference(task):
            self.assertEqual(self.factory.call_count, 4)
            self.assertEqual([r["reference"] for r in self.rows()], [None] * 4)
            return "Yes"

        self.reference.side_effect = reference
        compare.main(["--limit", "1"])
        rows = self.rows()
        self.assertEqual([(r["agent"], r["native_reasoning"]) for r in rows], compare.VARIANTS)
        self.assertEqual([r["exact_match"] for r in rows], [True, False, True, True])
        self.assertEqual(self.client.call_count, 4)
        for call in self.factory.call_args_list:
            self.assertNotIn("max_iterations", call.kwargs)
            self.assertEqual(call.kwargs["default_model"], "fixture")
        self.assertEqual({row["max_calls"] for row in rows}, {50})
        stores = [Path(call.kwargs["cache_dir"]) for call in self.factory.call_args_list]
        self.assertEqual(len(set(stores)), 4)
        self.assertTrue(all(not store.exists() for store in stores))
        self.assertEqual(rows[0]["tools"], {"read_file": 1})
        self.assertEqual(rows[0]["tool_errors"], {"invalid_input": 1})
        self.assertEqual(rows[0]["input_tokens"], 42)
        self.assertEqual(rows[0]["reasoning_tokens"], 3)
        self.assertNotIn("private", self.path.read_text())
        self.assertIn("LLM off", self.out.getvalue())
        self.assertIn("Code low", self.out.getvalue())
        self.assertEqual(self.out.getvalue().strip().splitlines()[-1].split(), ["Exact", "1/1", "0/1", "1/1", "1/1"])
        self.load.assert_not_called()
        self.project_key.assert_called_once_with(load_settings=False)
        self.submit.assert_not_called()

    def test_default_final_is_recorded_and_cannot_resume_as_review(self):
        compare.main(["--limit", "1"])
        self.assertEqual({row["settings"]["execution"]["answer_mode"] for row in self.rows()}, {"final"})
        with self.assertRaisesRegex(SystemExit, "could not continue"):
            compare.main(["--limit", "1", "--answer-mode", "review"])
        self.assertEqual(self.factory.call_count, 4)

    def test_overrides_are_saved_and_checked_before_resuming(self):
        shared = {"reasoning_effort": "medium", "profile": "medium", "max_search_requests": 5}
        individual = {"code": {"models": {"code_writer": "test-writer"}, "search_provider": "public"}}
        tasks = [course.Task("a", "One?")]
        compare.compare(tasks, self.path, shared_settings=shared, agent_settings=individual)
        rows = self.rows()
        self.assertEqual([r["settings"]["model"]["reasoning_effort"] for r in rows],
                         ["none", "medium", "none", "medium"])
        self.assertEqual([r["settings"]["model"]["roles"] for r in rows],
                         [{}, {}, {"code_writer": "test-writer"}, {"code_writer": "test-writer"}])
        self.assertTrue(all(r["max_calls"] == 100 for r in rows))
        self.assertEqual(rows[-1]["search_provider"], "public")
        self.assertIn("Code medium", self.out.getvalue())
        compare.compare(tasks, self.path, shared_settings=shared, agent_settings=individual)
        with self.assertRaisesRegex(ValueError, "settings"):
            compare.compare(tasks, self.path, shared_settings={**shared, "reasoning_effort": "high"},
                            agent_settings=individual)
        self.assertEqual(self.factory.call_count, 4)

    def test_unknown_variant_or_invalid_override_rejected_before_billing(self):
        for overrides in ({"typo": {}}, {"code": {"max_calls": 1}}):
            with self.assertRaises(ValueError):
                compare.compare([course.Task("a", "One?")], self.path, agent_settings=overrides)
        self.factory.assert_not_called()
        self.client.assert_not_called()

    def test_default_prefers_fresh_project_key(self):
        key = SecretStr("replacement-test-value")
        self.project_key.return_value = key
        compare.main(["--limit", "1"])
        self.assertTrue(all(call.kwargs["key"] is key for call in self.client.call_args_list))

    def test_direct_comparison_resolves_one_key_for_all_four_clients(self):
        key = SecretStr("replacement-test-value")
        self.project_key.return_value = key
        compare.compare([course.Task("a", "One?")], self.path)
        self.project_key.assert_called_once_with(load_settings=False)
        self.assertEqual(self.client.call_count, 4)
        self.assertTrue(all(call.kwargs["key"] is key for call in self.client.call_args_list))

    def test_search_mode_applies_to_both_agents_and_separates_checkpoints(self):
        compare.main(["--limit", "1", "--search-provider", "auto"])
        self.assertTrue(all(call.kwargs["search_provider"] == "auto" for call in self.factory.call_args_list))
        self.assertEqual({row["search_provider"] for row in self.rows()}, {"auto"})
        with self.assertRaises(SystemExit):
            compare.main(["--limit", "1", "--search-provider", "openai"])

    def test_process_only_skips_the_project_loader(self):
        def check_source(*args, **kwargs):
            self.assertEqual(compare.config.search_key_source.get(), "process")
            return self.solver(*args, **kwargs)

        self.factory.side_effect = check_source
        compare.main(["--process-key", "--limit", "1"])
        self.assertEqual(compare.config.search_key_source.get(), "auto")
        self.project_key.assert_not_called()
        self.assertEqual(self.client.call_args.kwargs["key"], SecretStr("synthetic-key"))

    def test_explicit_project_key_is_scoped_to_the_batch(self):
        """Only the chosen credential reaches the client. Never save an echoed key."""
        key = SecretStr("replacement-test-value")
        self.project_key.return_value = key
        self.answers[0] = Prediction(key.get_secret_value())
        compare.main(["--project-key", "--limit", "1"])
        self.project_key.assert_called_once_with(load_settings=False)
        self.assertEqual(self.client.call_count, 4)
        self.assertTrue(all(call.kwargs["key"] is key for call in self.client.call_args_list))
        self.assertNotIn(key.get_secret_value(), self.path.read_text())
        self.load.assert_not_called()

    def test_missing_explicit_project_key_does_not_bill_another_account(self):
        self.project_key.return_value = None
        with self.assertRaises(SystemExit):
            compare.main(["--project-key"])
        self.questions.assert_not_called()
        self.client.assert_not_called()

    def test_auth_failure_preserves_partial_checkpoint_and_resumes(self):
        response = httpx.Response(401, request=httpx.Request("POST", "https://mock.invalid"))
        self.answers.insert(1, AuthenticationError("synthetic-key", response=response, body=None))
        with self.assertRaisesRegex(SystemExit, "authentication failed") as error:
            compare.main(["--task-id", "b"])
        self.assertNotIn("synthetic-key", str(error.exception))
        self.assertEqual(len(self.rows()), 1)
        self.reference.assert_not_called()
        compare.main(["--task-id", "b"])
        compare.main(["--task-id", "b"])
        self.assertEqual(len(self.rows()), 4)
        self.assertEqual(self.factory.call_count, 5)
        self.reference.assert_called_once_with(self.questions.return_value[1])

    def test_other_errors_remain_private_and_missing_labels_retry(self):
        self.answers[0] = ValueError("private message")
        self.answers[1] = Prediction("synthetic-key")
        self.reference.side_effect = [requests.Timeout("private"), "Yes"]
        compare.main(["--limit", "1"])
        self.assertEqual(self.rows()[0]["error"], "ValueError")
        self.assertIsNone(self.rows()[0]["exact_match"])
        compare.main(["--limit", "1"])
        self.assertFalse(self.rows()[0]["exact_match"])
        self.assertEqual(self.factory.call_count, 4)
        self.assertNotIn("private", self.path.read_text())
        self.assertNotIn("synthetic-key", self.path.read_text())

    def test_outage_is_unscored_only_for_the_interrupted_variant(self):
        self.answers[1] = ToolUnavailable("web_search", "rate_limited", 3)
        self.answers[2] = ValueError("private message")
        compare.main(["--limit", "1"])
        rows = self.rows()
        self.assertEqual([r["exact_match"] for r in rows], [True, None, False, True])
        self.assertEqual((rows[1]["answer"], rows[1]["review"], rows[1]["input_tokens"]), ("", "unavailable", 42))
        self.assertEqual(self.out.getvalue().strip().splitlines()[-1].split(), ["Exact", "1/1", "n/a", "0/1", "1/1"])
        compare.main(["--report"])
        report = " ".join(self.out.getvalue().split())
        self.assertIn("Outages 0 1 0 0", report)
        self.assertIn("Errors 0 0 1 0", report)
        self.assertIn("Input 42 42 42 42", report)

    def test_all_outages_skip_reference_lookup(self):
        self.answers = [ToolUnavailable("read_wikipedia", "network_error") for _ in compare.VARIANTS]
        compare.main(["--limit", "1"])
        self.reference.assert_not_called()
        self.assertTrue(all(r["exact_match"] is None for r in self.rows()))

    def test_different_model_has_independent_rows(self):
        self.answers *= 2
        compare.main(["--limit", "1"])
        with patch.dict(os.environ, OPENAI_MODEL="second"):
            compare.main(["--limit", "1"])
        self.assertEqual([r["model"] for r in self.rows()], ["fixture"] * 4 + ["second"] * 4)

    def test_no_process_key_stops_before_requests(self):
        with patch.dict(os.environ, OPENAI_API_KEY=""), self.assertRaises(SystemExit):
            compare.main([])
        self.questions.assert_not_called()
        self.load.assert_not_called()
        self.client.assert_not_called()

    def test_offline_report_keeps_partial_attempts_and_separates_models(self):
        """Do not count unscored work as wrong or expose the saved predictions."""
        row = dict(task_id="a", model="first", agent="llm", native_reasoning=False,
                   answer="private", error="", exact_match=True, calls=3,
                   tools={"reader": 2}, tool_errors={"duplicate": 1},
                   input_tokens=98, cached_tokens=12, output_tokens=7, reasoning_tokens=1)
        rows = [row, dict(row, task_id="b", exact_match=None),
                dict(row, model="second", agent="code", native_reasoning=True,
                     exact_match=False, error="ValueError")]
        content = "".join(json.dumps(r) + "\n" for r in rows)
        self.path.write_text(content)
        with patch.dict(os.environ, OPENAI_API_KEY=""):
            compare.main(["--report", "--output", str(self.path)])
        text = self.out.getvalue()
        self.assertNotIn("private", text)
        first, second = text.split("Model second")
        for expected in ("Exact 1/1 n/a n/a n/a", "Attempts 2 0 0 0", "Calls 6 0 0 0",
                         "Tools 4 0 0 0", "Blocked 2 0 0 0", "Input 196 0 0 0", "Cached 24 0 0 0"):
            self.assertIn(expected, " ".join(first.split()))
        self.assertIn("Exact n/a n/a n/a 0/1", " ".join(second.split()))
        self.assertIn("Errors 0 0 0 1", " ".join(second.split()))
        self.assertEqual(self.path.read_text(), content)
        for hook in (self.questions, self.reference, self.project_key, self.load, self.client, self.factory):
            hook.assert_not_called()

    def test_report_never_starts_an_experiment_or_loads_credentials(self):
        compare.main(["--report"])
        self.assertIn("No saved attempts", self.out.getvalue())
        self.assertFalse(self.path.exists())
        for option in (["--project-key"], ["--limit", "1"], ["--task-id", "a"]):
            with self.assertRaises(SystemExit):
                compare.main(["--report", *option])
        self.project_key.assert_not_called()
        self.questions.assert_not_called()
        self.client.assert_not_called()
