"""Exercise the local workflow with sample questions and simulated model calls."""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pydantic import SecretStr

import evaluate
from gaia_agent import config
from gaia_agent import Prediction
from gaia_agent.benchmark import course, evaluation, notebook
from gaia_agent.benchmark.course import Task
from gaia_agent.tools.failures import ToolUnavailable


def run_cli(*args):
    """Run the command-line parser in this process and capture what it prints."""
    out = io.StringIO()
    with patch("sys.argv", ["evaluate.py", *args]), patch("sys.stdout", out):
        evaluate.main()
        return out.getvalue()


class EvaluationTests(unittest.TestCase):
    """Follow a question from the preview through a saved run to submission."""

    def setUp(self):
        """Isolate all course calls and any saved runs from the real project."""
        self.tasks = [Task("a", "First?", "a.png"), Task("b", "Second?")]
        questions = patch.object(course, "get_questions", return_value=self.tasks)
        questions.start()
        self.addCleanup(questions.stop)
        submit = patch.object(course, "submit_answers")
        self.submit = submit.start()
        self.addCleanup(submit.stop)

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        results = patch.object(config, "RESULTS_DIR", Path(folder.name) / "saved")
        results.start()
        self.addCleanup(results.stop)
        self.enterContext(patch.object(config, "ENV_FILE", Path(folder.name) / "fixture.conf"))
        self.create_client = self.enterContext(patch.object(config, "create_client"))
        self.client = self.create_client.return_value.__enter__.return_value

    @patch.dict(os.environ, SPACE_ID="", OPENAI_MODEL="from-shell")
    def test_config_uses_fixture_and_preserves_existing_variables(self):
        """A temporary file supplies only the settings missing from the shell."""
        with tempfile.TemporaryDirectory() as folder:
            fixture = Path(folder) / "sample.conf"
            fixture.write_text("GAIA_TEST=loaded\nOPENAI_MODEL=from-file\n", encoding="utf-8")
            with patch.object(config, "ENV_FILE", fixture):
                config.load_config()
                self.assertEqual(os.environ["GAIA_TEST"], "loaded")
                self.assertEqual(os.environ["OPENAI_MODEL"], "from-shell")

    def test_batch_continues_after_failure_and_skips_failed_task(self):
        """Keep errors in the local report and send only completed answers."""
        agent = Mock(side_effect=[ValueError("Bad file"), Prediction("0")])
        rows = list(evaluation.evaluate(self.tasks, agent))
        self.assertEqual(rows[0].error, "Bad file")
        self.assertEqual(rows[0].answer, "")
        self.assertEqual(rows[1].answer, "0")
        self.submit.assert_not_called()
        evaluation.score(rows, "user", "user/space")
        self.submit.assert_called_once_with("user", "user/space", {"b": "0"})

    def test_interrupted_question_stays_unscored_when_reloaded(self):
        """One outage stops one prediction and blocks scoring the incomplete batch."""
        failure = ToolUnavailable("web_search", "rate_limited", 3)
        failure.__cause__ = RuntimeError("private diagnostic")
        agent = Mock(side_effect=[failure, Prediction("0")])
        rows = list(evaluation.evaluate(self.tasks, agent))
        saved = evaluation.save_results(rows).read_text(encoding="utf-8")
        self.assertNotIn("private diagnostic", saved)
        restored = [evaluation.Result(**row) for row in json.loads(saved)]
        unavailable, success = restored
        self.assertEqual(unavailable.answer, "")
        self.assertEqual(unavailable.error, str(failure))
        self.assertTrue(unavailable.tool_unavailable)
        self.assertEqual(unavailable.metadata, dict(
            status="tool_unavailable", tool="web_search", code="rate_limited", attempts=3,
        ))
        self.assertEqual(success.answer, "0")
        self.assertFalse(success.tool_unavailable)
        with self.assertRaisesRegex(ValueError, "tool outage"):
            evaluation.score(restored, "user", "user/space")
        self.submit.assert_not_called()
        course.get_questions.assert_not_called()

    def test_notebook_suppresses_answer_and_scoring_on_outage(self):
        """Keep the community label separate and never record a fabricated prediction."""
        solver = Mock(side_effect=ToolUnavailable("web_search", "network_error", 2),
                      last_run=None, search_events=[], usage=[])
        trials, output = {}, io.StringIO()
        with (patch.object(config, "project_key", return_value=None),
              patch.object(notebook, "create_agent", return_value=solver),
              patch.object(notebook.LLMLog, "http_client"),
              patch.object(course, "get_reference_answer", return_value="example"),
              patch("sys.stdout", output)):
            result, expected, _ = notebook.run_question(1, agent="code", trials=trials)
        self.assertTrue(result.tool_unavailable)
        self.assertEqual(expected, "example")
        self.assertIn("Attempt stopped →", output.getvalue())
        self.assertIn("Exact match → Unavailable", output.getvalue())
        self.assertNotIn("Agent answer →", output.getvalue())
        self.assertEqual(trials, {})

    def test_notebook_explains_unfinished_work_once_and_keeps_the_scored_value_empty(self):
        gap = "Required source inspection incomplete (e2, 8/14 inspected, too little time for the next request)"
        prediction = Prediction("", metadata=dict(status="unresolved", verified=False, gaps=gap, stopped=gap))
        solver = Mock(return_value=prediction, last_run=dict(verified=False, calls=4), search_events=[], usage=[])
        output = io.StringIO()
        with (patch.object(notebook, "create_agent", return_value=solver),
              patch.object(notebook.LLMLog, "http_client"),
              patch.object(course, "get_reference_answer", return_value="example"),
              patch("sys.stdout", output)):
            result, _, _ = notebook.run_question(1, agent="llm")
        self.assertEqual(result.answer, "")
        self.assertEqual(output.getvalue().count(gap), 1)
        self.assertIn("No answer → unresolved", output.getvalue())
        self.assertNotIn("Agent answer →", output.getvalue())
        self.assertIn("Exact match → No", output.getvalue())

    def test_metadata_stays_in_the_local_run_and_out_of_scoring(self):
        """New rows and older JSON without metadata can be scored together."""
        meta = dict(status="best_effort", verified=False, confidence="low",
                    gaps="Missing date", stopped="Action limit")
        agent = Mock(side_effect=[Prediction("first", metadata=meta), Prediction("second")])
        rows = list(evaluation.evaluate(self.tasks, agent))
        data = json.loads(evaluation.save_results(rows).read_text(encoding="utf-8"))
        self.assertEqual(data[0]["metadata"], meta)
        self.assertEqual(data[1].pop("metadata"), {})
        restored = [evaluation.Result(**row) for row in data]
        self.assertEqual(restored[1].metadata, {})
        evaluation.score(restored, "user", "user/space")
        self.submit.assert_called_once_with("user", "user/space", {"a": "first", "b": "second"})

    def test_rejects_missing_duplicate_and_unknown_ids(self):
        """Each task in a full run must correspond to one current course ID."""
        a = evaluation.Result("a", "First?", "1")
        b = evaluation.Result("b", "Second?", "2")
        c = evaluation.Result("c", "Other?", "3")
        for rows in ([a], [a, a], [a, b, b], [a, c]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                evaluation.score(rows, "user", "user/space")
        self.submit.assert_not_called()

    def test_saved_solution_links_prevent_submission(self):
        """A results file from before the safeguards must also pass the checks."""
        rows = [evaluation.Result("a", "One?", "1", ("https://example.org/task_run_logs/x",)),
                evaluation.Result("b", "Two?", "2")]
        with self.assertRaisesRegex(ValueError, "Disallowed benchmark source"):
            evaluation.score(rows, "user", "user/space")
        self.submit.assert_not_called()

    @patch("evaluate.create_agent")
    def test_preview_uses_no_inference_or_submission(self, agent):
        """Running the CLI with no arguments should only list questions."""
        output = run_cli()
        self.assertIn("a.png", output)
        self.assertIn("Second?", output)
        self.create_client.assert_not_called()
        agent.assert_not_called()
        self.submit.assert_not_called()

    @patch.dict(os.environ, {"OPENAI_API_KEY": "stale-test-value"}, clear=True)
    @patch("evaluate.create_agent")
    def test_cli_refreshes_the_client_for_each_live_run(self, agent):
        agent.return_value.return_value = Prediction("1")
        for key in ("test-key-one", "test-key-two"):
            config.ENV_FILE.write_text(f"OPENAI_API_KEY={key}\n")
            run_cli("--limit", "1")
            self.create_client.assert_called_with(key=SecretStr(key))
            self.assertEqual(os.getenv("OPENAI_API_KEY"), "stale-test-value")

    @patch.dict(os.environ, OPENAI_API_KEY="test-key")
    @patch("evaluate.save_results")
    @patch("gaia_agent.agents.factory.BasicAgent")
    def test_native_reasoning_flag(self, agent, save_results):
        """The reasoning switch applies to the selected questions."""
        agent.return_value.return_value = Prediction("1")
        run_cli("--limit", "1", "--native-reasoning", "--search-provider", "auto")
        agent.assert_called_once_with(client=self.client, native_reasoning=True, search_provider="auto")

    @patch.dict(os.environ, OPENAI_API_KEY="test-key")
    @patch("gaia_agent.agents.factory.BasicAgent")
    @patch("gaia_agent.agents.factory.LLMAgent")
    def test_llm_options(self, agent, baseline):
        """The LLM defaults and overrides are independent of the baseline."""
        agent.return_value.return_value = Prediction("42")
        run_cli("--agent", "llm", "--limit", "1")
        agent.assert_called_once_with(
            client=self.client, native_reasoning=False, profile="low", answer_mode="final", force_best_answer=True,
        )
        run_cli(
            "--agent", "llm", "--task-id", "b", "--max-calls", "10",
            "--no-best-effort", "--native-reasoning", "--search-provider", "brave",
        )
        agent.assert_called_with(
            client=self.client, native_reasoning=True, profile="low", answer_mode="review", max_calls=10, force_best_answer=False,
            search_provider="brave",
        )
        baseline.assert_not_called()
        self.submit.assert_not_called()

    @patch.dict(os.environ, OPENAI_API_KEY="test-key")
    @patch("gaia_agent.agents.factory.CodeAgent")
    def test_code_agent(self, agent):
        """The programmatic solver uses the same result and budget interfaces."""
        agent.return_value.return_value = Prediction("2")
        output = run_cli("--agent", "code", "--limit", "1", "--max-calls", "7")
        agent.assert_called_once_with(
            client=self.client, native_reasoning=False, profile="low", answer_mode="final", max_calls=7, force_best_answer=True,
        )
        self.assertIn("Answer → 2", output)
        self.submit.assert_not_called()

    def test_reject_invalid_settings(self):
        """Reject contradictory flags and impossible budgets before fetching tasks."""
        for args in (("--adaptive",), ("--max-iterations", "3"),
                     ("--max-calls", "2"), ("--agent", "unknown"),
                     ("--agent", "llm", "--answer-mode", "final", "--no-best-effort")):
            with self.subTest(args=args), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                run_cli("--limit", "1", *args)
        course.get_questions.assert_not_called()

    @patch.dict(os.environ, OPENAI_API_KEY="test-key")
    @patch("gaia_agent.agents.factory.BasicAgent")
    def test_save_then_submit_without_rerunning(self, agent):
        """The submission command reuses answers and avoids further model calls."""
        agent.return_value.side_effect = [
            Prediction("1", ("https://example.org/",)),
            Prediction("2"),
        ]
        output = run_cli("--all")
        self.assertIn("First?\nAnswer → 1", output)
        self.assertIn("Second?\nAnswer → 2", output)
        self.submit.assert_not_called()
        (path,) = config.RESULTS_DIR.glob("*.json")
        rows = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual([row["task_id"] for row in rows], ["a", "b"])
        self.assertEqual(rows[0]["sources"], ["https://example.org/"])

        self.submit.return_value = {"score": 50}
        output = run_cli(
            "--submit", str(path), "--username", "user", "--space-id", "user/space"
        )
        self.assertEqual(json.loads(output)["score"], 50)
        self.submit.assert_called_once_with("user", "user/space", {"a": "1", "b": "2"})
        agent.assert_called_once_with(client=self.client, native_reasoning=False)
