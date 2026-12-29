"""Exercise the native GPT runner with synthetic manifests, clients and worker replies."""

import csv
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import SecretStr

from gaia_agent import Prediction, config
from gaia_agent.tracing import expenses
from scripts import check_native as native, score_trials


class NativeRunnerTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.inputs, self.output = root / "inputs", root / "predictions"
        self.inputs.mkdir()
        self.tasks = [dict(task_id=f"item-{i}", question=f"Question {i}?") for i in range(20)]
        (self.inputs / "questions.json").write_text(json.dumps(self.tasks))
        self.key = SecretStr("synthetic-worker-key")
        self.enterContext(patch.dict("os.environ", {"PYTHON_DOTENV_DISABLED": "1"}, clear=True))
        self.loader = self.enterContext(patch.object(config, "batch_key", return_value=self.key))
        self.references = self.enterContext(patch.object(score_trials, "references"))
        self.process = self.enterContext(patch.object(native.subprocess, "run", side_effect=self.reply))
        self.enterContext(patch.object(native.os, "umask"))
        self.stdout = self.enterContext(patch("sys.stdout", new_callable=io.StringIO))
        self.started, self.workspaces, self.errors = [], [], {}

    def batch(self, *args):
        argv = ["check_native", str(self.output), "--inputs", str(self.inputs), *args]
        with patch("sys.argv", argv):
            native.main()

    def reply(self, cmd, *, cwd, env, input, **options):
        """Check the worker boundary and leave a file to prove cleanup on every exit."""
        self.assertEqual(input, self.key.get_secret_value())
        self.assertNotIn(input, str((cmd, env)))
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertEqual(env["PYTHON_DOTENV_DISABLED"], "1")
        self.assertTrue(all(env[k] == cwd for k in ("HOME", "TMPDIR", "XDG_CACHE_HOME")))
        work = Path(cwd)
        self.assertEqual(list(work.iterdir()), [])
        (work / "evidence").write_text("private observation")
        self.workspaces.append(work)
        index = int(cmd[cmd.index("--worker") + 1])
        self.started.append(index)
        error = self.errors.get(index, "")
        row = dict(task_id=self.tasks[index]["task_id"], model=native.MODEL, error=error,
                   answer="" if error else " Blue ", calls=1, tools={}, priced_usd="0.001",
                   agent=cmd[cmd.index("--agent") + 1], reasoning="--off" not in cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(row))

    def test_isolated_workers_resume_only_pending_indices(self):
        flags = ("--agent", "code", "--off", "--process-key", "--only")
        self.batch(*flags, "2", "2", "0")
        self.loader.assert_called_once_with("process", official_only=True)
        self.batch(*flags, "2", "3", "0")
        self.assertEqual(self.started, [2, 0, 3])
        self.assertEqual(len(set(self.workspaces)), 3)
        self.assertFalse(any(work.exists() for work in self.workspaces))
        for path in self.output.glob("*.json"):
            self.assertTrue(json.loads(path.read_text())["cache_cleared"])
            self.assertNotIn(self.key.get_secret_value(), path.read_text())
        self.references.assert_not_called()

    def test_complete_run_and_scoring_skip_credentials_and_inference(self):
        self.errors[4] = "ValueError"
        self.batch()
        self.assertEqual(sorted(self.started), list(range(20)))
        self.references.assert_not_called()
        self.assertFalse((self.output / "details.csv").exists())
        frozen = {p: p.read_bytes() for p in self.output.glob("*.json")}
        self.loader.reset_mock()
        self.process.reset_mock()
        self.batch()
        self.references.assert_not_called()
        self.references.return_value = {t["task_id"]: "blue" for t in reversed(self.tasks)}
        self.batch("--score")
        self.references.assert_called_once_with({t["task_id"]: t["question"] for t in self.tasks})
        self.loader.assert_not_called()
        self.process.assert_not_called()
        self.assertEqual(frozen, {p: p.read_bytes() for p in frozen})
        with (self.output / "details.csv").open() as report:
            rows = list(csv.DictReader(report))
        self.assertEqual([r["index"] for r in rows if r["exact_match"] == "False"], ["4"])
        self.assertIn("19/20 exact", self.stdout.getvalue())

    def test_configuration_or_task_identity_change_blocks_resume(self):
        self.batch("--only", "0")
        self.loader.reset_mock()
        for change in (["--off"], ["--agent", "code"]):
            with self.assertRaises(ValueError):
                self.batch(*change)
        self.tasks[0]["task_id"] = "replaced"
        (self.inputs / "questions.json").write_text(json.dumps(self.tasks))
        with self.assertRaises(ValueError):
            self.batch()
        self.loader.assert_not_called()
        self.assertEqual(self.started, [0])

    def test_resume_rejects_changed_input_bytes_before_loading_credentials(self):
        self.tasks[0]["file_name"] = "test.csv"
        (self.inputs / "questions.json").write_text(json.dumps(self.tasks))
        attachment = self.inputs / "test.csv"
        attachment.write_text("before")
        self.batch("--only", "0")
        attachment.write_text("after")
        self.loader.reset_mock()
        with self.assertRaisesRegex(ValueError, "Code or inputs changed"):
            self.batch()
        self.loader.assert_not_called()
        self.assertEqual(self.started, [0])

    def test_refuse_a_symlinked_checkpoint_before_loading_credentials_or_labels(self):
        self.batch("--only", "0")
        path = self.output / "00.json"
        target = path.rename(self.output.parent / "other.json")
        path.symlink_to(target)
        self.loader.reset_mock()
        for mode in ([], ["--score"]):
            with self.assertRaises(ValueError):
                self.batch(*mode)
        self.assertEqual(self.started, [0])
        self.loader.assert_not_called()
        self.references.assert_not_called()

    def test_provider_failure_preserves_cost_without_saving_an_answer(self):
        errors = ("AuthenticationError", "PermissionDeniedError", "APIConnectionError",
                  "APITimeoutError", "RateLimitError", "InternalServerError", "ToolUnavailable")
        for error in errors:
            self.errors[0] = error
            with self.assertRaisesRegex(RuntimeError, error):
                self.batch()
            self.assertFalse((self.output / "00.json").exists())
            self.assertFalse(self.workspaces[-1].exists())
        self.assertEqual(self.started, [0] * len(errors))
        lines = (self.output / "interruptions.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), len(errors))
        self.assertTrue(all(json.loads(line)["priced_usd"] == "0.001" for line in lines))
        self.errors.clear()
        self.batch("--only", "0")
        self.assertTrue((self.output / "00.json").exists())

    def test_parallel_interruption_stops_before_next_group(self):
        self.errors[4] = "APIConnectionError"
        with self.assertRaisesRegex(RuntimeError, "APIConnectionError"):
            self.batch()
        self.assertFalse(any(i > 4 for i in self.started))
        self.assertFalse(any(work.exists() for work in self.workspaces))
        self.references.assert_not_called()

    def test_worker_sees_only_requested_attachment_and_redacts_credential_echo(self):
        work = self.inputs.parent / "worker"
        work.mkdir()
        (self.inputs / "clip.txt").write_text("selected file")
        (self.inputs / "unrelated.txt").write_text("unrelated file")
        self.tasks[0]["file_name"] = "clip.txt"

        def solve(task, *, store, file_id):
            self.assertEqual([item.id for item in store.list_artifacts()], [file_id])
            self.assertEqual(store.read(file_id), b"selected file")
            expenses.append(dict(estimated_usd=0.005, input_tokens=12, output_tokens=3))
            expenses.append(dict(estimated_usd=None))
            return Prediction(self.key.get_secret_value())

        with (patch.object(Path, "cwd", return_value=work), patch("gaia_agent.create_agent") as factory,
              patch("sys.stdin", io.StringIO(self.key.get_secret_value())), patch.object(expenses, "append") as log,
              patch("openai.DefaultHttpxClient"), patch.object(config, "create_client") as client):
            factory.return_value.side_effect = solve
            factory.return_value.last_run = None
            factory.return_value.usage = [dict(role="planner", http_status=503)]
            factory.return_value.search_events = []
            native.worker(self.tasks[0], self.inputs, "llm", True)
        self.assertEqual(client.call_args.kwargs["key"], self.key)
        self.assertEqual(log.call_count, 2)
        self.assertNotIn(self.key.get_secret_value(), self.stdout.getvalue())
        row = json.loads(self.stdout.getvalue())
        self.assertEqual((row["max_calls"], factory.call_args.kwargs["max_calls"]), (50, 50))
        self.assertEqual(row["model_errors"], [dict(role="planner", status=503)])
        self.assertEqual(row["search_events"], [])
        self.assertEqual((row["error"], row["priced_usd"], row["unpriced"]), ("", "0.005", 1))
        self.assertEqual((row["input_tokens"], row["output_tokens"]), (12, 3))
        self.loader.assert_not_called()
        self.references.assert_not_called()
