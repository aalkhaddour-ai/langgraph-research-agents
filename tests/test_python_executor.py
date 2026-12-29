"""Use pipes and a mock Docker client. These tests never launch a subprocess."""

import json
import os
import unittest
from unittest.mock import patch

from gaia_agent.tools import python_executor as runner
from gaia_agent.tools import sandbox_packages
from gaia_agent.tools.failures import ToolFailure


class PythonExecutorTests(unittest.TestCase):
    def test_supplied_script_stays_intact(self):
        script = "from random import randint\nprint(randint(0, 100))"
        data = json.loads(runner._payload(script, {}))
        self.assertEqual(data, {"code": script, "files": {}})

    def setUp(self):
        self.start = self.enterContext(patch.object(runner.subprocess, "Popen"))
        self.remove = self.enterContext(patch.object(runner.subprocess, "run"))
        self.process = self.start.return_value.__enter__.return_value
        self.process.returncode = None

    def pipe(self):
        """Real anonymous pipes exercise the bounded I/O loop without Docker."""
        read, write = os.pipe()
        return (
            self.enterContext(os.fdopen(read, "rb")),
            self.enterContext(os.fdopen(write, "wb")),
        )

    def connect(self, output=b"", error=b"", status=0):
        """Supply a simulated Docker response and capture the payload sent to stdin."""
        self.sent, self.process.stdin = self.pipe()
        self.process.stdout, stdout = self.pipe()
        self.process.stderr, stderr = self.pipe()
        for writer, data in [(stdout, output), (stderr, error)]:
            writer.write(data)
            writer.close()

        def finish(timeout):
            self.process.returncode = status
            return status

        self.process.wait.side_effect = finish

    def test_isolation_and_payload(self):
        """Only explicit data goes through stdin. Keep host settings and paths out."""
        self.connect(output=b"42\n")
        code = 'print(open("sample.txt").read())'
        with patch.dict(os.environ, OPENAI_API_KEY="synthetic-key"):
            self.assertEqual(runner.execute_python(code, {"sample.txt": b"42"}), "42")
        command = self.start.call_args.args[0]
        self.assertTrue({
            "--network=none", "--read-only", "--cap-drop=ALL", "--user=65534:65534",
            "--pull=never", "--security-opt=no-new-privileges", "--memory=256m",
            "--pids-limit=32", "--cpus=1", "--rm", "python:3.12.16-slim-bookworm",
        }.issubset(command))
        self.assertFalse(any(arg.startswith(("--mount", "--volume", "-v")) for arg in command))
        self.assertNotIn(code, command)
        options = self.start.call_args.kwargs
        self.assertFalse(options.get("shell", False))
        self.assertEqual(set(options["env"]), {"HOME", "PATH", "DOCKER_CONFIG"})
        self.assertEqual(json.load(self.sent), {"code": code, "files": {"sample.txt": "NDI="}})
        self.remove.assert_not_called()

    def test_no_local_fallback(self):
        """When Docker is missing, never run the submitted program another way."""
        self.start.side_effect = FileNotFoundError("sensitive path")
        with self.assertRaisesRegex(ValueError, "requires local Docker"):
            runner.execute_python("print(1)")
        self.start.assert_called_once()
        self.remove.assert_not_called()

    def test_only_approved_offline_packages_enter_the_container(self):
        """A model-supplied name cannot become a pip flag, file path or remote URL."""
        for package in ("--index-url", "../private.whl", "https://example.org/package"):
            with self.assertRaises(ToolFailure):
                runner.execute_python("pass", package=package)
        self.start.assert_not_called()
        self.connect(output=b"ok")
        with patch.object(sandbox_packages, "_wheel", return_value=("pypdf.whl", b"fixture")):
            self.assertEqual(runner.execute_python("import pypdf", package="pypdf"), "ok")
        self.assertEqual(list(json.load(self.sent)["wheels"]), ["pypdf.whl"])
        self.assertIn("--no-index", runner.BOOTSTRAP)
        self.assertIn("--network=none", self.start.call_args.args[0])

    def test_tampered_wheel_rejected_before_startup(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as root, patch.object(sandbox_packages, "CACHE", Path(root)):
            version, _ = sandbox_packages.WHEELS["pypdf"]
            Path(root, f"pypdf-{version}-py3-none-any.whl").write_bytes(b"bad")
            with self.assertRaisesRegex(ToolFailure, "verification"):
                runner.execute_python("pass", package="pypdf")
        self.start.assert_not_called()

    def test_missing_module_error_never_echoes_the_script(self):
        self.connect(output=b"private material\nModuleNotFoundError: missing", status=1)
        with self.assertRaises(ToolFailure) as error:
            runner.execute_python("pass")
        self.assertEqual(error.exception.code, "module_missing")
        self.assertNotIn("private material", str(error.exception.report()))
        self.assertIn("openpyxl", error.exception.capabilities)

    def test_bad_inputs_never_reach_docker(self):
        for code, files in [("", {}), ("pass", {"../x": b""}), ("pass", {"/x": b""}),
                            ("pass", {"x": b"a" * (8 * 1024**2 + 1)})]:
            with self.assertRaises(ValueError):
                runner.execute_python(code, files)
        self.start.assert_not_called()

    def test_timeout_removes_only_the_named_container(self):
        self.connect()
        with patch.object(runner, "monotonic", side_effect=[0, 100]):
            with self.assertRaisesRegex(ValueError, "timed out"):
                runner.execute_python("pass")
        self.process.kill.assert_called_once()
        command = self.start.call_args.args[0]
        name = command[command.index("--name") + 1]
        self.assertEqual(self.remove.call_args.args[0], [*runner.DOCKER, "rm", "--force", name])

    def test_excess_output_stops_the_container(self):
        self.connect(output=b"12345")
        with patch.object(runner, "MAX_OUTPUT", 4), self.assertRaisesRegex(ValueError, "output"):
            runner.execute_python("print(12345)")
        self.remove.assert_called_once()

    def test_cli_warnings_and_failed_programs_are_errors(self):
        """Never pass a daemon warning or a failed program's partial text to the model."""
        self.connect(error=b"warning")
        with self.assertRaisesRegex(ValueError, "Docker limits"):
            runner.execute_python("pass")
        self.connect(output=b"partial", status=1)
        with self.assertRaisesRegex(ValueError, "execution failed"):
            runner.execute_python("pass")
