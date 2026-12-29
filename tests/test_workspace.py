"""Test the Docker boundary and error reporting with fixed synthetic inputs."""

import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from gaia_agent.tools import workspace as ws
from gaia_agent.tools.failures import ToolFailure


class ProgramDiagnosticsTests(unittest.TestCase):
    def test_inspection_reports_only_visible_regular_files_in_offline_workspace(self):
        """A sandbox preview cannot open files, traverse folders, or follow links."""
        workspace = ws.PythonWorkspace(wheels={})
        self.addCleanup(workspace.close)
        try:
            workspace.run("""
from pathlib import Path
Path('data').mkdir()
Path('data/inside').write_text('private')
Path('alias').symlink_to('data/inside')
Path('.hidden').touch()
Path('summary.txt').write_text('private')
""", {"inputs.json": b"private"})
            status = workspace.inspect(modules=["sys", "test_missing_module"], commands=["python"])
            self.assertEqual(status["modules"], {"sys": True, "test_missing_module": False})
            self.assertTrue(status["commands"]["python"].endswith("/python"))
            self.assertTrue(status["python"].startswith("3.12."))
            self.assertEqual(status["cwd"], "/work")
            self.assertGreater(status["free_bytes"], 0)
            self.assertEqual(status["files"], ["summary.txt"])
            self.assertFalse(status["files_truncated"])
            self.assertNotIn("private", str(status))
            workspace.run("from pathlib import Path\nfor i in range(20): Path(str(i)).touch()")
            status = workspace.inspect()
            self.assertEqual(len(status["files"]), 16)
            self.assertTrue(status["files_truncated"])
        except ToolFailure as failure:
            if failure.code == "sandbox_unavailable":
                self.skipTest("Local Docker image unavailable")
            raise

    def test_only_safe_repair_hints_reach_the_agent(self):
        # Exercise the actual bootstrap and parser with trusted fixtures only.
        cases = [
            ("def solve(rows):\n    return rows.get('private')\n\nprint('secret')\nsolve(['secret'])",
             "AttributeError at line 2 (list has no attribute get)."),
            ("class PrivateType(list): pass\nPrivateType().get('secret')",
             "AttributeError at line 2 (get)."),
            ("getattr([], 'private.txt')", "AttributeError at line 1."),
            ("getattr([], '12345')", "AttributeError at line 1."),
            ("raise ValueError('/private/path')", "ValueError at line 1."),
            ("def compute():\n    return missing\ncompute()", "NameError at line 2 (missing)."),
            ("pass\nif", "SyntaxError at line 2."),
        ]
        workspace = ws.PythonWorkspace()
        for code, expected in cases:
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as folder:
                result = subprocess.run(
                    [sys.executable, "-I", "-B", "-c", ws._RUN], cwd=folder, env=ws.CLI_ENV,
                    input=ws._payload(code, {}), capture_output=True, timeout=5, check=True,
                )
                with patch.object(workspace, "_execute", return_value=result.stdout.decode().strip()):
                    with self.assertRaises(ToolFailure) as error:
                        workspace.run(code)
                self.assertEqual(str(error.exception), expected)


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.workspace = ws.PythonWorkspace()
        self.command = self.enterContext(patch.object(ws.subprocess, "run"))
        self.command.return_value = subprocess.CompletedProcess([], 0, b"started", b"")
        self.launch = self.enterContext(patch.object(ws.subprocess, "Popen"))
        self.process = self.launch.return_value.__enter__.return_value
        self.process.returncode = 0
        self.exchange = self.enterContext(patch.object(ws, "_exchange", return_value="42"))
        self.addCleanup(self.workspace.close)

    def test_reuse_container_with_fresh_processes_and_no_host_access(self):
        code = 'print(open("value.txt").read())'
        self.assertEqual(self.workspace.run(code, {"value.txt": b"42"}), "42")
        self.assertEqual(json.loads(self.exchange.call_args.args[1]),
                         {"code": code, "files": {"value.txt": "NDI="}})
        self.workspace.run("print(2)")
        self.command.assert_called_once()
        run = self.command.call_args.args[0]
        self.assertTrue({"--network=none", "--read-only", "--cap-drop=ALL", "--pull=never",
                         "--user=65534:65534", "--pids-limit=32", "--memory=768m",
                         "--security-opt=no-new-privileges"}.issubset(run))
        self.assertFalse(any(arg.startswith(("--volume", "-v", "--mount")) for arg in run))
        name = run[run.index("--name") + 1]
        self.assertEqual(self.launch.call_count, 2)
        for args, kwargs in self.launch.call_args_list:
            self.assertIn(name, args[0])
            self.assertIn("exec", args[0])
            self.assertNotIn(code, args[0])
            self.assertEqual(kwargs["env"], ws.CLI_ENV)
        self.workspace.close()
        self.workspace.close()
        self.assertEqual(self.command.call_count, 2)
        self.assertEqual(self.command.call_args.args[0], [*ws.DOCKER, "rm", "--force", name])

    def test_pypi_download_separate_from_offline_install_and_replay(self):
        archive = b"python-dateutil==2.9.0.post0 six==1.17.0\nmock wheel archive"
        self.command.return_value = subprocess.CompletedProcess([], 0, archive, b"")
        pins = self.workspace.install(["python-dateutil"])
        self.assertEqual(pins, ["python-dateutil==2.9.0.post0", "six==1.17.0"])
        download, task = (call.args[0] for call in self.command.call_args_list)
        self.assertIn("--network=bridge", download)
        self.assertIn("--only-binary=:all:", ws._DOWNLOAD)
        self.assertIn("https://pypi.org/simple", ws._DOWNLOAD)
        self.assertNotIn(ws._RUN, download)
        self.assertIn("--network=none", task)
        self.assertIn("--no-index", ws._INSTALL)
        self.assertIn("--no-deps", ws._INSTALL)
        self.exchange.assert_called_once_with(self.process, archive)

        self.workspace.close()
        self.command.reset_mock()
        replay = ws.PythonWorkspace(wheels=self.workspace.wheels)
        self.addCleanup(replay.close)
        self.assertEqual(replay.install(pins), pins)
        self.exchange.assert_called_with(self.process, archive)
        self.command.assert_called_once()
        self.assertIn("--network=none", self.command.call_args.args[0])

    def test_native_packages_are_extracted_offline_and_replay_with_dependencies(self):
        archive = b"deb:jq==1.6-2.1+deb12u2 deb:libjq1==1:1.6-2.1+deb12u2\nmock deb archive"
        self.command.return_value = subprocess.CompletedProcess([], 0, archive, b"")
        pins = self.workspace.install(["deb:jq"])
        self.assertEqual(pins, ["deb:jq==1.6-2.1+deb12u2", "deb:libjq1==1:1.6-2.1+deb12u2"])
        download, task = (call.args[0] for call in self.command.call_args_list)
        self.assertIn("--network=bridge", download)
        self.assertIn(ws.native_packages.DOWNLOAD, download)
        self.assertIn("--download-only", ws.native_packages.DOWNLOAD)
        self.assertIn("signed-by=/usr/share/keyrings/", ws.native_packages.DOWNLOAD)
        self.assertIn("--network=none", task)
        self.assertIn('"/usr/bin/dpkg-deb", "--extract"', ws._INSTALL)
        self.exchange.assert_called_once_with(self.process, archive)

        self.workspace.close()
        self.command.reset_mock()
        replay = ws.PythonWorkspace(wheels=self.workspace.wheels)
        self.addCleanup(replay.close)
        self.assertEqual(replay.install(pins), pins)
        self.exchange.assert_called_with(self.process, archive)
        self.command.assert_called_once()
        self.assertIn("--network=none", self.command.call_args.args[0])

    def test_probe_uses_execution_paths_offline_and_passes_names_as_data(self):
        names = {"commands": ["jq", "other"], "modules": ["sys", "example_lib"]}
        result = {"commands": {"jq": "/site/native/usr/bin/jq", "other": None},
                  "modules": {"sys": True, "example_lib": False}}
        self.exchange.return_value = json.dumps(result)
        self.assertEqual(self.workspace.probe(**names), result)
        self.assertEqual(json.loads(self.exchange.call_args.args[1]), names)
        self.assertIn("--network=none", self.command.call_args.args[0])
        self.assertIn(ws.native_packages.PROBE, self.launch.call_args.args[0])
        self.assertIn(ws.native_packages.PATHS, ws._RUN)
        self.assertIn(ws.native_packages.PATHS, ws.native_packages.PROBE)
        self.assertIn("usr/games", ws.native_packages.PATHS)

    def test_empty_replay_cache_disables_network(self):
        for package in ("some-library", "deb:jq"):
            with self.assertRaisesRegex(ToolFailure, "recorded wheels"):
                ws.PythonWorkspace(wheels={}).install([package])
        self.command.assert_not_called()

    def test_untrusted_input_is_rejected_before_startup(self):
        for packages in ([], "numpy", ["a"] * 33, ["--no-index"], ["/host/path"],
                         ["name @ https://example.com"], ["git+https://example.com"],
                         ["numpy; other"], ["name==1\n--index-url"], ["a", 123],
                         ["numpy", "deb:jq"], ["deb:--help"], ["deb:../file"], ["deb:https://example.com"],
                         ["deb:jq=1"], ["deb:jq==1 --option"], ["numpy", "deb:jq;"]):
            with self.subTest(packages=packages), self.assertRaises(ToolFailure):
                self.workspace.install(packages)
        for names in ({"commands": ["/bin/ls"]}, {"commands": ["--help"]},
                      {"modules": ["pkg.sub"]}, {"modules": "sys"}, {"modules": [123]},
                      {"commands": ["python"] * 33}):
            for operation in (self.workspace.probe, self.workspace.inspect):
                with self.subTest(names=names, operation=operation.__name__), self.assertRaises(ToolFailure):
                    operation(**names)
        with self.assertRaises(ToolFailure):
            self.workspace.run("pass", {"../outside": b"42"})
        self.command.assert_not_called()
        self.launch.assert_not_called()

    def test_failed_program_can_be_corrected_without_exposing_partial_output(self):
        self.exchange.return_value = "sensitive\n__GAIA_ERROR__ ModuleNotFoundError 2 sympy"
        with self.assertRaises(ToolFailure) as error:
            self.workspace.run("import sympy")
        self.assertEqual(error.exception.code, "module_missing")
        self.assertEqual(str(error.exception), "ModuleNotFoundError at line 2 (sympy).")
        self.exchange.return_value = "ok"
        self.assertEqual(self.workspace.run("print('ok')"), "ok")
        self.command.assert_called_once()

    def test_timeout_removes_workspace_and_background_processes(self):
        self.process.returncode = None
        self.exchange.side_effect = TimeoutError
        with self.assertRaisesRegex(ToolFailure, "timed out"):
            self.workspace.run("while True: pass")
        self.process.kill.assert_called_once()
        start, cleanup = (call.args[0] for call in self.command.call_args_list)
        self.assertEqual(cleanup, [*ws.DOCKER, "rm", "--force", start[start.index("--name") + 1]])

    def test_no_host_fallback_or_raw_diagnostics(self):
        self.command.side_effect = FileNotFoundError("sensitive path")
        with self.assertRaises(ToolFailure) as error:
            self.workspace.run("print(42)")
        self.assertEqual(error.exception.code, "sandbox_unavailable")
        self.assertNotIn("sensitive", str(error.exception))
        self.launch.assert_not_called()

    def test_cache_size_limit_applies_before_installation(self):
        self.command.return_value = subprocess.CompletedProcess([], 0, b"sample==1\narchive", b"")
        with patch.object(ws, "_CACHE_LIMIT", 4), self.assertRaisesRegex(ToolFailure, "cache"):
            self.workspace.install(["sample"])
        self.assertEqual(self.workspace.wheels, {})
        self.launch.assert_not_called()
