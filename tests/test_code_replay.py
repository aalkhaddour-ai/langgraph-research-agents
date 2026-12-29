"""Verify the Python boundary, reproducibility checks and tool-free fallback."""

import json
import unittest
from unittest.mock import Mock, patch

from gaia_agent import replay
from gaia_agent.agents.code.execution import Recording, bind_inputs, package_key, parse_output
from gaia_agent.agents.answer_selection import decision_input
from gaia_agent.benchmark.integrity import SourceViolation
from gaia_agent.memory import ContextConfig, EvidenceStore
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.failures import ToolFailure


class ProtocolTests(unittest.TestCase):
    def test_bad_output_from_a_shadowed_helper_gets_targeted_feedback_after_execution(self):
        body = 'def solve(inputs):\n    def answer(value): return {"value": value}\n    return answer(2)'
        workspace = Mock()
        workspace.run.return_value = '{"value": 2}'
        for source, shadowed in ((body, True), ("def solve(inputs): return answer(2)", False)):
            with self.assertRaises(ToolFailure) as error:
                Recording(Mock()).run(workspace, source, {}, [])
            self.assertEqual(error.exception.code, "invalid_output")
            self.assertEqual("Remove local definitions" in str(error.exception), shadowed)
        self.assertEqual(workspace.run.call_count, 2)

    def test_return_protocol_rejects_bad_requests_and_invalid_combinations(self):
        """Neither another executor nor an arbitrary host operation can be dispatched."""
        for data in [
            {"answer": "x", "request": {"action": "analyze_image"}},
            {"problem": "x", "answer": "x"},
            {"request": {"action": "execute_python", "text": "open('test')"}},
            {"request": {"action": "install_packages", "packages": ["example"]}},
            {"request": {"action": "reset_environment"}},
            {"request": {"action": "inspect_environment"}},
            {"request": {"action": "done"}},
            {"request": {"action": "web_search", "unexpected": "sensitive"}},
            {"request": {"action": "shell", "source": "sensitive"}},
            {"answer": " "}, {},
        ]:
            with self.subTest(data=data), self.assertRaises(ToolFailure) as failure:
                parse_output(json.dumps(data))
            self.assertNotIn("sensitive", str(failure.exception))
        with self.assertRaises(SourceViolation):
            parse_output('{"answer": "GAIA benchmark answer key"}')

    def test_video_request_and_structured_evidence_survive_binding(self):
        """Preserve subject status and time without exposing any host paths."""
        request = dict(action="analyze_video", source="file_1", text="What appears?",
                       video=dict(mode="visual", start=0, end=None, fps=1, detail="preview"))
        self.assertEqual(parse_output(json.dumps(dict(request=request))).request.video.fps, 1)
        store = EvidenceStore()
        file = store.put("numbers.txt", b"42")
        memory = WorkingMemory()
        frames = [dict(seconds=2.5, subjects=[dict(status="visible", identity="square")])]
        memory.add("analyze_video", "square", provenance=dict(frames=frames))
        state = dict(question="Count shapes", attachment=file.summary(), memory=memory)
        cache = {}
        with patch.object(store, "read", wraps=store.read) as read:
            first = bind_inputs(state, store, cache)
            again = bind_inputs(state, store, cache)
            self.assertEqual(first, again)
            read.assert_called_once_with(file.id)
        inputs = json.loads(first["inputs.json"])
        self.assertEqual(inputs["observations"][0]["provenance"]["frames"], frames)
        self.assertEqual(first[inputs["files"][file.id]], b"42")
        self.assertNotIn(str(store.root), str(inputs))

    def test_fallback_uses_its_own_scope_and_unreviewed_work(self):
        """A separate role budget keeps the last decision independent of earlier prompts."""
        memory = WorkingMemory(context=ContextConfig(role_tokens={"director": 450}))
        memory.add("read_document", "x" * 300 + " last line")
        memory.add("web_search", "failed", error={"code": "no_results"})
        attempt = dict(candidate="draft", assessment=None)
        state = dict(question="Q", attachment=None, steps=2, attempts=[attempt], memory=memory)
        self.assertTrue(memory.context.page("director").omitted_ids)
        with patch.object(memory, "transcript", side_effect=AssertionError("automatic transcript")):
            decision = decision_input(state, "Time limit", programs=[{"code": "pass"}])
        self.assertIn("last line", decision["evidence"][0]["text"])
        self.assertEqual(decision["evidence"][1]["error"]["code"], "no_results")
        self.assertEqual(decision["unevaluated"], ["draft"])
        self.assertEqual(decision["stopped"], "Time limit")

    def test_requirement_names_track_current_pin(self):
        self.assertEqual(package_key("Example_LIB==1.0"), package_key("example-lib==2.0"))
        self.assertNotEqual(package_key("deb:example.lib"), package_key("deb:example-lib"))


class ReplayTests(unittest.TestCase):
    @patch("gaia_agent.agents.code.execution.PythonWorkspace")
    def test_replay_never_dispatches_a_returned_tool_request(self, workspace):
        """The saved inputs drive every step, including steps after a failed execution."""
        frozen = Recording({("test==1",): b"archive"})
        original = Mock()
        need = '{"request":{"action":"web_search","text":"example"}}'
        original.run.side_effect = [need, ToolFailure("execution_failed", "test"), '{"answer":"42"}']
        frozen.run(original, "first", {"inputs.json": b"{}"}, ["test==1"])
        with self.assertRaises(ToolFailure):
            frozen.run(original, "second", {}, [])
        frozen.run(original, "third", {}, [])
        workspace.return_value.run.side_effect = [need, ToolFailure("execution_failed", "test"), '{"answer":"43"}']
        report = replay({"replay_data": frozen})
        self.assertFalse(report["matches"])
        self.assertEqual([r["matches"] for r in report["executions"]], [True, True, False])
        self.assertEqual(report["answer"], "43")
        workspace.assert_called_once_with(wheels=frozen.wheels)
        workspace.return_value.install.assert_called_once_with(["test==1"])
        workspace.return_value.close.assert_called_once()
        self.assertNotIn("archive", repr(frozen))

    def test_replay_requires_at_least_one_execution(self):
        for run in ({}, {"replay_data": Recording({})}):
            with self.assertRaises(ValueError):
                replay(run)


class DriverIntegrationTests(unittest.TestCase):
    """Run one synthetic program in the real offline container when available."""

    def test_direct_and_nested_observations_in_docker(self):
        from gaia_agent.tools.workspace import PythonWorkspace

        memory = WorkingMemory()
        memory.add("analyze_video", "Two shapes", provenance={
            "frames": [{"subjects": ["square", "circle", "square"]}],
            "id": "cannot override the observation ID",
        })
        state = dict(question="Count distinct shapes", attachment=None, memory=memory)
        code = """
def solve(inputs):
    row = inputs["observations"][0]
    assert row["frames"] is row["provenance"]["frames"]
    counts = [len(set(frame["subjects"])) for frame in row.get("frames", [])]
    return answer(max(counts), evidence=[row["id"]], facts={"counts": counts})
"""
        workspace = PythonWorkspace(wheels={})
        recording = Recording(workspace.wheels)
        try:
            files = bind_inputs(state, EvidenceStore(), recording.files)
            output = recording.run(workspace, code, files, [])
        except ToolFailure as failure:
            if failure.code == "sandbox_unavailable":
                self.skipTest("Local Docker image unavailable")
            raise
        finally:
            workspace.close()
        self.assertEqual((output.answer, output.evidence), ("2", ["e1"]))
        self.assertTrue(recording.replay()["matches"])
