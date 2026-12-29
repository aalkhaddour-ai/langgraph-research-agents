"""Scoped Python input manifests, frozen execution and read visibility in Docker."""

import json
import unittest
from unittest.mock import Mock, patch

from gaia_agent.agents.code.execution import MAX_INPUT_BYTES, Recording, bind_inputs, code_writer_rows, parse_output
from gaia_agent.memory import ContextConfig, EvidenceStore, WorkingMemory, prepare_inputs
from gaia_agent.tools.contracts import Assignment
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.workspace import PythonWorkspace


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.store = EvidenceStore()
        self.memory = WorkingMemory(store=self.store)
        self.state = dict(question="Read inputs", attachment=None, memory=self.memory)

    def test_selects_current_revisions_excluding_failed_and_unrelated_approaches(self):
        first = self.memory.add("reader", "old", subgoal_id="a")
        replacement = self.memory.add("reader", "corrected", supersedes=first.id, subgoal_id="a")
        self.memory.add("reader", "other", subgoal_id="b")
        self.memory.add("reader", "error", failed=True)
        self.memory.add("execute_python", "prior guess", provenance={"scope": "computation"})
        self.state["assignment"] = Assignment(scope="subgoal", target="Other", subgoal_id="b")
        self.state["program_assignment"] = Assignment(scope="subgoal", target="Read", subgoal_id="a")
        self.assertEqual([row["id"] for row in code_writer_rows(self.state)], [replacement.id])
        with patch.object(self.memory, "transcript", side_effect=AssertionError("automatic transcript")):
            manifest = json.loads(bind_inputs(self.state, self.store, {})["inputs.json"])
        row, = manifest["observations"]
        self.assertEqual((row["id"], row["revision"], row["text"]), (replacement.id, 2, "corrected"))

    def test_audited_prerequisites_reach_writer_and_runner_without_self_proof(self):
        goals = [dict(id="subtotal", depends_on=[]), dict(id="tax", depends_on=["subtotal"]),
                 dict(id="total", depends_on=["tax"]), dict(id="unrelated", depends_on=[])]
        self.state["plan"] = dict(subgoals=goals)
        self.state["program_assignment"] = Assignment(scope="subgoal", target="Bill", subgoal_id="total")
        for goal, approved in (("subtotal", True), ("tax", True), ("total", True),
                               ("unrelated", True), ("retired", True), ("subtotal", False)):
            proof = dict(answer="11", code="solve(inputs)", facts=dict(quantity=11), inputs=[],
                         audit=dict(approved=approved), bound_inputs=dict(observations=[]))
            self.memory.recorder.record("execute_python", "11", subgoal_id=goal,
                                        provenance=dict(scope="computation", computation=proof))
        self.memory.add("execute_python", "previous answer", provenance=dict(scope="computation"))
        for rows in (code_writer_rows(self.state),
                     json.loads(bind_inputs(self.state, self.store, {})["inputs.json"])["observations"]):
            self.assertEqual([row["id"] for row in rows], ["e1", "e2"])
            self.assertEqual(rows[0]["provenance"]["prerequisite"]["facts"], {"quantity": 11})
            self.assertNotIn("bound_inputs", str(rows))
            self.assertNotIn("audit", str(rows))
        self.state["program_assignment"] = Assignment(scope="question", target="Read inputs")
        self.assertEqual([row["id"] for row in code_writer_rows(self.state)], ["e1", "e2", "e3", "e4"])
        self.assertTrue(self.memory.get_observation("e1").provenance["computation"]["audit"]["approved"])

    def test_invalidated_or_mismatched_computations_stay_out_of_prerequisites(self):
        self.state["plan"] = dict(subgoals=[dict(id="a", depends_on=[]), dict(id="b", depends_on=["a"])])
        self.state["program_assignment"] = Assignment(scope="subgoal", target="Read inputs", subgoal_id="b")
        self.memory.add("read_file", "2", subgoal_id="a")
        proof = dict(inputs=["e1"], audit=dict(approved=True))
        self.memory.add("execute_python", "4", subgoal_id="a", provenance=dict(scope="computation", computation=proof))
        self.memory.add("read_file", "3", subgoal_id="a", supersedes="e1")
        self.memory.add("execute_python", "6", subgoal_id="a", provenance=dict(
            scope="computation", assignment=dict(scope="question", target="Some other task"), computation=proof))
        self.assertEqual([row["id"] for row in code_writer_rows(self.state)], ["e3"])
        manifest = json.loads(bind_inputs(self.state, self.store, {})["inputs.json"])
        self.assertEqual([row["id"] for row in manifest["observations"]], ["e3"])

    def test_catalog_receipts_are_visible_on_resumption_but_not_citable(self):
        file = self.store.put("list.csv", "name,quantity")
        self.state["operation"] = self.memory.recorder.record("list_artifacts", json.dumps([file.summary()]))
        manifest = json.loads(bind_inputs(self.state, self.store, {})["inputs.json"])
        self.assertFalse(manifest["observations"])
        self.assertEqual(json.loads(manifest["operation"]["text"])[0]["id"], file.id)
        self.assertFalse(manifest["files"])

    def test_only_acquisitions_in_the_assignment_and_its_prerequisites_bind(self):
        file_ids = []
        for goal in ("a", "b", "c", "d", None):
            file = self.store.put(f"{goal}.csv", str(goal))
            operation = self.memory.recorder.record("acquire_resource", "OK", files=[file.id], subgoal_id=goal)
            if goal == "d":
                self.state["operation"] = operation
            file_ids.append(file.id)
        self.state["plan"] = dict(subgoals=[dict(id="a", depends_on=["b"]), dict(id="b", depends_on=["c"])])
        self.state["assignment"] = Assignment(scope="subgoal", target="Read", subgoal_id="a")
        manifest = json.loads(bind_inputs(self.state, self.store, {})["inputs.json"])
        self.assertEqual(list(manifest["files"]), [*file_ids[:3], file_ids[4]])
        self.assertNotIn(file_ids[3], str(manifest))

    def test_new_recalled_excerpt_is_visible_after_the_old_selection(self):
        self.memory.add("read_file", "nearby finding")
        prior = self.memory.add("read_document", "another source")
        self.state["observation_ids"] = ["e1"]
        self.state["operation"] = self.memory.recorder.record(
            "get_evidence", "another", provenance=dict(excerpt_of=prior.id, character_offset=0))
        manifest = json.loads(bind_inputs(self.state, self.store, {})["inputs.json"])
        self.assertEqual([row["id"] for row in manifest["observations"]], ["e1", "e3"])
        self.assertNotIn("text", manifest["operation"])

    def test_requested_omitted_file_takes_priority_and_limits_include_the_manifest(self):
        files = [self.store.put(f"item{i}.txt", str(i)) for i in range(17)]
        self.state["attachments"] = [file.summary() for file in files]
        bound = bind_inputs(self.state, self.store, {})
        manifest = json.loads(bound["inputs.json"])
        self.assertEqual(len(bound), 16)
        self.assertEqual(manifest["omitted_files"], [files[-2].id, files[-1].id])
        self.assertIn("need(", manifest["request_missing"])
        self.state["operation"] = self.memory.recorder.record("acquire_resource", "OK", files=[files[-1].id])
        bound = bind_inputs(self.state, self.store, {})
        self.assertEqual(len(bound), 16)
        self.assertIn(files[-1].id, json.loads(bound["inputs.json"])["files"])
        self.assertFalse(json.loads(bound["inputs.json"])["observations"])

    def test_input_bytes_are_limited_with_manifest_and_later_files_can_still_fit(self):
        large = self.store.put("big.bin", b"x" * (MAX_INPUT_BYTES - 2))
        small = self.store.put("small.bin", b"y")
        self.state["attachments"] = [large.summary(), small.summary()]
        bound = bind_inputs(self.state, self.store, {})
        manifest = json.loads(bound["inputs.json"])
        self.assertEqual(manifest["omitted_files"], [large.id])
        self.assertEqual(bound[manifest["files"][small.id]], b"y")
        self.assertLessEqual(sum(map(len, bound.values())), MAX_INPUT_BYTES)

    def test_partial_model_context_does_not_change_bound_raw_evidence(self):
        raw = "word " * 4800 + "end"
        self.memory = WorkingMemory(store=self.store, context=ContextConfig(default_tokens=800))
        row = self.memory.add("read_document", raw)
        self.state["memory"] = self.memory
        self.assertTrue(self.memory.context.rows("code_writer")[0]["partial"])
        bound = json.loads(bind_inputs(self.state, self.store, {})["inputs.json"])
        self.assertEqual(bound["observations"][0]["id"], row.id)
        self.assertEqual(bound["observations"][0]["text"], raw)

    def test_unauthorized_input_never_binds_even_when_byte_cache_contains_the_id(self):
        private = self.store.put("private", "other")
        authorized, _ = prepare_inputs(self.store)
        self.state["attachment"] = private.summary()
        with self.assertRaises(ValueError):
            bind_inputs(self.state, authorized, {private.id: b"other"})

    def test_undeclared_sandbox_request_arguments_cannot_expand_a_capability(self):
        request = dict(action="acquire_resource", source="file_x", text="unrelated")
        with self.assertRaises(ToolFailure):
            parse_output(json.dumps(dict(request=request)))

    def test_a_real_but_unbound_observation_cannot_support_a_program(self):
        old = self.memory.add("reader", "old")
        replacement = self.memory.add("reader", "new", supersedes=old.id)
        self.state["observation_ids"] = [replacement.id]
        ws = Mock()
        ws.run.return_value = '{"answer":"old","evidence":["e1"]}'
        recording = Recording({})
        files = bind_inputs(self.state, self.store, {})
        output = recording.run(ws, "synthetic", files, [])
        self.assertIn("unavailable evidence", output.problem)
        self.assertFalse(output.answer)

    def test_replay_preserves_versions_and_bytes_after_store_changes(self):
        file = self.store.put("note.txt", "original")
        self.state["attachment"] = file.summary()
        self.memory.add("reader", "one")
        recorded = Recording({})
        files = bind_inputs(self.state, self.store, recorded.files)
        ws = Mock()
        ws.run.return_value = '{"answer":"one","evidence":["e1"]}'
        recorded.run(ws, "synthetic", files, [])
        self.memory.add("reader", "different", supersedes="e1")
        self.store.put("other.txt", "unrelated")
        files.clear()
        with patch("gaia_agent.agents.code.execution.PythonWorkspace") as replay:
            replay.return_value.run.return_value = ws.run.return_value
            with patch.object(self.store, "read", side_effect=AssertionError("unexpected acquisition")):
                self.assertTrue(recorded.replay()["matches"])
        frozen = replay.return_value.run.call_args.args[1]
        self.assertEqual(recorded.steps[0]["observation_revisions"], {"e1": 1})
        self.assertEqual(recorded.steps[0]["bound_files"], [file.id])
        self.assertEqual(frozen[json.loads(frozen["inputs.json"])["files"][file.id]], b"original")

    def test_only_opened_files_are_reported_and_previous_host_files_disappear(self):
        a = self.store.put("first.csv", "id\none")
        b = self.store.put("second.csv", "id\ntwo")
        self.state["attachments"] = [a.summary(), b.summary()]
        workspace = PythonWorkspace(wheels={})
        self.addCleanup(workspace.close)
        recording = Recording(workspace.wheels)
        bound = bind_inputs(self.state, self.store, recording.files)
        code = """
def solve(inputs):
    first = inputs["attachments"][0]["id"]
    with open(inputs["files"][first]) as data:
        return answer(data.readlines()[1].strip())
"""
        try:
            result = recording.run(workspace, code, bound, [])
        except ToolFailure as failure:
            if failure.code == "sandbox_unavailable":
                self.skipTest("Local Docker image unavailable")
            raise
        self.assertEqual(result.answer, "one")
        self.assertEqual(recording.steps[0]["opened_files"], [a.id])
        self.assertEqual(workspace.run("import os; print(sorted(n for n in os.listdir() "
                                       "if n.startswith('file_') or n == 'inputs.json'))"), "[]")
        self.assertTrue(recording.replay()["matches"])
