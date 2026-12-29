"""Use synthetic inputs to test discovery, execution and separation of the two reviews."""

import json
import os
import unittest
from unittest.mock import Mock, call, patch

from gaia_agent import CodeAgent, LLMAgent
from gaia_agent.agents.code.capabilities import bind_grid, discover, solver_inputs
from gaia_agent.agents.code.execution import Recording
from gaia_agent.agents.code.controller import CodeAgentController
from gaia_agent.agents.code.state import ExecutionAudit, GridProgram, Output, StateReader
from gaia_agent.agents.contracts import Assessment
from gaia_agent.tools.workspace import PythonWorkspace
from gaia_agent.agents.llm.controller import LLMAgentController
from gaia_agent.agents.planning import Method, Plan, SolverTools
from tests.planning_fixture import configured_recording
from gaia_agent.benchmark.course import Task
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.memory import EvidenceStore
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.toolbox import Toolbox

TASK = Task("costs", "Which route has the lowest cost?", "routes.png")
LOOKUP = dict(action="analyze_image", source=TASK.file_name, text="Read all route costs.", offset=0, video=None)
PLAN = dict(understanding=dict(domains=["Optimization"], goal=TASK.question, terms=[],
                               constraints=[], missing=["Costs"]),
            derivation="formal_solver", approach="inspect", objective="Compare routes.",
            difficulty="medium", actions=4, evidence_need="content", first_lookup=LOOKUP)
METHOD = dict(inputs="Route labels and costs", algorithm="Find minimum cost",
              validation="Compare with all other routes",
              capabilities=[dict(kind="module", name="json", package=None)])
PROGRAM = """def solve(inputs):
    import json
    row = inputs['observations'][0]
    table = json.loads(row['text'])['cells']
    costs = {name: int(cost) for name, cost in table}
    return answer(min(costs, key=costs.get), evidence=[row['id']], facts={'costs': costs})
"""

# The synthetic solver indexes by row first. The reader must invert that
# convention using the state itself, without seeing the builder or placement.
GRID = dict(rows_top_to_bottom=["2", "1"], columns_left_to_right=["B", "A"],
            centered_symbols=True, cells=[[None, "star"], ["circle", None]])
BUILDER = """def build_state(cells):
    return {(y, x): v for (x, y), v in cells.items()}

def solve_state(state):
    value = state["2", "A"]
    return value, {"result": value, "checks": {"size": len(state)}}
"""
READER = """def read_state(state):
    return {(x, y): v for (y, x), v in state.items()}
"""


class DiscoveryTests(unittest.TestCase):
    def test_independent_assessment_can_correct_a_direct_read_without_forcing_every_attachment_to_run(self):
        state = dict(question=TASK.question, attachment={"id": "sample"}, memory=WorkingMemory(),
                     attempts=[], steps=0)
        toolbox = Mock(disabled_features=frozenset())
        for requires_solver in (True, False):
            toolbox.models.structured.side_effect = [
                Method(**METHOD, requires_solver=requires_solver),
                SolverTools(executable=None, debian_package=None, import_name=None, distribution=None)]
            first = Plan(**dict(PLAN, derivation="direct"))
            result = configured_recording(first, state, toolbox)
            self.assertEqual(bool(result.get("method")), requires_solver)
            self.assertEqual(toolbox.models.structured.call_args_list[0].args[2], {"question": TASK.question})
            toolbox.models.structured.reset_mock()

    def test_missing_engine_or_malformed_import_gets_a_concrete_tool_check(self):
        state = dict(question=TASK.question, attachment={"id": "sample"}, memory=WorkingMemory(),
                     attempts=[], steps=0)
        tools = SolverTools(executable="optimizer", debian_package="native-suite",
                            import_name="adapter", distribution="python-adapter")
        for requested in ([], [dict(kind="module", name="python-adapter", package="python-adapter")]):
            toolbox = Mock(disabled_features=frozenset())
            toolbox.models.structured.side_effect = [Method(**dict(METHOD, capabilities=requested)), tools]
            result = configured_recording(Plan(**PLAN), state, toolbox)
            method = result["method"]
            self.assertEqual(method["solver_command"], "optimizer")
            self.assertEqual(method["capabilities"], [
                dict(kind="command", name="optimizer", package="native-suite"),
                dict(kind="module", name="adapter", package="python-adapter")])

    def test_a_replan_cannot_reuse_direct_approval_for_a_required_calculation(self):
        state = dict(memory=WorkingMemory(), plan=dict(method=METHOD),
                     attempts=[dict(candidate="blue", assessment=dict(sufficient=True), evidence_ids=[])])
        self.assertIsNone(LLMAgentController._prior_review(state, "blue"))
        state["attempts"][0]["method_required"] = True
        self.assertTrue(LLMAgentController._prior_review(state, "blue")["sufficient"])

    @patch.dict(os.environ, SPACE_ID="")
    @patch("gaia_agent.models.Models._parse")
    def test_both_agents_can_wait_for_a_dependent_input_before_compiling(self, parse):
        """A usable first observation may supply only a key into another record."""
        task = Task("bins", "How many spaces remain in the assigned bin?")
        goals = [
            dict(target="Assigned bin", depends_on=[], evidence="Assignment ID", method="Read slip"),
            dict(target="Free spaces", depends_on=[1], evidence="Matching inventory", method="Subtract"),
        ]
        code = """def solve(inputs):
    import json
    slip, inventory = inputs["observations"]
    capacity, used = json.loads(inventory["text"])[slip["text"]]
    return answer(capacity-used, evidence=[slip["id"], inventory["id"]], facts={"values":[capacity,used]})
"""
        for agent_class, bypass in ((LLMAgent, False), (CodeAgent, False), (LLMAgent, True), (CodeAgent, True)):
            store = EvidenceStore()
            slip = store.put("slip.txt", b"Z")
            inventory = store.put("stock.json", b'{"T":[60,15],"Z":[20,8]}')
            lookup = dict(action="read_file", source=slip.id, text="", video=None, offset=0)
            roles = []

            def reply(role, instructions, payload, schema, **options):
                roles.append(role)
                data = json.loads(payload)
                if role == "planner":
                    return schema(**dict(PLAN, first_lookup=lookup, subgoals=goals, defer_solver=True,
                                         objective="Read slip", understanding=dict(PLAN["understanding"],
                                         goal=task.question, missing=["Assignment", "Inventory"])))
                if role == "capability_planner":
                    return schema(**dict(METHOD, inputs="Slip and inventory", algorithm="Subtract used from capacity",
                                         validation="Match the bin ID"))
                if role == "solver_tools":
                    return schema(executable=None, debian_package=None, import_name=None, distribution=None)
                if role in ("director", "researcher", "code_writer"):
                    self.assertEqual(data["plan"]["subgoals"], [
                        dict(id="g1", target="Assigned bin", depends_on=[], success_criteria="Assignment ID"),
                        dict(id="g2", target="Free spaces", depends_on=["g1"], success_criteria="Matching inventory"),
                    ])
                    if role == "code_writer":
                        self.assertEqual(len(data["observations"]), 2)
                        return schema(objective="Calculate free spaces", packages=[], code=code)
                    if data.get("last_operation", {}).get("tool") == "execute_python":
                        self.assertEqual(data["last_operation"]["result"], "12")
                        return schema(**dict(lookup, action="evaluate", source="", text="12"))
                    if len(data["evidence"]) == 1:
                        return schema(**dict(lookup, source=inventory.id))
                    # The controller must prevent bypassing the required computation.
                    if bypass:
                        return schema(**dict(lookup, action="evaluate", source="", text="99"))
                    action = "execute_python" if role == "director" else "compute"
                    return schema(**dict(lookup, action=action, source="", text="Compute free spaces"))
                self.assertNotIn("subgoals", payload)
                if role == "program_reviewer":
                    return schema(blocker="none", detail="")
                self.assertEqual(role, "answer_evaluator")
                return schema(sufficient=True, supporting_evidence=[r["id"] for r in data["evidence"]],
                              confidence="high", support="20 - 8 = 12", concerns=[], gaps="", contradictions="")

            parse.side_effect = reply
            with self.subTest(agent=agent_class.__name__, bypass=bypass):
                result = agent_class(client=object(), answer_mode="review")(task, store=store, attachments=[slip.id, inventory.id])
                self.assertTrue(result.metadata["verified"])
                self.assertEqual(result.answer, "12")
                self.assertEqual(roles.count("code_writer"), 1)

    def test_evaluator_gets_current_program_without_stale_answers(self):
        memory = WorkingMemory()
        memory.add("read_file", "red 12, blue 9")
        for value in ("red", "blue"):
            proof = dict(answer=value, facts={"lowest": value}, inputs=["e1"], code="solve(inputs)",
                         audit=dict(approved=True), bound_inputs=dict(observations=[dict(id="e1", revision=1)]))
            memory.add("execute_python", value, provenance=dict(scope="computation", computation=proof))
        models, toolbox = Mock(), Mock(page=None)

        models.structured.return_value = Assessment(
            sufficient=True, supporting_evidence=["e1", "e3"], support="9 < 12",
            confidence="high", concerns=[], gaps="", contradictions="")
        controller = LLMAgentController(models, toolbox)
        state = dict(question=TASK.question, attachment=None, decision=Mock(text="blue"),
                     plan=dict(method=METHOD), attempts=[], memory=memory, steps=3)
        state.update(controller.answer_evaluator(state))
        snapshot = controller.snapshots[-1]
        self.assertEqual([row["id"] for row in snapshot["evidence"]], ["e1", "e3"])
        self.assertTrue(controller._verified(state, "blue"))
        self.assertEqual(len(memory.entries), 3)

    def test_blind_reader_sees_only_native_type_and_vocabulary(self):
        memory = WorkingMemory()
        memory.add("analyze_image", json.dumps(GRID))
        models = Mock()
        models.structured.side_effect = [
            GridProgram(objective="Find symbol", packages=[], code=BUILDER, state_type="dict"),
            StateReader(code=READER)]
        controller = CodeAgentController(models, Toolbox(memory.store, models, allow_code=True))
        self.addCleanup(controller.workspace.close)
        state = dict(question="Private task", attachment=None, plan=dict(method=dict(METHOD, capabilities=[])),
                     memory=memory, steps=1, attempts=[])
        result = controller.code_writer(state)
        self.assertEqual(result["outcome"], "run")
        role, _, interface, _ = models.structured.call_args.args
        self.assertEqual(role, "state_reader")
        self.assertEqual(interface, dict(state_type="dict", x_labels=["A", "B"], y_labels=["1", "2"],
                                         vocabulary=["circle", "star"]))
        self.assertIn("def read_state(state)", result["program"].code)
        models.structured.side_effect = [ExecutionAudit(blocker="none", detail="Finite search")]
        controller.program_reviewer(dict(state, **result, output=Output(answer="star"),
                                         bound_inputs=dict(observations=memory.context.rows("program_reviewer"))))
        payload = models.structured.call_args.args[2]
        self.assertEqual(payload["program"]["code"], BUILDER)
        self.assertEqual(payload["program"]["decoder"], READER)
        self.assertEqual(json.loads(payload["evidence"][0]["text"])["column_row_symbol"],
                         [["A", "2", "star"], ["B", "1", "circle"]])
        self.assertTrue(controller.programs[-1]["review"]["approved"])
        self.assertEqual(payload["result"]["answer"], "star")
        self.assertEqual(json.loads(memory.get("e1").text), GRID)

    def test_readback_rejects_reversed_coordinates_before_solving(self):
        memory = WorkingMemory()
        memory.add("analyze_image", json.dumps(GRID))
        rows = memory.view()
        rows.append(dict(rows[0], id="e2", partial=True))
        ref = solver_inputs(rows)
        self.assertEqual(ref, "e1")
        self.assertEqual(json.loads(rows[0]["text"])["vocabulary"], ["circle", "star"])
        self.assertNotIn("cells", json.loads(rows[0]["text"]))
        payload = json.dumps(dict(observations=memory.transcript())).encode()
        ws = PythonWorkspace()
        self.addCleanup(ws.close)
        def run(code=BUILDER, reader=READER):
            program = GridProgram(objective="Find symbol", packages=[], code=code, state_type="dict")
            source = bind_grid(program, ref, StateReader(code=reader)).code
            return Recording(ws.wheels).run(ws, source, {"inputs.json": payload}, [])

        output = run()
        self.assertEqual(output.answer, "star")
        self.assertEqual(output.facts["matched_cells"], 2)
        future = "from __future__ import annotations\n"
        self.assertEqual(run(future + BUILDER, future + READER).answer, "star")
        # If the check ran after the solver, these cases would raise.
        trap = BUILDER.replace('value = state["2", "A"]', 'raise AssertionError')
        echo = "def read_state(state): return state"
        for builder, error in ((trap, "coordinates"), (trap.replace(
                "{(y, x): v for (x, y), v in cells.items()}", "dict(cells)"), "raw input")):
            with self.subTest(error=error):
                output = run(builder, echo)
                self.assertFalse(output.answer)
                self.assertIn(error, output.problem)
        self.assertTrue(run(BUILDER.replace('"result": value', '"result": None')).problem)
        self.assertTrue(run(BUILDER.replace("return value,", "return None,")).problem)
        # A JSON object returned as a string carries the same evidence.
        initial = BUILDER.split("    return value,")[0]
        for facts in [{"result": "", "checks": {"size": 2}}, {"result": "star", "checks": True},
                      {"result": [], "checks": []}, {"result": "star", "checks": {"size": None}}]:
            self.assertTrue(run(initial + f"    return value, {facts!r}").problem)
        serialized = json.dumps({"result": 0, "checks": {"difference": 0}})
        output = run(initial + f"    return 0, {serialized!r}")
        self.assertEqual(output.answer, "0")
        self.assertEqual(output.facts["checks"], {"difference": 0})

    def test_missing_output_requests_revision_but_zero_is_valid(self):
        ws = PythonWorkspace()
        self.addCleanup(ws.close)
        files = {"inputs.json": b'{"observations":[]}'}
        for value in (None, "  ", 0):
            code = f"def solve(inputs): return answer({value!r})"
            out = Recording(ws.wheels).run(ws, code, files, [])
            self.assertEqual(out.answer, "0" if value == 0 else "")
            self.assertEqual(bool(out.problem), value != 0)

    def test_check_availability_after_install_and_reuse_results_on_revision(self):
        ws = Mock()
        ws.probe.side_effect = [
            {"commands": {"solver": None}}, {"commands": {"solver": "/site/bin/solver"}},
            {"modules": {"adapter": False}}, {"commands": {"missing": None}}, {"commands": {"missing": None}},
        ]
        ws.install.side_effect = [["deb:binary==1"], ToolFailure("install_failed", "Unavailable"), ["deb:extra==2"]]
        requests = [dict(kind="command", name="solver", package="binary"),
                    dict(kind="module", name="adapter", package="wrapper"),
                    dict(kind="command", name="missing", package="extra")]
        cache, setup = {}, []
        report = discover(ws, requests, cache, setup)
        self.assertEqual(report, discover(ws, requests, cache, setup))
        self.assertEqual(report[0]["path"], "/site/bin/solver")
        self.assertEqual(report[1]["error"], "install_failed")
        self.assertFalse(report[2]["available"])
        self.assertEqual(setup, [["deb:binary==1"], ["deb:extra==2"]])
        self.assertEqual(ws.install.call_count, 3)

    @patch("gaia_agent.agents.code.execution.PythonWorkspace")
    def test_replay_preserves_separate_download_groups(self, workspace):
        ws = workspace.return_value
        ws.run.return_value = json.dumps(dict(answer="x"))
        record = Recording({}, setup=[["deb:binary==1"], ["lib==2"]])
        for _ in range(2):
            record.run(ws, "source", {}, [])
        self.assertTrue(record.replay()["matches"])
        workspace.assert_called_once_with(wheels={})
        self.assertEqual(ws.install.call_args_list, [call(["deb:binary==1"]), call(["lib==2"])])

    @patch.dict(os.environ, SPACE_ID="")
    @patch("gaia_agent.tools.visual_state.read_state")
    @patch("gaia_agent.models.Models._parse")
    def test_both_agents_execute_then_audit_the_observed_result(self, parse, reader):
        """Use real Docker for generation-independent execution and offline replay."""
        store = EvidenceStore()
        image = store.put(TASK.file_name, b"example", mime="image/png")
        reader.return_value = json.dumps(dict(rows_top_to_bottom=["2", "1"], columns_left_to_right=["X", "Y"],
                                              cells=[["red", "12"], ["blue", "9"]]))

        for agent_class in (LLMAgent, CodeAgent):
            roles = []

            def reply(role, instructions, payload, schema, **options):
                roles.append(role)
                data = json.loads(payload)
                if role == "planner":
                    return schema(**PLAN)
                if role == "capability_planner":
                    self.assertEqual(data, {"question": TASK.question})
                    return schema(**METHOD)
                if role == "solver_tools":
                    return schema(executable=None, debian_package=None, import_name=None, distribution=None)
                if role in ("code_writer", "program_reviewer"):
                    self.assertTrue(data["capabilities"][0]["available"])
                    if role == "code_writer":
                        preview = json.loads(data["observations"][0]["text"])
                        self.assertEqual(preview["labels"], ["12", "9", "blue", "red"])
                        self.assertIsInstance(preview["cells"], str)
                        return schema(objective="Compare costs", packages=[], code=PROGRAM)
                    self.assertEqual(data["evidence"][0]["text"], reader.return_value)
                    self.assertEqual(data["program"]["code"], PROGRAM)
                    self.assertEqual(data["result"]["answer"], "blue")
                    self.assertNotIn("method", data)
                    return schema(blocker="none", detail="")
                if role in {"director", "researcher"}:
                    if data.get("last_operation", {}).get("tool") == "execute_python":
                        self.assertEqual(data["last_operation"]["result"], "blue")
                        return schema(action="evaluate", text="blue", source="", offset=0, video=None)
                    return schema(action="compute", text="Compare route costs", source="", offset=0, video=None)
                self.assertEqual(role, "answer_evaluator")
                self.assertNotIn("plan", data)
                self.assertNotIn("approved", payload)
                self.assertEqual(data["candidate"], "blue")
                calculation = data if "code" in data else data["evidence"][-1]["provenance"]["computation"]
                self.assertEqual(calculation["facts"]["costs"], {"red": 12, "blue": 9})
                self.assertEqual(calculation["code"], PROGRAM)
                return schema(sufficient=True, supporting_evidence=[r["id"] for r in data["evidence"]],
                              confidence="high", support="9 < 12", concerns=[], gaps="", contradictions="")

            parse.side_effect = reply
            with self.subTest(agent=agent_class.__name__):
                agent = agent_class(client=object(), answer_mode="review")
                result = agent(TASK, store=store, file_id=image.id)
                self.assertTrue(result.metadata["verified"])
                self.assertEqual(result.answer, "blue")
                decision = "director" if agent_class is LLMAgent else "researcher"
                self.assertEqual(roles, ["planner", "capability_planner", "solver_tools", decision, "code_writer",
                                         "program_reviewer", decision, "answer_evaluator"])
                self.assertTrue(agent.last_run["replay_data"].replay()["matches"])

    def test_selected_executable_must_be_invoked_and_the_check_replays(self):
        ws = PythonWorkspace()
        self.addCleanup(ws.close)
        recording = Recording(ws.wheels)
        path = ws.probe(commands=["sort"])["commands"]["sort"]
        self.assertTrue(path)
        files = {"inputs.json": json.dumps(dict(observations=[], question="z\na\n")).encode()}
        skip = "def solve(inputs): return answer(inputs['question'])"
        skipped = recording.run(ws, skip, files, [], solver=path)
        self.assertTrue(skipped.problem)
        self.assertFalse(skipped.answer)
        code = """def solve(inputs):
    import subprocess
    value = subprocess.check_output(['sort'], input=inputs['question'], text=True)
    return answer(value.strip(), facts={'lines': len(value.splitlines())})
"""
        output = recording.run(ws, code, files, [], solver=path)
        self.assertEqual(output.answer, "a\nz")
        self.assertEqual(output.facts["solver_launch_requested"], path)
        self.assertTrue(recording.replay()["matches"])
