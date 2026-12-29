"""Bind task files to Python, validate the result and freeze the run for replay."""

import json
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from pydantic import ValidationError

from ...benchmark.integrity import check_search, check_source
from ...memory.records import audited_subgoal
from ...tools.capabilities import validate_evidence_request
from ...tools.failures import ToolFailure
from ...tools.workspace import PythonWorkspace, WheelCache
from .capabilities import COMMAND_CHECK
from .state import Output

# Append the protocol after the submitted code so error line numbers match the
# notebook. This entire string runs in Docker. The host only interprets JSON.
DRIVER = '''
import json as _json

def need(action, source="", text="", **options):
    return {"request": dict(action=action, source=source, text=text, **options)}

def answer(value, evidence=None, facts=None):
    if value is None or not str(value).strip():
        return revise("Computation returned no value. Let library errors propagate and check the result type.")
    return {"answer": str(value), "evidence": evidence or [], "facts": facts or {}}

def revise(problem, facts=None):
    return {"problem": problem, "facts": facts or {}}

def _run():
    # Keep raw observations out of the generated functions' module globals.
    with open("inputs.json", encoding="utf-8") as file:
        inputs = _json.load(file)
    for row in inputs["observations"]:
        for key, value in row["provenance"].items():
            row.setdefault(key, value)
    return solve(inputs)

print(_json.dumps(_run(), allow_nan=False, ensure_ascii=False))
'''


def package_key(requirement: str) -> str:
    """Only PyPI treats dashes, underscores and dots in distribution names as equivalent."""
    name = requirement.partition("==")[0]
    return name if name.startswith("deb:") else re.sub(r"[-_.]+", "-", name).lower()


MAX_INPUT_BYTES = 8 * 1024**2
MAX_INPUT_FILES = 16


def _manifest(inputs: dict) -> bytes:
    return json.dumps(inputs, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _goals(state):
    """An assignment can use shared inputs and the findings of its prerequisites."""
    target = state.get("program_assignment") or state.get("assignment")
    subgoal_id = getattr(target, "subgoal_id", None)
    if not subgoal_id:
        return None
    goals = (state.get("plan") or {}).get("subgoals", ())
    dependencies = {goal["id"]: goal.get("depends_on", ()) for goal in goals}
    relevant = {None}
    pending = [subgoal_id]
    while pending:
        goal = pending.pop()
        if goal not in relevant:
            relevant.add(goal)
            pending.extend(dependencies.get(goal, ()))
    return relevant


def _operation(state, goals):
    """Do not carry over the previous request when the assignment changes."""
    operation = state.get("operation")
    if operation and (goals is None or operation.subgoal_id in goals):
        return operation
    return None


def _eligible(state, goals, operation):
    """Select active findings for this assignment, plus the requested input on resumption."""
    memory = state["memory"]
    selected = state.get("observation_ids")
    if selected is not None and operation and not operation.failed:
        selected = set(selected).union(operation.observation_ids)
    candidates = memory.get_observations(selected, evidence_only=True)
    # An approved subtotal may support a dependent computation. A proposal
    # cannot prove itself, including when a later repair uses different code.
    target = state.get("program_assignment") or state.get("assignment")
    prerequisites = {goal["id"] for goal in (state.get("plan") or {}).get("subgoals", ())}
    if goals is not None:
        prerequisites.intersection_update(goals)
        prerequisites.discard(target.subgoal_id)
    elif getattr(target, "scope", "question") != "question":
        prerequisites.clear()
    ids = set()
    for item in candidates:
        if goals is not None and item.subgoal_id not in goals:
            continue
        if item.provenance.get("scope") == "computation" or item.provenance.get("computation"):
            if item.subgoal_id not in prerequisites or not audited_subgoal(item.provenance, item.subgoal_id):
                continue
        ids.add(item.id)
    return ids


def _program_input(row):
    """Keep the upstream calculation without nesting its entire original manifest."""
    provenance = row["provenance"]
    proof = provenance.get("computation")
    if not proof:
        return row
    calculation = {key: proof[key] for key in ("answer", "code", "facts", "inputs", "version") if key in proof}
    return dict(row, provenance=dict(scope="prerequisite", prerequisite=calculation))


def program_observation_ids(state) -> set[str]:
    """Select the active assignment's evidence before sizing each specialist's input."""
    goals = _goals(state)
    return _eligible(state, goals, _operation(state, goals))


def code_writer_rows(state, **filters):
    """Apply the same assignment boundary to the writer and the sandbox."""
    ids = program_observation_ids(state)
    return state["memory"].context.rows("code_writer", ids=ids, evidence_only=True, project_row=_program_input,
                                        **filters)


def _scope(state, goals, operation):
    memory = state["memory"]
    ids = _eligible(state, goals, operation)
    rows = memory.context.rows("code_writer", ids=ids, evidence_only=True, summarize=False,
                               project_row=_program_input)
    active = {row["id"] for row in rows}
    if operation and not operation.failed:
        active.update(ids.intersection(operation.observation_ids))
    return memory.get_observations(active, evidence_only=True), ids - active


def _input_refs(state, attachments, records, goals, operation):
    """A fresh need(acquire_resource, ...) takes precedence over previously omitted files."""
    memory = state["memory"]
    requested = []
    if operation and not operation.failed and operation.tool in {"acquire_resource", "read_file", "get_evidence"}:
        requested.extend(operation.artifact_ids)
    supplied = [item["id"] for item in attachments]
    acquired = [ref for event in memory.events if event.operation == "acquire_resource" and event.status == "success"
                if goals is None or event.subgoal_id in goals for ref in event.artifact_ids]
    observed = [ref for item in records for ref in item.files]
    return list(dict.fromkeys([*requested, *supplied, *acquired, *observed]))


def bind_inputs(state, store, cache) -> dict[str, bytes]:
    """Freeze exact authorized bytes, observation revisions and explicit omission handles.

    The manifest counts toward both the 16-file and 8 MiB limits. Never interpret a
    label as a host path. Files and evidence are selected again on every resumption.
    """
    attachment = state.get("attachment")
    attachments = state.get("attachments", [attachment] if attachment else [])
    goals = _goals(state)
    operation = _operation(state, goals)
    records, omitted = _scope(state, goals, operation)
    refs = _input_refs(state, attachments, records, goals, operation)
    inputs = dict(question=state["question"], attachment=attachment, attachments=attachments,
                  observations=[], files={}, omitted_files=refs.copy(), omitted_observations=sorted(omitted),
                  request_missing="Use need('acquire_resource', source=file_id), need('read_file', source=file_id, "
                                  "offset=byte_offset), or need('get_evidence', source=observation_id, offset=offset).")
    if operation:
        inputs["operation"] = dict(event_id=operation.event_id, tool=operation.tool, status=operation.status,
                                   files=operation.artifact_ids, observations=operation.observation_ids,
                                   failure=operation.failure)
        if not operation.failed and not operation.guidance and not operation.observation_ids:
            # A resumed solver may need the catalog or search matches. Receipts
            # never appear among the observation IDs that can support an answer.
            inputs["operation"]["text"] = operation.text
    for key in ("inventory", "execution", "plan"):
        if items := (state.get(key) or {}).get("selection_inputs"):
            inputs["selection_inputs"] = items
            break
    # Reserve the ID of every omitted record before attempting to fit its full body.
    inputs["omitted_observations"].extend(item.id for item in records)
    if len(_manifest(inputs)) > MAX_INPUT_BYTES:
        raise ToolFailure("size_limit", "Input references exceed the sandbox transfer limit.")
    observation_rows = []
    remaining = MAX_INPUT_BYTES - len(_manifest(inputs))
    for item in reversed(records):
        row = _program_input(state["memory"].context.row(item))
        encoded = len(_manifest(row)) + 1
        if encoded > remaining:
            continue
        remaining -= encoded
        inputs["omitted_observations"].remove(item.id)
        observation_rows.append(row)
    inputs["observations"] = list(reversed(observation_rows))

    files = {}
    transferred = 0
    for ref in refs:
        file = store.get(ref)
        if store.source_kind(ref) == "internal" or len(files) == MAX_INPUT_FILES - 1:
            continue
        origin = store.origin(ref)
        if origin.source and origin.source.startswith(("http:", "https:")):
            check_source(origin.source)
        suffix = PurePosixPath(file.name).suffix
        name = ref + (suffix if re.fullmatch(r"\.\w{1,15}", suffix) else "")
        inputs["files"][ref] = name
        inputs["omitted_files"].remove(ref)
        if transferred + file.size + len(_manifest(inputs)) > MAX_INPUT_BYTES:
            del inputs["files"][ref]
            inputs["omitted_files"].append(ref)
            continue
        if ref not in cache:
            cache[ref] = store.read(ref)
        files[name] = cache[ref]
        transferred += len(files[name])
    files["inputs.json"] = _manifest(inputs)
    if sum(map(len, files.values())) > MAX_INPUT_BYTES:
        raise ToolFailure("size_limit", "Input manifest and files exceed 8 MiB.")
    return files


def parse_output(text: str) -> Output:
    """Reject malformed or ambiguous output before dispatching any request."""
    check_search(text)
    try:
        result = Output.model_validate_json(text)
    except ValidationError as exc:
        # Pydantic diagnostics normally echo arbitrary program output. Only give
        # the code writer a known field name and the expected calling convention.
        field = exc.errors(include_input=False, include_context=False)[0]["loc"]
        hint = "Return one helper result with JSON facts. Do not print."
        if text.strip() == "null":
            hint = "solve returned None. Explicitly return the helper result on every branch."
        elif text.lstrip().startswith('"'):
            hint = "solve returned a plain string. Return the answer helper result with that value."
        elif field and field[0] in {"stage", "objective", "packages", "code"}:
            hint = "solve returned a program description. Return the computed result via the answer helper."
        elif field and field[0] == "facts":
            hint = "Return facts as a JSON object with named fields. Put lists inside a named field."
        elif field and field[0] == "evidence":
            hint = "Return evidence as a list of observation ID strings. Put supporting data in facts."
        elif field and field[0] == "answer":
            hint = "Return a nonempty answer string using the answer helper. Keep facts separate."
        elif field and field[0] == "request":
            hint = ("Invalid need arguments. Allowed keys are action, source, text, as_of, language, offset, "
                    "video. Nest video options under video, including start, end, fps and mode.")
        raise ToolFailure("invalid_output", hint) from None
    if sum(map(bool, (result.request, result.answer.strip(), result.problem.strip()))) != 1:
        raise ToolFailure("invalid_output", "Return exactly one of answer, need or revise.")
    if result.request:
        validate_evidence_request(result.request)
    return result


@dataclass(repr=False)
class Recording:
    """Private, in-memory replay data. Never include these bytes in model requests."""

    wheels: WheelCache
    steps: list[dict] = field(default_factory=list)
    files: dict[str, bytes] = field(default_factory=dict)

    setup: list[list[str]] = field(default_factory=list)
    reset_pending: bool = False

    def reset(self):
        """Forget unconsumed setup and replay the workspace boundary before the next run."""
        self.setup.clear()
        self.reset_pending = True

    @staticmethod
    def _execute(workspace, step):
        """Direct snippets print text. Reviewed solvers must return the host protocol."""
        text = workspace.run(step["code"], step["files"])
        if step.get("direct"):
            check_search(text)
            return text
        try:
            output = parse_output(text)
            if output.answer and output.evidence and "inputs.json" in step["files"]:
                inputs = json.loads(step["files"]["inputs.json"])
                bound = {row["id"] for row in inputs.get("observations", ())
                         if not row.get("failed") and not row.get("guidance") and not row.get("inactive_reason")}
                if not set(output.evidence) <= bound:
                    return Output(problem="Program cited unavailable evidence. Cite only supplied observation IDs. "
                                          "For a direct file read use [] and record the calculation in facts.")
            return output
        except ToolFailure as exc:
            # A local replacement can return a plausible but incompatible
            # dictionary. Diagnose it after execution, without guessing keys
            # or accepting a malformed result. Exclude our own driver code.
            source = step["code"].removesuffix(DRIVER)
            if exc.code == "invalid_output" and re.search(r"(?m)^[ \t]+def (answer|need|revise)\s*\(", source):
                raise ToolFailure("invalid_output", "Remove local definitions of answer, need and revise. "
                                  "Call the supplied helpers directly. " + str(exc)) from None
            raise

    def run(self, workspace, code, files, pins, *, solver=None, direct=False) -> Output | str:
        """Freeze each execution, including failed attempts which may write files."""
        if solver:
            code += COMMAND_CHECK.replace("SOLVER_PATH", json.dumps(solver))
        step = dict(code=code if direct else code + DRIVER, files=files.copy(), pins=list(pins))
        if not direct and "inputs.json" in files:
            inputs = json.loads(files["inputs.json"])
            step["bound_files"] = list(inputs.get("files", {}))
            step["observation_revisions"] = {row["id"]: row.get("revision", 1)
                                             for row in inputs.get("observations", [])}
        if direct:
            step["direct"] = True
        if self.reset_pending:
            step["reset"], self.reset_pending = True, False
        if self.setup:
            step["setup"], self.setup = self.setup, []
        self.steps.append(step)
        try:
            result = self._execute(workspace, step)
        except ValueError as exc:
            step["error"] = getattr(exc, "code", "invalid_input")
            raise
        if not direct and "inputs.json" in files:
            opened = getattr(workspace, "opened_inputs", None)
            if isinstance(opened, set):
                step["opened_files"] = [ref for ref, name in inputs.get("files", {}).items() if name in opened]
        step["result"] = {"stdout": result} if direct else result.model_dump(exclude_defaults=True)
        return result

    def available_files(self) -> list[str]:
        """Return the host-supplied file IDs from the latest execution."""
        inputs = self.steps[-1]["files"]["inputs.json"]
        return list(json.loads(inputs).get("files", {}))

    def replay(self) -> dict:
        """Use a fresh interpreter and the same inputs, skipping all live tools.

        Compare each returned value so random or time-dependent code can visibly
        diverge. The replay has no authority to issue new evidence requests.
        """
        if not self.steps:
            raise ValueError("No executed program to replay.")
        workspace = PythonWorkspace(wheels=self.wheels)
        results = []
        try:
            for step in self.steps:
                if step.get("reset"):
                    workspace.close()
                for group in step.get("setup", []):
                    workspace.install(group)
                if step["pins"]:
                    workspace.install(step["pins"])
                try:
                    output = self._execute(workspace, step)
                    result = {"stdout": output} if step.get("direct") else output.model_dump(exclude_defaults=True)
                    same = result == step.get("result")
                    if "opened_files" in step:
                        manifest = json.loads(step["files"]["inputs.json"])
                        opened = [ref for ref, name in manifest.get("files", {}).items() if name in workspace.opened_inputs]
                        same = same and opened == step["opened_files"]
                except ValueError as exc:
                    error = getattr(exc, "code", "invalid_input")
                    result = {"error": error}
                    same = step.get("error") == error
                results.append(dict(result=result, matches=same))
        finally:
            workspace.close()
        return dict(matches=all(r["matches"] for r in results), executions=results,
                    answer=results[-1]["result"].get("answer"))
