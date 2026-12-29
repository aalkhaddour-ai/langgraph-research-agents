"""Resolve a planner's requests inside the same disposable workspace as solve()."""

import json
import re
from textwrap import indent

from openai import APITimeoutError

from ...models import BudgetExhausted
from ...tools.failures import ToolFailure
from ...tools.visual_state import positions, recheck_cell
from .state import Output, Program


def discover(workspace, requests, cache, setup):
    """Probe first, then provision missing tools individually and probe again.

    One unavailable optional binding must not hide a working executable. Remember
    failures for this workspace and retain each successful install as its own
    replay step, since each archive can include several transitive dependencies.
    """
    report = []
    for request in requests:
        kind, name, package = (request[key] for key in ("kind", "name", "package"))
        key = kind, name, package
        if key not in cache:
            item = dict(kind=kind, name=name, available=False)
            group = kind + "s"

            def probe():
                return workspace.probe(**{group: [name]})[group][name]

            try:
                found = probe()
                if not found and package:
                    requirement = "deb:" + package.removeprefix("deb:") if kind == "command" else package
                    pins = workspace.install([requirement])
                    setup.append(pins)
                    item["installed"] = pins
                    found = probe()
                item["available"] = bool(found)
                if found and kind == "command":
                    item["path"] = found
            except ToolFailure as failure:
                item["error"] = failure.code
            cache[key] = item
        report.append(cache[key])
    return report


def solver_inputs(observations) -> str | None:
    """Show the code writer a grid's vocabulary without disclosing its arrangement.

    Every value stays available to the executing program and both reviewers.
    A reusable mapping from labels to solver inputs must work for any placement.
    Other observations retain their original format.
    """
    superseded = {row.get("provenance", {}).get("rechecked_grid") for row in observations}
    for row in observations:
        if row["id"] in superseded:
            row["text"] = "Superseded by a targeted cell recheck."
    images = [row for row in observations if row["tool"] == "analyze_image" and row["id"] not in superseded
              and not row["failed"] and not row["partial"]]
    for row in images:
        try:
            data = json.loads(row["text"])
            labels = {value for cells in data["cells"] for value in cells if value is not None}
            if len(images) == 1 and data.get("centered_symbols") and labels:
                row["text"] = json.dumps(dict(x_labels=sorted(data["columns_left_to_right"]),
                                              y_labels=sorted(data["rows_top_to_bottom"]),
                                              vocabulary=sorted(labels)))
                return row["id"]
            row["text"] = json.dumps(dict(rows_top_to_bottom=data["rows_top_to_bottom"],
                                          columns_left_to_right=data["columns_left_to_right"],
                                          cells="2D list of these strings or null", labels=sorted(labels)))
        except (KeyError, TypeError, ValueError):
            # Replanning may retain a free-form or non-grid image observation.
            continue


def review_grid(rows, ref):
    """Show the reviewer the same absolute positions as build_state."""
    row = next(item for item in rows if item["id"] == ref)
    grid = json.loads(row["text"])
    row["text"] = json.dumps(dict(column_row_symbol=positions(grid), uncertainties=grid.get("uncertainties", [])))


def reconcile_grid(toolbox, memory, ref, result):
    """Resolve a local discrepancy once per grid without accepting a mismatched state."""
    coord = result.facts.get("disputed_cell")
    if not result.problem or not isinstance(coord, list) or len(coord) != 2:
        return result
    observation = memory.get(ref)
    if not observation.files or observation.provenance.get("rechecked_grid"):
        return result
    try:
        file = toolbox.store.get(observation.files[0])
        grid = json.loads(observation.text)
        changed = recheck_cell(toolbox.store, file, toolbox.models, grid, coord)
    except (ValueError, OSError, BudgetExhausted, APITimeoutError):
        return Output(problem="Could not confirm the disputed cell. Verify the input and coordinate mappings.",
                      facts=result.facts)
    # Keep the original reading in the trace and give the rechecked copy
    # its own ID. No candidate can use it without running the solver again.
    checked = memory.recorder.record(
        "analyze_image", json.dumps(grid, ensure_ascii=False, separators=(",", ":")),
        files=observation.files, urls=observation.urls, supersedes=ref,
        provenance=dict(observation.provenance, rechecked_grid=ref, cell=coord),
    )
    note = "Updated the observation." if changed else "Confirmed the observation. Repair the native mapping."
    return Output(problem=f"{note} Rebuild the state using {checked.id}.", facts=result.facts)


# Run only in Docker. Bind the actual printed coordinates here, then let a
# separately generated decoder inspect the native state before any search.
GRID_DRIVER = '''

def solve(inputs):
    import json
    row = next(item for item in inputs["observations"] if item["id"] == OBSERVATION_ID)
    grid = json.loads(row["text"])
    xs, ys = grid["columns_left_to_right"], grid["rows_top_to_bottom"]
    cells = {(x, y): v for y, line in zip(ys, grid["cells"], strict=True)
             for x, v in zip(xs, line, strict=True) if v is not None}
    build_state, solve_state = _solver_functions()
    supplied = dict(sorted(cells.items()))
    state = build_state(supplied)
    if state is None or state is supplied or (isinstance(state, dict) and state == cells):
        return revise("Build the native solver state. Do not return or copy the raw input mapping.")
    supplied.clear()
    readback = _state_reader()(state)
    if type(readback) is not dict or readback != cells:
        disputed = {}
        if type(readback) is dict:
            differences = [k for k in cells.keys() | readback.keys() if cells.get(k) != readback.get(k)]
            if len(differences) == 1 and differences[0] in {(x, y) for x in xs for y in ys}:
                disputed["disputed_cell"] = list(differences[0])
        return revise("Independent readback changed coordinates or labels. Check both native mappings.", disputed)
    decoded = sorted([x, y, v] for (x, y), v in readback.items())
    value, facts = solve_state(state)
    # Some bindings serialize reports. Parse one JSON object, never code.
    if isinstance(facts, str):
        try:
            facts = json.loads(facts)
        except ValueError:
            return revise("Return the facts dictionary directly, without serialization.")
    if not isinstance(facts, dict):
        return revise("Return (formatted_answer, facts) with a Python dict as the second item.")
    result, checks = facts.get("result"), facts.get("checks")
    if not isinstance(result, (str, int, float)) or not str(result).strip():
        return revise("Include the native result as text or a number under facts['result'].")
    def has_data(item):
        if isinstance(item, dict):
            return any(map(has_data, item.values()))
        if isinstance(item, list):
            return any(map(has_data, item))
        return item is not None and bool(str(item).strip())
    if not isinstance(checks, (dict, list)) or not has_data(checks):
        return revise("Include actual validation data in a dict or list under facts['checks'].")
    return answer(value, evidence=[row["id"]], facts=dict(facts, matched_cells=len(cells), state_cells=decoded))
'''


def bind_grid(program, ref, reader):
    """Keep generated imports and helpers local to each implementation.

    The evaluator, interpreter and replay all receive the same combined source.
    Local scopes separate the two implementations. Docker provides isolation.
    """
    # A future directive is legal only at module scope. Hoist this optional
    # directive once, even if both generated snippets requested it.
    future = "from __future__ import annotations"

    def body(source):
        return indent(source.lstrip().removeprefix(future + "\n"), "    ")

    code = (future + "\n\ndef _solver_functions():\n" + body(program.code)
            + "\n    return build_state, solve_state\n\ndef _state_reader():\n"
            + body(reader.code) + "\n    return read_state\n"
            + GRID_DRIVER.replace("OBSERVATION_ID", json.dumps(ref)))
    return Program(objective=program.objective, packages=program.packages, code=code,
                   response_to_review=program.response_to_review)


def solver_path(method, report):
    """Require only a planner-selected solver confirmed inside this workspace."""
    # The workspace already runs Python. It needs no nested interpreter launch.
    if re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", method.get("solver_command") or ""):
        return None
    return next((tool["path"] for tool in report if tool.get("path")
                 and tool["name"] == method.get("solver_command")), None)


# Observe only the selected executable in the task interpreter. A launch
# attempt is a debugging signal, never proof that the result is correct.
COMMAND_CHECK = '''

_user_solve = solve

def solve(inputs):
    import shutil, sys
    requested = []
    def observe(event, args):
        if event == "subprocess.Popen" and shutil.which(str(args[0])) == SOLVER_PATH:
            requested.append(True)
    sys.addaudithook(observe)
    result = _user_solve(inputs)
    if isinstance(result, dict) and "answer" in result:
        if not requested:
            return revise("Use the selected executable through its Python API or subprocess. No launch observed.")
        result.setdefault("facts", {})["solver_launch_requested"] = SOLVER_PATH
    return result
'''
