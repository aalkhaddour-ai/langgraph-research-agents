"""Generate inspectable workflow sources with the real builders and local dot."""

import json
from pathlib import Path

from gaia_agent.visualization.graphs import draw, render, workflows

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/diagrams"


def historical():
    """Load the historical nodes and edges as data, independent of older Git commits."""
    return json.loads((OUT / "historical.json").read_text(encoding="utf-8"))


# These are explicitly explanatory flows inside graph nodes. They do not
# masquerade as additional model calls or LangGraph nodes.
FLOWS = {
    "planning": ["question→planner→plan_ready→director", "attachment_metadata→planner",
                 "planner→context_required→director→inspection→planner", "capabilities→planner"],
    "evidence": ["source→loader→artifact→reader→recorder", "recorder→workflow_event→context_builder",
                 "recorder→observation→context_builder", "recorder→full_result", "context_builder→director"],
    "environment": ["workspace→inspect→install_if_needed→execute→receipts→cleanup", "inspect→execute"],
    "audit": ["code_writer→preflight→python_runner→program_reviewer→director",
              "preflight→repair→code_writer", "python_runner→repair", "program_reviewer→repair",
              "python_runner→need_input→tool_executor→updated_inputs→python_runner"],
    "verification": ["givens→answer_evaluator→local_checks→director", "observations→answer_evaluator",
                     "requirements→local_checks", "candidate→answer_evaluator", "director→repair",
                     "director→answer_assembler"],
    "decisions": ["proposal→review→answer_evaluator→director", "proposal→direct→director",
                  "proposal→final→tool_free_choice→director", "director→answer_assembler→formatter"],
    "video": ["media→local_scan→sample→batched_vision→per_frame_rows→align_labels→calculation→report",
              "per_frame_rows→report", "coverage→report", "uncertainty→report",
              "report→director→focused_request→sample", "director→proposal"],
    "image": ["image→visual_read→absolute_cells→build_state→native_readback→compare→solver",
              "compare→disputed_crop→absolute_cells"],
    "format": ["question→requested_form→formatter→validate→answer", "candidate→formatter",
               "computed_value→formatter", "validate→status"],
    "recovery": ["failure→classify→transient→bounded_retry→workflow_event→director",
                 "classify→blocked→director", "classify→quota→outage", "director→change_strategy"],
    "evaluation": ["questions→fresh_agent→predictions→seal→score→report", "attachments→fresh_agent",
                   "references→score", "predictions→cost_log"],
    "system": ["question→planner→director→code_writer→python_runner→program_reviewer→director",
               "director→tool_executor→working_memory→director", "director→answer_evaluator→director",
               "director→answer_assembler→formatter→answer"],
    "sum": ["source→select_amounts→calculate→replay→compare", "source→independent_read→compare",
            "compare→accept", "compare→recheck"],
    "classification": ["inventory→program→decisions→compare", "inventory→blind_audit→compare",
                       "compare→count_or_sort", "compare→recheck"],
    "ranked": ["input→build_state→solver→comparisons→margin→setup_check→strong",
               "margin→weak", "setup_check→weak"],
}


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    records = {}
    graphs = workflows()
    for name, compiled in graphs.items():
        data = draw(compiled, OUT / name)
        records[name] = dict(origin="compiled", nodes=data["nodes"], edges=data["edges"])
    snapshots = historical()
    for name, data in snapshots.items():
        if name in records or name in FLOWS or data["origin"] != "historical":
            raise ValueError(f"Unexpected historical diagram: {name}")
        records[name] = data
        for fmt in ("svg", "png"):
            (OUT / f"{name}.{fmt}").write_bytes(render(data, fmt))
    for name, paths in FLOWS.items():
        edges = []
        for path in paths:
            nodes = path.split("→")
            edges.extend((a, b, False, "") for a, b in zip(nodes, nodes[1:]))
        data = dict(nodes=list(dict.fromkeys(x for edge in edges for x in edge[:2])),
                    edges=list(dict.fromkeys(edges)))
        records[name] = dict(origin="explanatory", **data)
        for fmt in ("svg", "png"):
            (OUT / f"{name}.{fmt}").write_bytes(render(data, fmt))
    (OUT / "graphs.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"{len(graphs)} compiled workflows, {len(snapshots)} snapshots and {len(FLOWS)} explanatory flows")


if __name__ == "__main__":
    main()
