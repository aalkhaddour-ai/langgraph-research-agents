"""Inspect real LangGraph builders without instantiating models or invoking tools."""

import json
from pathlib import Path
import subprocess

from ..agents.basic.graph import build_basic_agent_graph, build_page_graph
from ..agents.code.graph import build_code_agent_graph
from ..agents.llm.graph import build_llm_agent_graph
from ..agents.research.graph import WebResearch


def _disabled(state):
    raise RuntimeError("Visualization nodes have no execution authority.")


class _Nodes:
    """Supply callables only. All edges and node names come from the production builders."""

    def __getattr__(self, _name):
        return _disabled


def workflows():
    """Return compiled display graphs, including the three final-decision variants."""
    controller = _Nodes()
    graphs = {"basic": build_basic_agent_graph(_disabled, _disabled), "page": build_page_graph(_disabled, _disabled),
              "web": WebResearch(None, None, "").graph, "delegate": build_code_agent_graph(controller, delegate=True)}
    for mode in ("review", "direct", "final"):
        graphs["llm-" + mode] = build_llm_agent_graph(controller, answer_mode=mode)
        graphs["code-" + mode] = build_code_agent_graph(controller, answer_mode=mode)
    return graphs


def topology(compiled):
    """Retain conditional flags and branch labels, even for edges returning to a parent."""
    graph = compiled.get_graph()
    return dict(nodes=list(graph.nodes),
                edges=[(e.source, e.target, e.conditional, e.data or "") for e in graph.edges],
                mermaid=graph.draw_mermaid())


def _style(key):
    if key.startswith("__"):
        return "#e9edf4", "#46566f", "#c5cfdb"
    if key in ("control", "assistant", "director"):
        return "#172f49", "#ffffff", "#172f49"
    if key in ("program_reviewer", "answer_evaluator", "answer_assembler",
               "reviewer", "evaluator", "coverage", "formatter", "finalizer", "final_answer", "submit"):
        return "#fdf1da", "#79400c", "#e7b565"
    if key in ("python_runner", "tool_executor", "code_delegate",
               "tools", "acquire", "execute", "read", "discover", "solver", "retrieve_webpage"):
        return "#dbf4ea", "#095847", "#74bfa8"
    return "#edf0ff", "#2d3989", "#a5ace5"


def render(data, fmt="svg"):
    """Render the same topology with local Graphviz. No remote Mermaid or CDN request."""
    if fmt not in ("svg", "png"):
        raise ValueError("Choose svg or png")
    quote = json.dumps
    direction = "TB" if len(data["nodes"]) > 8 else "LR"
    body = [f'digraph flow {{ rankdir={direction}; graph [bgcolor="transparent", pad=".2", '
            'ranksep=".46", nodesep=".23", splines=spline];',
            'node [shape=box,style="filled,rounded",fontname="DejaVu Sans",fontsize=12,margin="0.14,0.10"];',
            'edge [color="#75849e",arrowsize=.62,penwidth=1.2,fontname="DejaVu Sans",fontsize=10];']
    reachable = {"__start__"} if "__start__" in data["nodes"] else set(data["nodes"])
    for _ in data["nodes"]:
        reachable.update(b for a, b, _, _ in data["edges"] if a in reachable)
    for name in data["nodes"]:
        if name not in reachable:
            continue  # Some delegate builders register nodes that cannot be entered.
        bg, ink, border = _style(name)
        label = name.strip("_").replace("_", " ")
        body.append(f'{quote(name)} [label={quote(label)},id={quote("node-"+name)},'
                    f'color="{border}",fillcolor="{bg}",fontcolor="{ink}"];')
    for a, b, conditional, label in data["edges"]:
        if a in reachable:
            style = "dashed" if conditional else "solid"
            body.append(f'{quote(a)} -> {quote(b)} [style={style},label={quote(str(label))}];')
    dot = "\n".join([*body, "}"])
    raw = subprocess.run(["dot", "-T" + fmt], input=dot.encode(), capture_output=True, check=True).stdout
    if fmt == "png":
        return raw
    # Strip the generator's external document type for a self-contained SVG.
    return raw[raw.index(b"<svg "):]


def draw(compiled, stem: Path):
    """Write LangGraph Mermaid source plus two locally rendered, portable views."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    data = topology(compiled)
    stem.with_suffix(".mmd").write_text(data["mermaid"].rstrip() + "\n")
    for fmt in ("svg", "png"):
        stem.with_suffix("." + fmt).write_bytes(render(data, fmt))
    return data
