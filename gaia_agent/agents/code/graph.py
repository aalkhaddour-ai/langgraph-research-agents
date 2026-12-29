"""Standalone and delegated graphs share a writer, isolated runner and program audit."""

from langgraph.graph import END, START, StateGraph

from ..answer_selection import DEFAULT_ANSWER_MODE
from ..formatting import formatter
from .state import CodeAgentState


def build_code_agent_graph(controller, *, delegate=False, answer_mode=DEFAULT_ANSWER_MODE, resume=False, persistent=False):
    """A delegate has no path to a parent-level review, fallback or submission."""
    graph = StateGraph(CodeAgentState)
    graph.add_node("director", controller.next_step)
    graph.add_node("code_writer", controller.code_writer)
    graph.add_node("python_runner", controller.python_runner)
    graph.add_node("program_reviewer", controller.program_reviewer)
    specialists = ["code_writer", "python_runner", "program_reviewer"]
    if delegate:
        routes = {"return": END}
        first = "code_writer"
    else:
        graph.add_node("planner", controller.planner)
        graph.add_node("researcher", controller.researcher)
        graph.add_node("tool_executor", controller.tool_executor)
        specialists.extend(["planner", "researcher", "tool_executor"])
        if answer_mode == "review":
            graph.add_node("answer_evaluator", controller.answer_evaluator)
            specialists.append("answer_evaluator")
        graph.add_node("answer_assembler", controller.answer_assembler)
        graph.add_node("formatter", formatter)
        graph.add_edge("answer_assembler", "formatter")
        graph.add_edge("formatter", END)
        routes = {"answer_assembler": "answer_assembler"}
        first = "planner"
    graph.add_edge(START, "director" if resume else first)
    for name in specialists:
        graph.add_edge(name, "director")
        routes[name] = name
    if persistent:
        routes["window"] = END
    graph.add_conditional_edges("director", lambda state: "window" if state.get("continue_window") else state["route"],
                                routes)
    return graph.compile()
