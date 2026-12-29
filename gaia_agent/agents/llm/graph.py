"""The director coordinates model-directed work and every submission mode."""

from langgraph.graph import END, START, StateGraph

from ..answer_selection import DEFAULT_ANSWER_MODE
from ..formatting import formatter
from .state import LLMAgentState


def build_llm_agent_graph(controller, *, answer_mode=DEFAULT_ANSWER_MODE, resume=False, persistent=False):
    """Every specialist returns to the director, including the independent evaluator."""
    graph = StateGraph(LLMAgentState)
    graph.add_node("planner", controller.planner)
    graph.add_node("director", controller.next_step)
    graph.add_node("tool_executor", controller.tool_executor)
    graph.add_node("delegated_researcher", controller.delegated_researcher)
    graph.add_node("code_delegate", controller.code_delegate)
    graph.add_node("answer_assembler", controller.answer_assembler)
    graph.add_node("formatter", formatter)
    graph.add_edge(START, "director" if resume else "planner")
    specialists = ["planner", "tool_executor", "delegated_researcher", "code_delegate"]
    if answer_mode == "review":
        graph.add_node("answer_evaluator", controller.answer_evaluator)
        specialists.append("answer_evaluator")
    for name in specialists:
        graph.add_edge(name, "director")
    routes = {name: name for name in [*specialists, "director", "answer_assembler"]}
    if persistent:
        routes["window"] = END
    graph.add_conditional_edges("director", lambda state: "window" if state.get("continue_window") else state["route"],
                                routes)
    graph.add_edge("answer_assembler", "formatter")
    graph.add_edge("formatter", END)
    return graph.compile()
