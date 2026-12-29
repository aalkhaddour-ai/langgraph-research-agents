"""Graph wiring for the two-step page reader and the Basic agent assistant loop."""

from collections.abc import Callable

from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import tools_condition

from .page_reader import download
from .state import PageState


def build_page_graph(find_fact: Callable, retrieve: Callable = download):
    """Connect the same two steps for offline practice and live questions."""
    builder = StateGraph(PageState)
    builder.add_node("retrieve_webpage", retrieve)
    builder.add_node("find_fact", find_fact)
    builder.add_edge(START, "retrieve_webpage")
    builder.add_edge("retrieve_webpage", "find_fact")
    builder.add_edge("find_fact", END)
    return builder.compile()


def build_basic_agent_graph(assistant: Callable, read_pages: Callable):
    """Return isolated search or page findings to the assistant for the next turn."""
    builder = StateGraph(MessagesState)
    builder.add_node("assistant", assistant)
    builder.add_node("tools", read_pages)
    builder.add_edge(START, "assistant")
    builder.add_conditional_edges("assistant", tools_condition)
    builder.add_edge("tools", "assistant")
    return builder.compile()
