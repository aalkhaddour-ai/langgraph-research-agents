"""The main assistant sees the task, previous messages and concise tool results."""

from langchain_core.runnables import Runnable
from langgraph.graph import MessagesState

from ...benchmark.search import checked_citations
from .messages import completed


def assistant(state: MessagesState, *, model: Runnable) -> dict:
    """Append one response. LangGraph routes its tool calls or ends on a final reply."""
    reply = completed(model.invoke(state["messages"]))
    # Reject the entire turn before the graph can act on a tainted search result.
    checked_citations(reply.text, reply.content if isinstance(reply.content, list) else [])
    return {"messages": [reply]}
