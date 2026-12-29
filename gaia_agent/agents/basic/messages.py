"""LangGraph node functions and the output check shared by both model calls."""

from langchain_core.messages import AIMessage


def completed(reply: AIMessage) -> AIMessage:
    """Reject partial model output before using it as evidence or scoring it."""
    status = reply.response_metadata.get("status")
    if status != "completed":
        raise ValueError(f"Model response was {status}.")
    return reply
