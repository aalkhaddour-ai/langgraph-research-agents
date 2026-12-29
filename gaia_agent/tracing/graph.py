"""Show LangGraph's visible steps while keeping the final answer separate."""

from collections.abc import Iterator

from langchain_core.messages import AIMessage, ToolMessage


def visible_steps(message: AIMessage | ToolMessage) -> Iterator[str]:
    """Select public summaries and tool activity. Never print the raw model payload."""
    if isinstance(message, ToolMessage):
        yield f"Tool result → {message.name} returned {message.text}"
        return

    # A Responses message may contain several blocks, or just a plain text answer.
    blocks = message.content if isinstance(message.content, list) else []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "reasoning":
            for item in block.get("summary") or []:
                if item.get("type") == "summary_text" and item.get("text"):
                    yield f"Reasoning summary → {item['text']}"
        elif block.get("type") == "web_search_call":
            # Hosted searches run inside the model call, outside the page graph.
            action = block.get("action") or {}
            target = action.get("query") or ", ".join(action.get("queries") or [])
            target = target or action.get("url") or block.get("status", "")
            yield f"Web · {action.get('type', 'search')} → {target}"

    for call in message.tool_calls:
        yield f"Tool call → {call['name']} {call['args']}"


def run_graph(
    graph, initial: dict, *, trace: bool = False, expect_summary: bool = False
) -> list:
    """Keep the conversation for source attribution, optionally tracing each new turn."""
    config = {"recursion_limit": 8}
    if not trace:
        return graph.invoke(initial, config=config)["messages"]

    # Only new messages arrive with each update, so steps are printed once.
    messages = list(initial["messages"])
    saw_summary = False
    for update in graph.stream(initial, config=config, stream_mode="updates"):
        for node, change in update.items():
            for message in change["messages"]:
                messages.append(message)
                for line in visible_steps(message):
                    saw_summary |= line.startswith("Reasoning summary")
                    print(line, flush=True)
                if node == "assistant":
                    route = "tools" if message.tool_calls else "END"
                    print(f"Route → assistant → {route}", flush=True)

    if not isinstance(messages[-1], AIMessage):
        raise ValueError("The graph ended without an assistant response.")
    if expect_summary and not saw_summary:
        print("Reasoning summary → The main assistant returned no summary.", flush=True)
    return messages
