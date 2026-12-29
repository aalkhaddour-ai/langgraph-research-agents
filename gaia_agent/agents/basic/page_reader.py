"""Retrieve one page, extract evidence, and pass findings back to the main graph."""

from collections.abc import Callable

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.graph import MessagesState

from ...benchmark.integrity import check_search
from ...benchmark.search import checked_citations
from .state import PageState
from ...tools.retrieval import retrieve
from ...tools.webpage import retrieve_webpage
from ...tracing.graph import visible_steps
from .messages import completed

MAX_LOOKUPS_PER_TURN = 3


def download(state: PageState) -> dict:
    """Run the Python tool first. A failed download stops before the paid reader."""
    args = {"url": state["url"], "query": state["query"]}
    return {"text": retrieve("retrieve_webpage", lambda: retrieve_webpage.invoke(args))}


def find_fact(state: PageState, *, reader: Runnable, trace: bool = False) -> dict:
    """Send only this query, source and page text to the model that has no tools."""
    check_search(state["text"], [state["url"]])
    if trace:
        print(f"Route → retrieve_webpage → find_fact ({len(state['text'])} characters)", flush=True)
    prompt = HumanMessage(content=[
        {"type": "input_text", "text": f"Query: {state['query']}\nSource: {state['url']}"},
        {"type": "input_text", "text": f"Webpage text:\n{state['text']}"},
    ])
    reply = completed(reader.invoke([prompt]))
    checked_citations(reply.text, reply.content if isinstance(reply.content, list) else [])
    if trace:
        for line in visible_steps(reply):
            print(line, flush=True)
    return {"fact": reply.text.strip() or "NOT_FOUND"}


def read_pages(
    state: MessagesState, *, ask_page: Callable[[str, str], str], web_search: BaseTool
) -> dict:
    """Dispatch each tool call and return one matching, screened result."""
    results = []
    for index, call in enumerate(state["messages"][-1].tool_calls):
        args = call["args"]
        source = None
        try:
            # Each lookup can cost a model call. Still acknowledge every tool ID.
            if index >= MAX_LOOKUPS_PER_TURN:
                raise ValueError("Lookup limit reached for this turn.")
            if call["name"] == web_search.name:
                if set(args) != {"query"} or not isinstance(args["query"], str):
                    raise ValueError("Expected one search query.")
                results.append(web_search.invoke(call))
                continue
            if (
                call["name"] != retrieve_webpage.name
                or set(args) != {"url", "query"}
                or not all(isinstance(value, str) for value in args.values())
            ):
                raise ValueError("Expected retrieve_webpage with a URL and query.")
            fact = ask_page(args["url"], args["query"])
            if fact != "NOT_FOUND":
                source = args["url"]
            text = f"Source: {args['url']}\nFinding: {fact}"
            status = "success"
        except ValueError as exc:
            # A rejected search contributes no findings or links to the conversation.
            text, status = f"Lookup failed: {exc}", "error"

        # The source artifact is for the local results table. Only text goes to the model.
        results.append(ToolMessage(
            content=text, tool_call_id=call["id"], name=call["name"],
            status=status, artifact=source,
        ))
    return {"messages": results}
