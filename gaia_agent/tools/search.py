"""Expose the configured search service as a screened tool for the basic graph."""

from langchain_core.tools import tool
from openai import OpenAI

from ..benchmark.integrity import check_query, check_search
from ..models import BudgetExhausted, Models
from .retrieval import retrieve


def _findings(research, need: str, trace: bool) -> tuple[str, list[str]]:
    """Keep the reader's observations tied to their sources and flag unverified leads."""
    check_query(need)
    try:
        result = research.run(need, trace=trace)
    except BudgetExhausted:
        # A recoverable tool reply lets the assistant finish with existing evidence.
        # Service outages still propagate and stop the attempt.
        raise ValueError("Web research budget exhausted. Use the evidence already collected.") from None
    sections = [result.summary]
    read = [page.url for page in result.pages]
    sections.extend(f"Source: {page.url}\nFinding: {page.text}" for page in result.pages)
    links = list(dict.fromkeys([*read, *result.links]))
    leads = [url for url in links if url not in read]
    if leads:
        sections.append("Other leads (unverified):\n" + "\n".join(leads))
    text = "\n\n".join(sections)
    check_search(text, links)
    return text, links


def search_tool(client: OpenAI, model: str, native_reasoning: bool, *, search_provider=None,
                context=None, trace=False):
    """Bind the client once. Only the graph can supply the current research session."""

    @tool(response_format="content_and_artifact")
    def web_search(query: str) -> tuple[str, list[str]]:
        """Describe the missing fact and constraints. Get findings and public source URLs."""
        if context is not None and (session := context()) is not None:
            return _findings(session(), query, trace)

        # A standalone lookup has no task, shared budget or history.
        # Allow one initial lookup and two transport retries, plus the reserved slot.
        models = Models(client, model, {}, native_reasoning, max_calls=4, timeout=120)
        models.search_provider = search_provider
        finding, links = retrieve("web_search", lambda: models.search(query), models=models)
        if links:
            finding += "\nSources:\n" + "\n".join(links)
        return finding, links

    return web_search
