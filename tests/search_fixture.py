"""Use the real provider adapter with one scripted lookup in graph tests."""

from unittest.mock import patch

from gaia_agent.agents.research import Page, Result, WebResearch
from gaia_agent.memory import LoadResult
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.retrieval import retrieve


def single_lookup(*, page_text=None):
    """Replace only the research subgraph, preserving screening, retries and fallback."""
    def run(self, need, *, plan=None, trace=False):
        text, links = retrieve("web_search", lambda: self.models.search(need),
                               models=self.models, trace=trace)
        if not links:
            raise ToolFailure("no_results", "No sources found.")
        pages = []
        if page_text is not None:
            # A snippet alone cannot supply review evidence. Store a separate synthetic page.
            url, = links
            file = self.store.acquire(url, lambda: LoadResult(data=page_text.encode()), name="page.txt", mime="text/plain")
            pages.append(Page(url, page_text, file.id))
        return Result(summary=text, pages=pages, links=links)

    # This fixture spends one request. It has no ranking, reading or coverage stages.
    # The controller still protects the calls required for review and submission.
    return patch.multiple(WebResearch, run=run, start_reserve=0)
