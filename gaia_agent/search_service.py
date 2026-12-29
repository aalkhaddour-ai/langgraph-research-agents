"""Per-run discovery orchestration. Providers receive only screened public queries."""

from openai import APIConnectionError, APIError

from . import config
from .benchmark import live_search
from .benchmark.integrity import SourceViolation, check_query
from .budget import BudgetExhausted, search_accounting
from .config import brave_key
from .tools.failures import ToolUnavailable
from .tools.retrieval import model_quota_code


def _credentials(provider):
    """Use only the selected index. Hosted and public requests need no index key."""
    return {"brave_key": brave_key()} if provider == "brave" else config.search_credentials(provider)


class SearchService:
    """Bind policy and a fresh cache to the question's existing resources."""

    def __init__(self, models, *, fallback=True, matched=False):
        self.models = models
        self.fallback = fallback
        self.matched = matched
        self.cache = {}
        self.batches = {}

    def search_batch(self, queries: list[str]):
        """Reuse only successful, screened queries. Preserve request order and partial failures."""
        provider = config.search_provider(self.models.search_provider)
        keys = [(provider, query) for query in queries]
        fresh = list(dict.fromkeys(key for key in keys if key not in self.batches))
        results = {}
        if fresh:
            with search_accounting(self.models.budget):
                try:
                    rows = self._batch([query for _, query in fresh])
                finally:
                    self._check_quota()
            for key, row in zip(fresh, rows, strict=True):
                results[key] = row
                if isinstance(row, list) and row:
                    self.batches[key] = tuple(row)
        return [list(self.batches[key]) if key in self.batches else results[key] for key in keys]

    def _check_quota(self):
        if self.matched and any(e.get("outcome") == "search_quota" for e in self.models.search_events):
            raise ToolUnavailable("web_search", "search_quota")

    def search(self, query: str, *, technical=False):
        key = (config.search_provider(self.models.search_provider), query.strip(), technical)
        if key not in self.cache:
            with search_accounting(self.models.budget):
                try:
                    result = self._search(query, technical=technical)
                finally:
                    self._check_quota()
            if result[1] and self.models.search_events and self.models.search_events[-1]["outcome"] == "ok":
                self.cache[key] = result
            return result
        return self.cache[key]

    def _batch(self, queries: list[str]):
        """Parallelize plain HTTP searches. Hosted tool calls share a serial model budget."""
        from .tools.failures import ToolFailure
        from .tools.retrieval import retrieve

        provider = config.search_provider(self.models.search_provider)
        if provider in ("public", "brave", "tavily"):
            return live_search.search_batch(queries, question=self.models.search_question, events=self.models.search_events,
                                            models=self.models, **_credentials(provider))
        results = []
        for query in queries:
            if not self.models.available(reserve=5):
                results.append(ToolFailure("budget", "Reserved calls for reading and review."))
                continue
            try:
                # The hosted API gives citation order, not an engine relevance score.
                before = len(self.models.search_events)
                query = live_search.validate_query(query, self.models.search_question)
                self.models._citation_titles.clear()
                text, urls = retrieve("web_search", lambda: self.search(query), models=self.models)
                events = self.models.search_events[before:]
                engine = events[-1]["provider"] if events else "openai"
                results.append(live_search.citation_hits(query, text, urls, engine, self.models._citation_titles))
            except (SourceViolation, ToolUnavailable, ToolFailure) as exc:
                if model_quota_code(exc):
                    raise
                results.append(exc)
            except ValueError:
                # A refusal or malformed hosted result should not erase other queries.
                results.append(ToolFailure("invalid_response", "No usable response for this query."))
        return results

    def _search(self, query: str, *, technical=False) -> tuple[str, list[str]]:
        """Auto honors an explicit index scope, then uses hosted search with Brave backup.

        Never route a refusal, a blocked source, an invalid request or an
        authentication failure to a second provider. Keep the original result
        or error if the backup isn't configured. Brave uses no model call.
        """
        if not query.strip():
            raise ValueError("Provide a search query.")
        check_query(query)
        provider = config.search_provider(self.models.search_provider)
        if self.models.final_used or not self.models.time_left():
            raise BudgetExhausted
        if provider == "openai" or provider == "auto" and not self.fallback:
            return self._openai_search(query, technical)
        if provider == "auto":
            if not technical:
                indexed = live_search.publisher_index(query, question=self.models.search_question, events=self.models.search_events)
                if indexed:
                    return indexed
            try:
                primary = self._openai_search(query, technical)
            except APIError as error:
                status = getattr(error, "status_code", None)
                if not (isinstance(error, APIConnectionError) or status in (408, 429)
                        or status is not None and 500 <= status < 600):
                    raise
                if not self.models.time_left() or not (key := brave_key(required=False)):
                    raise
            else:
                if primary[1] or not self.models.time_left() or not (key := brave_key(required=False)):
                    return primary
        else:
            return live_search.search(query, technical=technical, question=self.models.search_question,
                                      events=self.models.search_events, **_credentials(provider))
        return live_search.search(query, technical=technical, question=self.models.search_question,
                                  brave_key=key, events=self.models.search_events)

    def _openai_search(self, query: str, technical: bool) -> tuple[str, list[str]]:
        """Keep hosted diagnostics even if the backup supplies the final links."""
        event = dict(provider="openai", status=None, outcome="invalid_response", kept=0)
        try:
            text, links = self.models._hosted_search(query, technical, event)
            outcome = "ok" if links else "empty"
            if event.get("incomplete_actions"):
                outcome = "partial" if links else "incomplete"
            event.update(status=200, outcome=outcome, kept=len(links))
            return text, links
        except SourceViolation:
            event.update(status=200, outcome="source_blocked")
            raise
        except ToolUnavailable as error:
            event["outcome"] = "model_quota" if model_quota_code(error) else "model_error"
            raise
        except APIError as error:
            event.update(status=getattr(error, "status_code", None), outcome="model_error")
            if quota := model_quota_code(error):
                event["outcome"] = "model_quota"
                raise ToolUnavailable("web_search", quota) from None
            raise
        finally:
            self.models.search_events.append(event)
