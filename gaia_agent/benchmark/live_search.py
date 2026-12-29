"""Stateless, model-independent search shared by the agents and matched runs.

Send keywords to the selected provider. Return short leads
only. The normal reader still has to open a source to establish a claim.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
from functools import partial
from threading import Lock
from types import SimpleNamespace
from urllib.parse import parse_qs, quote, quote_plus, unquote, unquote_plus, urlsplit

from bs4 import BeautifulSoup
from defusedxml.ElementTree import ParseError, fromstring
from pydantic import SecretStr

from .integrity import SourceViolation, _decode, check_query, check_search, check_source
from .search_hits import Hit, fuse
from ..budget import admit_search
from ..tools import search_providers
from ..tools.failures import ToolFailure, ToolUnavailable
from ..tools.retrieval import retrieve
from ..tools.webpage import _public_link, download

_SITE = re.compile(r"(?i)(?:^|\s)site:((?:[a-z0-9-]+\.)+[a-z]{2,})(/\S*)?(?=\s|$)")
_WIKI_HOSTS = {"wikipedia.org", "en.wikipedia.org"}
_QUOTED_PHRASE = re.compile(
    r"""(?<!\w)(?:"[^"]+"|“[^”]+”|«[^»]+»|'(?:[^']|'(?=\w))+'|‘(?:[^’]|’(?=\w))+’)(?!\w)"""
)
_CREDENTIAL = re.compile(r"\b(?:sk-|hf_|bearer\s+|(?:api[_-]?key|access_token|password|token)\s*=)", re.I)
# Preserve ordinary keywords like "author name field". An all-caps name template
# or a marked slot usually denotes an input the researcher has yet to find.
_NAME_SLOT = re.compile(r"\b[A-Z]{2,}[ _]+(?:NAME|SURNAME)\b")
_MARKED_SLOT = re.compile(
    r"[<{\[]\s*(?:[^\W_]+[ _-]+){0,3}(?:name|title|author|artist|person|publisher|"
    r"organization|place|city|date|year|id|identifier|placeholder)\s*[>}\]]", re.I
)


def _get(url, *, timeout=7):
    """Bound downloads and apply the same redirect and address checks as readers."""
    return download(url, limit=250_000, timeout=timeout, before_send=admit_search)[0]


def _duckduckgo(query):
    page = BeautifulSoup(_get("https://lite.duckduckgo.com/lite/?q=" + quote_plus(query)), "html.parser")
    links = page.select("a.result-link[href]")
    if not links and "no results" not in page.get_text(" ", strip=True).lower():
        raise ToolFailure("invalid_response", "Unrecognized search page.", http_status=200)
    for link in links:
        url = link["href"]
        if url.startswith(("//duckduckgo.com/l/?", "https://duckduckgo.com/l/?")):
            url = parse_qs(urlsplit(url).query).get("uddg", [""])[0]
        # A missing excerpt must never acquire the following result's text.
        following = link.find_next(class_=["result-snippet", "result-link"])
        excerpt = following.get_text() if following and "result-snippet" in following["class"] else ""
        yield link.get_text(), url, excerpt


def _bing(query):
    feed = fromstring(_get("https://www.bing.com/search?format=rss&q=" + quote_plus(query)))
    if feed.find("channel") is None:
        raise ToolFailure("invalid_response", "Unrecognized search feed.", http_status=200)
    for item in feed.findall("channel/item"):
        yield item.findtext("title", ""), item.findtext("link", ""), item.findtext("description", "")


def _terms(query):
    """Preserve explicit namespaces, including Wikipedia: and Help:."""
    return re.sub(r"(?i)\b(?:english\s+)?wikipedia\b(?!:)", "", _SITE.sub("", query)).strip()


def in_scope(query: str, url: str) -> bool:
    """Check site selectors locally even when an index accepts only a domain filter."""
    scopes = _SITE.findall(query)
    if not scopes:
        return True
    parts = urlsplit(url)
    host, path = parts.hostname or "", unquote(parts.path)
    for site, prefix in scopes:
        site, prefix = site.lower(), unquote(prefix)
        if host == site or host.endswith("." + site):
            if not prefix or path == prefix or path.startswith(prefix.rstrip("/") + "/"):
                return True
    return False


def _mediawiki_terms(query):
    """Translate a model-specified wiki path to the publisher's title prefix operator.

    The prefix must be last. See https://www.mediawiki.org/wiki/Help:CirrusSearch#prefix:
    Domain-only selectors and the root article directory need no prefix.
    """
    terms = _terms(query)
    scopes = _SITE.findall(query)
    if len(scopes) == 1 and scopes[0][1].startswith("/wiki/"):
        title = unquote(scopes[0][1][len("/wiki/"):]).replace("_", " ")
        if title:
            return f"{terms} prefix:{title}".strip()
    return terms


def _mediawiki(query):
    """The Action API can search project and help pages as well as articles."""
    base = "https://en.wikipedia.org"
    if terms := _mediawiki_terms(query):
        # The download deadline includes the shared Wikipedia pacing delay.
        rows = json.loads(_get(base + "/w/api.php?action=query&format=json&list=search"
                               "&srnamespace=0%7C4%7C12&srlimit=5&srsearch=" + quote_plus(terms), timeout=15))
        for item in rows["query"]["search"]:
            snippet = BeautifulSoup(item.get("snippet") or "", "html.parser").get_text()
            yield item["title"], base + "/wiki/" + quote(item["title"].replace(" ", "_")), snippet


def _wikipedia(query):
    base = "https://en.wikipedia.org"
    terms = _terms(query)
    if terms:
        rows = json.loads(_get(base + "/w/rest.php/v1/search/page?q=" + quote_plus(terms) + "&limit=5",
                               timeout=15))
        for item in rows["pages"]:
            snippet = BeautifulSoup(item.get("excerpt") or "", "html.parser").get_text()
            yield item["title"], base + "/wiki/" + quote(item["key"]), snippet


def _words(text: str) -> str:
    """Recognize a copied task even after re-spacing, quoting or URL encoding."""
    return " ".join(re.findall(r"[^\W_]+", unquote_plus(text).casefold()))


def _outside_titles(query: str, question: str) -> str:
    """Exclude complete caller-quoted phrases from punctuation and all-caps heuristics only."""
    titles = {match[0][1:-1].casefold() for match in _QUOTED_PHRASE.finditer(question)
              if "://" not in match[0] and "=" not in match[0] and _words(match[0])}
    return _QUOTED_PHRASE.sub(lambda match: " " if match[0][1:-1].casefold() in titles else match[0], query)


def publisher_index(query: str, *, question: str, events: list[dict]):
    """Try a first-party index only for an explicit site or namespace selector.

    The tool request supplies the scope. A mention in the question or an
    unscoped keyword search cannot select a publisher. A clean miss or an
    outage leaves general search available. Never forward a blocked request.
    """
    sites = {host.lower() for host, _ in _SITE.findall(query)}
    namespace = query.strip().lower().startswith(("wikipedia:", "help:"))
    if sites - _WIKI_HOSTS or not (sites or namespace) or not _mediawiki_terms(query):
        return None
    try:
        return search(query, question=question, events=events, index_only=True)
    except ToolFailure as exc:
        if exc.code == "invalid_query":
            raise
        return None


def validate_query(query: str, question: str = "") -> str:
    """Keep the original question local and reject copied tasks before a lookup."""
    check_query(query)
    query = " ".join(query.split())
    decoded_query = _decode(query)
    decoded_question = " ".join(_decode(question).split())
    task = _words(decoded_question)
    # Never remove quoted text from the task-copy, credential or integrity checks.
    if (not query or len(query) > 220 or len(query.split()) > 24
            or task and task in _words(decoded_query)
            or _CREDENTIAL.search(decoded_query) or _MARKED_SLOT.search(decoded_query)):
        raise ToolFailure("invalid_query", "Use short public keywords without task text, credentials or placeholders.")
    terms, filters = _SITE.subn(" ", decoded_query)
    if filters and not re.search(r"\w", re.sub(r"(?<!\S)(?:and|or|not)(?!\S)", "", terms)):
        raise ToolFailure("invalid_query", "Add a search term alongside the site filter.")
    if "?" in decoded_query or _NAME_SLOT.search(query):
        keywords = _outside_titles(query, decoded_question)
        if "?" in _decode(keywords) or _NAME_SLOT.search(keywords):
            raise ToolFailure("invalid_query", "Use known keywords and exact quoted titles, without placeholders.")
    return query


def _denial(event) -> str | None:
    """A rejected key or an exhausted search plan stops further requests to that provider."""
    if event["outcome"] in ("search_auth", "search_quota"):
        return event["outcome"]
    return "search_auth" if event["status"] in (401, 403) else None


class _Access:
    """Share denials only within the current question, including sibling queries."""

    def __init__(self, events):
        self.denied = {e["provider"]: code for e in events or () if (code := _denial(e))}
        self.lock = Lock()
        # A paid request can return a new quota window or reject a key.
        # Wait for it before issuing another request to the same subscription.
        self.paid = Lock()

    def allowed(self, provider):
        with self.lock:
            if provider not in self.denied:
                return True
            if provider in ("brave", "tavily"):
                raise ToolFailure(self.denied[provider],
                                  f"{provider.title()} Search unavailable for this run. Try a direct source.")
            return False


def _collect(provider, name, query, hits, urls):
    """Screen the raw hit before truncating it or discarding a URL fragment."""
    start = len(urls)
    status, outcome, blocked, problem = 200, "empty", False, None
    seen = set()
    try:
        for rank, (title, url, excerpt) in enumerate(provider(query), 1):
            outcome = "filtered"
            try:
                check_source(url)
                check_search(title + "\n" + excerpt)
            except SourceViolation:
                blocked = True
                continue
            url = url.partition("#")[0]
            if url in seen or not _public_link(url):
                continue
            if not in_scope(query, url):
                continue
            headline = " ".join(title.split())[:110]
            if headline:
                seen.add(url)
                urls.add(url)
                hits.append(Hit(headline, url, " ".join(excerpt.split())[:230], name, rank))
            if len(urls) == 4:
                break
        if seen:
            outcome = "ok"
    except SourceViolation:
        raise
    except ToolFailure as exc:
        status, outcome, problem = exc.http_status, exc.code, exc
        if status == 202:
            outcome = "incomplete"  # Accepted, but no completed result page was returned.
    except OSError:
        status, outcome = None, "network_error"
    except (ValueError, ParseError, KeyError, TypeError, AttributeError, RecursionError):
        outcome = "invalid_response"
    event = dict(provider=name, status=status, outcome=outcome, kept=len(urls) - start)
    return event, blocked, problem


def search_hits(query: str, *, technical=False, question: str = "", brave_key: SecretStr | None = None,
                events: list[dict] | None = None, fallback: bool = False,
                index_only: bool = False, _access=None, tavily_key: SecretStr | None = None) -> list[Hit]:
    """Return original per-provider positions for up to four distinct documents.

    Diagnostics contain no keywords, snippets or URLs. In matched auto runs
    spend a Brave request only if no public index produces a usable link and
    no source guard fired.
    """
    query = validate_query(query, question)
    access = _access or _Access(events)

    sites = {host.lower() for host, _ in _SITE.findall(query)}
    providers = [("duckduckgo", _duckduckgo), ("bing", _bing)]
    if index_only:
        providers = [("mediawiki", _mediawiki)]
    elif not technical and _mediawiki_terms(query) and (not sites or sites & _WIKI_HOSTS):
        if "wikipedia" in query.lower() or query.lower().startswith("help:"):
            # Article-only hits can otherwise fill the result limit before
            # the index that understands project and help namespaces is tried.
            providers[:0] = [("mediawiki", _mediawiki), ("wikipedia", _wikipedia)]
        else:
            providers.append(("wikipedia", _wikipedia))
    if tavily_key is not None:
        if brave_key is not None:
            raise ValueError("Select one paid search provider.")
        if not fallback:
            providers.clear()
        providers.append(("tavily", lambda q: search_providers.indexed_hits(q, tavily_key, provider="tavily")))
    if brave_key is not None:
        if not fallback:
            providers.clear()
        providers.append(("brave", lambda q: search_providers.indexed_hits(q, brave_key, provider="brave")))

    hits, urls, attempts, delays = [], set(), [], []
    blocked = False
    for name, provider in providers:
        if name in ("brave", "tavily") and (hits or blocked):
            break
        with access.paid if name in ("brave", "tavily") else nullcontext():
            if not access.allowed(name):
                continue
            event, unsafe, problem = _collect(provider, name, query, hits, urls)
            if code := _denial(event):
                with access.lock:
                    access.denied[name] = code
        if problem and problem.code == "search_allowance":
            if hits:
                break
            raise problem
        blocked |= unsafe
        attempts.append(event)
        if events is not None:
            events.append(event)
        if name in ("brave", "tavily") and problem:
            raise problem
        if problem and problem.retry_after is not None:
            delays.append(problem.retry_after)
        # A lone result is a weak lead. Try another index, preserving order.
        if len(urls) >= 2:
            break

    if not hits:
        if blocked:
            raise SourceViolation()
        summary = ", ".join(f"{e['provider']} {e['status'] or '-'} {e['outcome']}" for e in attempts)
        failed = sum(e["outcome"] not in ("empty", "filtered") for e in attempts)
        if failed == len(attempts):
            # One provider denying access is harmless if another succeeds. A
            # complete denial needs intervention, never a loop of identical calls.
            if all(e["status"] in (401, 403) for e in attempts):
                raise ToolFailure("service_denied", "Search providers denied access.")
            code = "rate_limited" if all(e["outcome"] == "rate_limited" for e in attempts) else "network_error"
            # Retry once a provider can serve the query. Each endpoint still
            # enforces its own cooldown even when another service is ready.
            raise ToolFailure(code, f"Search providers unavailable ({summary}).", retryable=True,
                              retry_after=min(delays, default=None))
        if failed:
            raise ToolFailure("search_incomplete", f"Partial search, no usable leads ({summary}). Try a direct source.")
        raise ToolFailure("not_found", f"No usable leads ({summary}). Change keywords or source.")
    check_search("\n".join(f"{h.title}\n{h.url}\n{h.excerpt}" for h in hits), urls)
    return hits


def search(query: str, *, technical=False, **options) -> tuple[str, list[str]]:
    """Legacy single-query tool. Show one snippet per document in retrieval order."""
    results = {}
    for hit in search_hits(query, technical=technical, **options):
        results.setdefault(hit.url, f"{hit.title}\n{hit.url}\n{hit.excerpt}")
    label = "Technical leads only" if technical else "Search snippets only"
    text = label + "\n" + "\n\n".join(results.values())
    return text, list(results)


def citation_hits(query, text, urls, provider, titles) -> list[Hit]:
    """Use citation order and labeled text when the hosted API exposes no index score.

    Auto mode may return a publisher's title/URL/excerpt lines instead. Apply
    the same public URL and site checks to either format before the ranker.
    """
    lines = text.splitlines()
    hits = []
    for rank, raw in enumerate(urls[:6], 1):
        url = raw.partition("#")[0]
        if not _public_link(url) or not in_scope(query, url):
            continue
        title = titles.get(raw) or unquote(urlsplit(url).path.split("/")[-1]).replace("_", " ")
        excerpt = ""
        for i, line in enumerate(lines):
            if raw in line:
                if provider != "openai" and line == raw and 0 < i < len(lines) - 1:
                    title, excerpt = lines[i - 1], lines[i + 1]
                else:
                    excerpt = line.replace(raw, "").strip()
                break
        check_search(title + "\n" + excerpt, [raw])
        hits.append(Hit(title[:110] or url, url, excerpt[:230], provider, rank))
    return hits


def search_batch(queries: list[str], *, events: list[dict] | None = None, models=None,
                 **options) -> list[list[Hit] | Exception]:
    """Search independent keyword lists with bounded concurrency, without model calls.

    The parent's HTTP deadline is a context variable, so each worker needs its
    own context copy. Keep per-query failures separate from usable results and
    merge diagnostics in input order. With a model budget, retry interrupted
    reads individually so a transient failure never replays successful peers.
    """
    access = _Access(events)
    logs = [[] for _ in queries]
    retries = [[] for _ in queries]

    def one(index, query):
        lookup = partial(search_hits, query, events=logs[index], _access=access, **options)
        try:
            if models is None:
                return lookup()
            budget = SimpleNamespace(deadline=models.deadline, reserve_seconds=models.reserve_seconds,
                                     available=models.available, tool_retries=retries[index])
            return retrieve("web_search", lookup, models=budget)
        except (SourceViolation, ToolFailure, ToolUnavailable) as error:
            return error

    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(copy_context().run, one, i, q) for i, q in enumerate(queries)]
    if events is not None:
        events.extend(event for log in logs for event in log)
    if models is not None:
        models.tool_retries.extend(row for log in retries for row in log)
    return [job.result() for job in jobs]
