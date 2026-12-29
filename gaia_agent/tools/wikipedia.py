"""Read a dated Wikipedia revision using its own wikitext and an immutable permalink."""

import json
import re
from datetime import date, datetime, timezone
from urllib.parse import quote, unquote, urlencode, urlsplit

from ..benchmark.integrity import check_query, check_search, check_source
from ..memory import Artifact, EvidenceStore, LoadResult
from . import webpage
from .failures import ToolFailure

MAX_REVISION_BYTES = 2_000_000  # The JSON API has a separate bound from HTML downloads.


def _article(source: str) -> tuple[str, str]:
    """Accept a named Wikipedia page, never an arbitrary API endpoint or history query."""
    check_source(source)
    url = urlsplit(source)
    host = url.netloc.lower()
    title = unquote(url.path.removeprefix("/wiki/")).replace("_", " ").strip()
    if (url.scheme != "https" or not re.fullmatch(r"[a-z][a-z0-9-]{1,24}\.wikipedia\.org", host)
            or not url.path.startswith("/wiki/") or url.query not in ("", "utm_source=openai")
            or not title.isprintable()
            or not 1 <= len(title) <= 255 or any(c in title for c in "|#[]{}")):
        raise ToolFailure("invalid_url", "Use an HTTPS Wikipedia article URL such as /wiki/Violin.")
    return f"https://{host}", title


def _revision(base: str, title: str, as_of: str | None) -> bytes:
    """Get the most recent revision through the end of the requested UTC calendar day."""
    params = dict(action="query", prop="revisions", titles=title, format="json", formatversion=2,
                  rvdir="older", rvlimit=1, rvprop="ids|timestamp|content", rvslots="main")
    if as_of:
        params["rvstart"] = as_of + "T23:59:59Z"
    endpoint = base + "/w/api.php?" + urlencode(params)

    def same_request(url):
        # A redirect could silently drop the date or select an unrelated page.
        if url != endpoint:
            raise ToolFailure("access_denied", "Unexpected Wikipedia API redirect.")

    try:
        data, _, mime = webpage.download(endpoint, limit=MAX_REVISION_BYTES, timeout=15,
                                         check_url=same_request)
    except ToolFailure as exc:
        if exc.http_status in (401, 403):
            raise ToolFailure("service_denied", "Wikipedia API denied access.") from None
        raise
    try:
        if mime.partition(";")[0].strip().lower() != "application/json":
            raise ValueError
        response = json.loads(data)
        # MediaWiki can return a service error inside an HTTP 200 envelope.
        code = response.get("error", {}).get("code")
        if code in ("ratelimited", "maxlag"):
            raise ToolFailure("rate_limited", "Wikipedia API busy.", retryable=True, retry_after=5)
        if code == "readapidenied":
            raise ToolFailure("service_denied", "Wikipedia API denied access.")
        page, = response["query"]["pages"]
        row, = page["revisions"]
        revision, stamp = row["revid"], row["timestamp"]
        moment = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        text = row["slots"]["main"]["content"]
        # Main articles, their discussion pages, and named Wikipedia project pages.
        if (page["ns"] not in (0, 1, 4) or page["title"].casefold() != title.casefold()
                or type(revision) is not int or revision <= 0 or not text.strip()
                or moment > datetime.now(timezone.utc) or (as_of and moment.date().isoformat() > as_of)):
            raise ValueError
    except ToolFailure:
        raise
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ToolFailure("revision_unavailable", "No confirmed Wikipedia revision for this date.") from None
    check_search(text)
    return json.dumps(dict(revid=revision, timestamp=stamp, content=text), ensure_ascii=False).encode()


def read_wikipedia(store: EvidenceStore, source: str, query: str, ask, *,
                   as_of: str | None = None) -> tuple[str, Artifact, str]:
    """Reuse the full source across questions, then ask a fresh reader about one topic."""
    base, title = _article(source)
    store.loaders.resolve(source)
    check_query(query)
    if not query.strip():
        raise ValueError("Provide a question about this article.")
    if as_of is not None:
        try:
            day = date.fromisoformat(as_of)
            if day.isoformat() != as_of or day > datetime.now(timezone.utc).date():
                raise ValueError
        except (ValueError, TypeError):
            raise ValueError("Use a nonfuture YYYY-MM-DD date or omit as_of.") from None
    slug = quote(title.replace(" ", "_"), safe="/:")
    file = store.acquire(
        f"{base}/wiki/{slug}", lambda: LoadResult(data=_revision(base, title, as_of)),
        variant="wikipedia:" + (as_of or "latest"), name="revision.json", mime="application/json",
    )
    row = json.loads(store.read(file.id))
    permalink = f"{base}/w/index.php?title={slug}&oldid={row['revid']}"
    # select_passages rechecks the full cached source, including omitted sections.
    check_source(permalink)
    selected = webpage.select_passages(row["content"], query)
    citation = f"{title}, Wikipedia revision {row['revid']} dated {row['timestamp']}."
    if len(row["content"]) > webpage.MAX_CHARS:
        citation += " Selected passages only."
    finding = ask(query, f"{citation}\n{permalink}\nWikitext:\n{selected}", [])
    if not finding.strip() or finding.strip().upper().startswith("NOT_FOUND"):
        raise ValueError("No matching evidence in this Wikipedia revision.")
    return f"{citation} {finding}", file, permalink
