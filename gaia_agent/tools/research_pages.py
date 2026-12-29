"""Fetch ranked public sources concurrently, then prepare one screened reader input at a time."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from types import SimpleNamespace

from .storage import transform
from ..benchmark.integrity import SourceViolation, check_source
from ..memory import Artifact, EvidenceStore
from . import documents, sources, webpage
from .failures import ToolFailure, ToolUnavailable
from .retrieval import retrieve

MAX_PARALLEL = 3
MAX_PASSAGE = 12_000


def fetch_pages(store: EvidenceStore, urls: list[str], *, models, trace=False) -> list[Artifact | Exception]:
    """Return one file or failure per URL in rank order, sharing work for repeated URLs.

    Only HTTP reads run in parallel. Each worker inherits the deadline and shared
    rate limiter. Merge retry records in order without mutating the model client
    in worker threads. A failed URL must never discard another URL's result.
    """
    def fetch(url, retries):
        try:
            budget = None
            if models is not None:
                budget = SimpleNamespace(deadline=models.deadline, reserve_seconds=models.reserve_seconds,
                                         available=models.available, tool_retries=retries)
            # Do not hold the store lock across an HTTP request or a cooldown.
            return retrieve("retrieve_webpage", lambda: store.acquire(url), models=budget, trace=trace)
        except (ToolUnavailable, ToolFailure, SourceViolation) as exc:
            return exc
        except (OSError, ValueError):
            return ToolFailure("invalid_response", "Could not retrieve this public page.")

    pending = {}
    ordered = []
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
        for raw in urls:
            try:
                check_source(raw)  # Screen even a fragment that the network will never receive.
                url = raw.partition("#")[0]
                if not webpage._public_link(url):
                    raise ToolFailure("invalid_url", "Use a public page URL without credentials.")
                if sources._video_id(url):
                    raise ToolFailure("unsupported_format", "Use a dedicated video reader for this URL.")
                store.loaders.resolve(raw)
            except PermissionError:
                ordered.append(ToolFailure("access_denied", "This source is not authorized."))
                continue
            except (SourceViolation, ToolFailure) as exc:
                ordered.append(exc)
                continue
            except ValueError:
                ordered.append(ToolFailure("invalid_url", "Use a registered public source."))
                continue
            if url not in pending:
                retries = []
                pending[url] = pool.submit(copy_context().run, fetch, url, retries), retries
            ordered.append(url)
    if models is not None:
        for _, retries in pending.values():
            models.tool_retries.extend(retries)
    return [pending[key][0].result() if isinstance(key, str) else key for key in ordered]


def page_excerpt(store: EvidenceStore, artifact: Artifact, query: str) -> str:
    """Reuse the normal extractors and screen the entire text before selecting passages.

    Oversized downloads remain unavailable. Long readable pages include an explicit
    partial-coverage notice so the next reader can distinguish excerpts from full text.
    """
    if artifact.source:
        check_source(artifact.source)
    kind = artifact.mime.partition(";")[0].strip().lower()
    if kind in webpage.PAGE_TYPES:
        def extract():
            return webpage.extract_page_text(store.read(artifact.id), artifact.mime).encode()

        page = transform(store, artifact.id, "extract_html", {}, "page.txt", extract)
        text = store.read(page.id).decode()
    else:
        # Document readers already bound decompression, parsing and file size.
        # Pass through the extracted text instead of invoking a model here.
        table = documents.file_suffix(artifact.name, kind) in documents.TABLES
        text = (documents.analyze_spreadsheet(store, artifact) if table else
                documents.read_document(store, artifact, query, lambda question, material, images: material))
    return webpage.select_passages(text, query, max_chars=MAX_PASSAGE)
