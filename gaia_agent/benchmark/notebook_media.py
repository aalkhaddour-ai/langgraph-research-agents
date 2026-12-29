"""Optional, local reuse of raw media explicitly referenced by one notebook question."""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from ..memory import EvidenceStore, LoaderRegistry, LoadResult
from ..memory.authority import check_caller_url, excluded_urls, url_references
from ..memory.loaders import PUBLIC
from .course import Task


MEDIA_TYPES = ("video/", "audio/", "image/")


def _media_key(task: Task, source: str, variant: str | None) -> str:
    """Keep the original question and URL out of the persistent index."""
    identity = (task.task_id, task.question, source, variant, PUBLIC.version)
    return "media:" + sha256(json.dumps(identity).encode()).hexdigest()


def media_loaders(task: Task, directory: Path, *, receipts: list[dict] | None = None) -> LoaderRegistry:
    """Bind the question's public sources to a private, input-only snapshot.

    Each invocation still gets a fresh evidence catalog. The persistent store
    sees opaque keys and original media bytes only. No acquisition happens until
    a tool requests the URL, and a cache hit still requires source authorization.
    """
    denied = excluded_urls(task.question)
    allowed = set()
    for url, _, _ in url_references(task.question):
        allowed.add(url)
        try:
            allowed.add(PUBLIC.resolve(url))
        except (ValueError, PermissionError):
            # Leave malformed or restricted addresses to normal dispatch.
            continue

    def authorize(source: str) -> bool:
        check_caller_url(source, denied)
        return PUBLIC.authorize(source)

    def load(source: str, variant: str | None) -> LoadResult:
        # Keep mutable page lookups, search results and other projections live.
        if variant not in (None, "visual", "audio"):
            return PUBLIC.load(source, variant)
        key = _media_key(task, source, variant)
        archive = EvidenceStore(directory)

        # A host-only alias is never exposed to the agent or resolved as a path.
        def download():
            return PUBLIC.load(source, variant)

        saved = archive.cached_source(key, loader=download)
        reused = saved is not None
        if saved is not None:
            if (saved.source != key or saved.parent_id or saved.operation
                    or not saved.mime.startswith(MEDIA_TYPES)):
                raise ValueError("Invalid media snapshot. Disable reuse to fetch the original source.")
            original = LoadResult(data=archive.read(saved.id), name=saved.name, mime=saved.mime)
        else:
            original = download()
            if not original.data or not (original.mime or "").startswith(MEDIA_TYPES):
                return original
            if not authorize(source):
                raise PermissionError("The source is no longer authorized.")
            saved = archive.acquire(key, lambda: original, refresh=True)
        if receipts is not None:
            receipts.append(dict(reused=reused, variant=variant, digest=saved.digest,
                                 retrieved_at=saved.retrieved_at, size=saved.size))
        origin = "local copy" if reused else "downloaded and saved"
        print(f"Media input → {origin} · {saved.retrieved_at} · SHA-256 {saved.digest[:16]}…")
        return replace(original, retrieved_at=saved.retrieved_at)

    registry = LoaderRegistry()
    if allowed:
        registry.register(replace(PUBLIC, name="notebook_media", supports=allowed.__contains__,
                                  authorize=authorize, load=load))
    return registry
