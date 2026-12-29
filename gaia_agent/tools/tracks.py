"""Reuse a recording or its individual tracks without storing signed playback URLs."""

from ..benchmark.integrity import check_source
from ..memory import Artifact, EvidenceStore
from . import sources
from .failures import ToolFailure


def youtube_url(source: str) -> str | None:
    """Combine public aliases under one watch URL, checking the original before rewriting."""
    video_id = sources._video_id(source)
    if video_id:
        check_source(source)
        return f"https://www.youtube.com/watch?v={video_id}"
    return None


def acquire_tracks(store: EvidenceStore, source: str, mode: str) -> tuple[Artifact, Artifact | None]:
    """Return one playable file and, only for split recordings, a separate soundtrack."""
    if mode not in ("visual", "audio", "both"):
        raise ToolFailure("invalid_request", "Choose visual, audio or both.")
    if source.startswith("file_"):
        original = store.origin(source).source
        if original and original.startswith(("http:", "https:")):
            check_source(original)
        return store.get(source), None
    check_source(source)
    store.loaders.resolve(source)
    url = youtube_url(source)
    if not url:
        return store.acquire(source), None

    # A cached combined recording satisfies any mode. Check the original alias
    # too, since older catalogs kept short URLs as separate keys.
    combined = store.cached_source(url)
    if not combined and source != url:
        combined = store.cached_source(source.partition("#")[0])
    if combined:
        return combined, None

    def track(kind):
        return store.acquire(url, variant=kind)

    if mode != "both":
        return track(mode), None
    visual = store.cached_source(url, variant="visual")
    audio = store.cached_source(url, variant="audio")
    if visual and audio:
        return visual, audio
    try:
        return store.acquire(url), None
    except ToolFailure as failure:
        # A missing combined format may have separate tracks. Never retry a denial.
        if failure.code != "format_unavailable":
            raise
    return visual or track("visual"), audio or track("audio")
