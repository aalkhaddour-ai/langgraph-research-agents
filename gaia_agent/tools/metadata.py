"""Inspect source facts without a model call, transcription or frame extraction."""

import json
import re
from datetime import date
from html import unescape
from io import BytesIO
from pathlib import PurePosixPath

from PIL import Image

from ..benchmark.integrity import SourceViolation, check_search, check_source
from ..memory import Artifact, EvidenceStore, LoadResult, SourceLoader
from .media import IMAGE_FORMATS, probe_media
from .sources import _video_id, _youtube_output

_YOUTUBE = "youtube-metadata://"
_PUBLISHER = "youtube-publisher://"
_LINK_OR_TAG = re.compile(r"<[^>]*>|(?:\b\w+://|//|\b(?:[\w-]+\.)+[a-z]{2,}\b)\S*", re.I)
_MEDIA = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}


def _publisher_loader(hint: str = "") -> SourceLoader:
    """The host supplies a projection. Cache probes use the same declared identity."""
    return SourceLoader(name="publisher", supports=lambda source: source.startswith(_PUBLISHER),
                        load=lambda source, variant: LoadResult(data=hint.encode()))


def _naming_hint(title: str, description: str) -> str:
    """Screen the source before removing links, then screen the exact excerpt used."""
    excerpt = unescape("\n".join([title, *description.splitlines()[:5]]))
    check_search(excerpt)
    hint = " ".join(_LINK_OR_TAG.sub(" ", excerpt).split())[:500].strip()
    check_search(hint)
    return hint


def _youtube_metadata(store: EvidenceStore, video_id: str) -> bytes:
    """Project public facts and a separate, optional naming hint from one lookup."""
    data = json.loads(_youtube_output(video_id, metadata=True))
    if (not isinstance(data, dict) or data.get("id") != video_id
            or data.get("availability") != "public" or data.get("is_live")):
        raise ValueError("No matching public recording found.")
    facts = {"video_id": video_id, "url": f"https://www.youtube.com/watch?v={video_id}"}
    duration = data.get("duration")
    if type(duration) in (float, int) and 0 < duration < 1e9:
        facts["duration_seconds"] = duration
    for key in ("title", "uploader"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            facts[key] = " ".join(value.split())[:300]
    if isinstance(data.get("upload_date"), str):
        try:
            facts["upload_date"] = date.fromisoformat(data["upload_date"]).isoformat()
        except ValueError:
            pass  # The source sometimes omits a usable publication date.
    result = json.dumps(facts, ensure_ascii=False)
    check_search(result)
    description = data.get("description", "")
    try:
        hint = _naming_hint(facts.get("title", ""), description if isinstance(description, str) else "")
    except SourceViolation:
        hint = ""  # A blocked description must not invalidate independent public facts.
    if hint:
        store.acquire(_PUBLISHER + video_id, _publisher_loader(hint),
                      name=f"{video_id}.publisher.txt", mime="text/plain")
    return result.encode()


def publisher_context(store: EvidenceStore, clip: Artifact) -> str:
    """Return untrusted naming clues for this recording. Only pixels establish presence."""
    try:
        source = store.origin(clip.id).source
        if not source or not (video_id := _video_id(source)):
            return ""
        inspect_metadata(store, source)
        hint = store.cached_source(_PUBLISHER + video_id, loader=_publisher_loader())
        return store.read(hint.id).decode() if hint else ""
    except (ValueError, OSError):
        # Blocked sources, invalid projections and failed lookups are all optional.
        return ""


def inspect_metadata(store: EvidenceStore, source: str) -> tuple[dict, Artifact]:
    """Inspect one public URL or a stored file. Return the facts and their source.

    YouTube metadata uses a separate cache key so it cannot replace the original
    media. For other URLs the store fetches the file once for local inspection.
    """
    if not source.startswith("file_"):
        check_source(source)
        store.loaders.resolve(source)
    video_id = _video_id(source)
    if video_id:
        file = store.acquire(
            _YOUTUBE + video_id, lambda: LoadResult(data=_youtube_metadata(store, video_id)),
            name=f"{video_id}.metadata.json", mime="application/json",
        )
    else:
        file = store.acquire(source)
    if file.source and file.source.startswith(_YOUTUBE):
        # A caller can revisit the same metadata by its stored ID.
        return json.loads(store.read(file.id)), file

    facts = file.summary()
    if file.source and file.source.startswith(("http:", "https:")):
        facts["url"] = file.source
    kind = file.mime.partition(";")[0].strip().lower()
    if kind.startswith(("video/", "audio/")) or PurePosixPath(file.name).suffix.lower() in _MEDIA:
        facts.update(probe_media(store.read(file.id)))
    elif kind.startswith("image/"):
        # Read dimensions from the header only. Omit location and other private EXIF fields.
        try:
            with Image.open(BytesIO(store.read(file.id)), formats=IMAGE_FORMATS) as image:
                facts.update(width=image.width, height=image.height, format=image.format)
        except (OSError, SyntaxError, Image.DecompressionBombError):
            raise ValueError("Unreadable or unsupported image.") from None
    return facts, file
