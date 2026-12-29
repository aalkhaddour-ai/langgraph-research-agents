"""Read public YouTube caption cues without downloading or inspecting the video."""

import html
import json
import re
from urllib.parse import parse_qs, unquote, urlsplit

from ..benchmark.integrity import SourceViolation, check_search, check_source
from ..memory import Artifact, EvidenceStore, LoadResult
from .failures import ToolFailure
from .sources import _video_id, _youtube_output
from .webpage import download

MAX_BYTES = 2_000_000
MAX_CHARS = 60_000
LANGUAGE = re.compile(r"[a-z]{2,3}(?:-[a-z0-9]{1,8}){0,3}")


def _track(info: dict, language: str | None):
    """Prefer manual tracks, then automatic speech recognition. Skip translations."""
    for key, kind in (("subtitles", "manual"), ("automatic_captions", "automatic")):
        tracks = info.get(key) or {}
        preferred = language or "en"
        for code in sorted(tracks, key=lambda c: c.lower().split("-")[0] != preferred):
            tag = code.lower().removesuffix("-orig")
            if not LANGUAGE.fullmatch(tag):
                continue
            if language and tag != language and not tag.startswith(language + "-"):
                continue
            for entry in tracks[code]:
                if entry.get("ext") not in {"json3", "vtt"}:
                    continue
                url = entry["url"]
                if "tlang" not in parse_qs(urlsplit(url).query, keep_blank_values=True):
                    return kind, tag, url
    raise ToolFailure("captions_unavailable", "No matching public caption track was found.")


def _check_url(url: str, video_id: str, language: str) -> None:
    """Restrict the original signed URL and all redirects to this video's captions."""
    parsed = urlsplit(url)
    params = parse_qs(parsed.query, keep_blank_values=True)
    if (
        parsed.scheme != "https" or parsed.netloc.lower() not in {"youtube.com", "www.youtube.com"}
        or parsed.path != "/api/timedtext" or parsed.fragment or "tlang" in params
        or params.get("v") != [video_id]
        or ("lang" in params and [s.lower() for s in params["lang"]] != [language])
    ):
        raise ToolFailure("captions_unavailable", "Unsupported caption destination.")


def _cues(data: bytes):
    """Yield start timestamps and spoken text only. Discard all track metadata."""
    text = data.decode("utf-8-sig")
    if text.startswith("WEBVTT"):
        for block in text.replace("\r\n", "\n").split("\n\n"):
            lines = block.splitlines()
            for index, line in enumerate(lines[:2]):  # An optional cue ID precedes the timing.
                match = re.match(r"((?:\d+:)?\d\d:\d\d\.\d{3})\s+-->", line)
                if match:
                    yield match[1], re.sub(r"<[^<>]*>", "", " ".join(lines[index + 1:]))
                    break
        return

    for event in json.loads(text)["events"]:  # YouTube JSON3
        if not event.get("segs"):
            continue
        start = event["tStartMs"]
        if type(start) is not int or start < 0:
            raise ValueError
        seconds, ms = divmod(start, 1000)
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        stamp = f"{hours:02}:{minutes:02}:{seconds:02}.{ms:03}"
        yield stamp, "".join(segment.get("utf8", "") for segment in event["segs"])


def _screen(text: str) -> None:
    """Block benchmark solutions and signed links even in the cue text itself."""
    check_search(text)
    if re.search(r"/api/timedtext|[?&](?:sig|lsig|signature|pot)=", unquote(text), re.I):
        raise ToolFailure("captions_unavailable", "Caption material contains a private link.")


def _load(video_id: str, language: str | None) -> bytes:
    """Resolve ephemeral links only on a cache miss. Store a bounded transcript."""
    try:
        info = json.loads(_youtube_output(video_id, captions=True))
        if info["id"] != video_id or info["availability"] != "public" or info.get("is_live"):
            raise ToolFailure("captions_unavailable", "Expected a public, recorded video.")
        kind, tag, url = _track(info, language)
        data, _, _ = download(
            url, limit=MAX_BYTES, timeout=15,
            check_url=lambda target: _check_url(target, video_id, tag),
        )
        lines = [f"YouTube {kind} captions ({tag}). Speech only, no visual evidence."]
        for stamp, raw in _cues(data):
            words = " ".join(html.unescape(raw).split())
            if words:
                lines.append(f"[{stamp}] {words}")
        if len(lines) == 1:
            raise ToolFailure("captions_unavailable", "The caption track contains no readable cues.")
        transcript = "\n".join(lines)
        if len(transcript) > MAX_CHARS:
            raise ToolFailure("captions_too_large", "Caption text exceeds the reader limit.")
        _screen(transcript)
        return transcript.encode()
    except (SourceViolation, ToolFailure):
        raise
    except (ValueError, KeyError, TypeError, AttributeError, OSError, RecursionError):
        raise ToolFailure("captions_unavailable", "Could not read the public captions.") from None


def caption_url(file: Artifact) -> str:
    """Get the stable watch URL, including when revisiting a caption file by ID."""
    match = re.match(r"youtube-captions://([A-Za-z0-9_-]{11})/", file.source or "")
    if not match:
        raise ToolFailure("unsupported_format", "Expected a stored YouTube caption file.")
    return f"https://www.youtube.com/watch?v={match[1]}"


def _acquire(store: EvidenceStore, source: str, language: str | None) -> Artifact:
    """Keep caption tracks separate from full media and other languages."""
    if source.startswith("file_"):
        try:
            file = store.get(source)
        except ValueError:
            raise ToolFailure("captions_unavailable", "Unknown caption file ID.") from None
        check_source(caption_url(file))
        return file
    check_source(source)
    store.loaders.resolve(source)
    try:
        video_id = _video_id(source)
    except ValueError:
        video_id = None
    if not video_id:
        raise ToolFailure("unsupported_format", "Provide a public YouTube video URL.")
    label = language or "default"
    return store.acquire(
        f"youtube-captions://{video_id}/{label}", lambda: LoadResult(data=_load(video_id, language)),
        name=f"captions/{video_id}-{label}.txt", mime="text/plain",
    )


def read_captions(
    store: EvidenceStore, source: str, query: str, ask, *, language: str | None = None
) -> tuple[str, Artifact]:
    """Ask about timestamped speech from a YouTube URL or existing caption ID.

    An optional language code such as es or en-US selects a track on a new URL.
    """
    if not isinstance(query, str) or not query.strip():
        raise ToolFailure("invalid_query", "Provide a question about the captions.")
    if language is not None:
        if not isinstance(language, str) or not LANGUAGE.fullmatch(language.lower()):
            raise ToolFailure("unsupported_format", "Use a language code such as en or es.")
        language = language.lower()
    file = _acquire(store, source, language)
    text = store.read(file.id).decode()
    _screen(text)
    answer = ask(query, text, [])
    _screen(answer)
    header = text.partition("\n")[0]
    return header + "\n" + answer, file
