"""Fetch one public asset. Keep signed playback and caption links out of the store."""

import os
import re
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.parse import parse_qs, urlsplit

from ..benchmark.integrity import check_source
from . import rate_limits
from .failures import ToolFailure
from .webpage import download, page_text

__all__ = ["fetch_url", "fetch_youtube", "page_text"]

MAX_BYTES = 100_000_000  # The shared downloader applies a lower limit to webpages.
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}
MEDIA_PATH = "/usr/local/bin:/usr/bin:/bin"
MEDIA_TYPES = {
    "video": {"mp4": "video/mp4", "webm": "video/webm", "mkv": "video/x-matroska"},
    "audio": {"m4a": "audio/mp4", "webm": "audio/webm"},
}
# Project only the fields needed by each caller. Never request a full extractor dump.
_METADATA = "%(.{id,availability,is_live,duration,title,uploader,upload_date,description})j"
_CAPTIONS = "%(.{id,availability,is_live,subtitles,automatic_captions})j"
_STORYBOARD = ('{"status":%(.{id,availability,is_live})j,'
               '"formats":%(formats.:.{protocol,ext,fragments,rows,columns,width,height,fps}|[])j}')


def _runtimes() -> list[str]:
    """Only allow local JavaScript engines and the bundled yt-dlp challenge scripts."""
    if not find_spec("yt_dlp_ejs"):
        return []
    return [f"{name}:{path}" for name in ("deno", "node")
            if (path := shutil.which(name, path=MEDIA_PATH))]


def _video_id(url: str) -> str | None:
    """Accept only a single YouTube video and discard all other URL parameters."""
    if len(url) > 4096:
        raise ToolFailure("invalid_url", "URL too long.")
    parsed = urlsplit(url)
    if parsed.hostname not in YOUTUBE_HOSTS:
        return None
    if parsed.scheme != "https" or parsed.netloc.lower() != parsed.hostname:
        raise ToolFailure("invalid_url", "Provide a public HTTPS YouTube watch or youtu.be URL.")
    if parsed.hostname == "youtu.be":
        ids = [parsed.path.removeprefix("/")]
    elif parsed.path.startswith(("/shorts/", "/embed/", "/live/")):
        ids = [parsed.path.split("/", 2)[2]]
    elif parsed.path == "/watch":
        ids = parse_qs(parsed.query, keep_blank_values=True).get("v", [])
    else:
        ids = []
    if len(ids) != 1 or not re.fullmatch(r"[A-Za-z0-9_-]{11}", ids[0]):
        raise ToolFailure("invalid_url", "Provide a link to one YouTube video.")
    return ids[0]


def _diagnostic(detail: str) -> ToolFailure:
    """Translate private extractor or transport diagnostics into fixed, safe messages."""
    text = detail.lower()
    if re.search(r"\b429\b", text) or "too many requests" in text:
        return ToolFailure("rate_limited", "YouTube rate limit reached.")
    if status := re.search(r"\b(403|401)\b", text):
        return ToolFailure("access_denied", f"YouTube denied the request (HTTP {status[1]}).")
    if any(s in text for s in ("sign in", "private video", "access denied", "restricted")):
        return ToolFailure("access_denied", "The recording is unavailable for public access.")
    if any(s in text for s in ("no module named", "javascript runtime", "ejs", "no such option")):
        return ToolFailure("dependency_missing", "YouTube requires yt-dlp with EJS and Node 22+ or Deno 2.3+.")
    if any(s in text for s in ("timed out", "timeout")):
        return ToolFailure("timeout", "The YouTube request timed out.", retryable=True)
    if any(s in text for s in ("http 5", "http error 5", "connection", "could not retrieve",
                                "temporarily unavailable", "network is unreachable")):
        return ToolFailure("network_error", "Temporary YouTube connection failure.", retryable=True)
    if "too large" in text or "larger than max-filesize" in text:
        return ToolFailure("size_limit", "Recording exceeds the download limit.")
    if "invalid media response" in text:
        return ToolFailure("invalid_response", "YouTube did not return playable media.")
    if any(s in text for s in ("format is not available", "http error 404", "http error 410")):
        return ToolFailure("format_unavailable", "No compatible stream within the size limit.")
    return ToolFailure("extractor_error", "YouTube extraction failed for an unknown reason.")


def _retry_once(operation):
    """Standalone downloads get one retry. Inside an agent use its shared retry budget."""
    if rate_limits.managed():
        return operation()
    try:
        return operation()
    except ToolFailure as error:
        if not error.retryable:
            raise
    return operation()


def _youtube_output(video_id: str, *, metadata=False, captions=False, storyboard=False) -> str:
    """Read one public recording's projected JSON. No actual media is downloaded here."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ToolFailure("invalid_url", "Invalid YouTube video ID.")
    if not (metadata or captions or storyboard):
        raise ValueError("Choose metadata, captions or storyboard.")
    # Public labels, captions and previews may still be available without JS playback.
    runtime = [arg for option in _runtimes() for arg in ("--js-runtimes", option)]
    template = _METADATA if metadata else _CAPTIONS if captions else _STORYBOARD
    # A description can span several thousand characters before JSON escaping.
    limit = 65_536 if metadata else 4_000_000 if captions else 1_000_000
    command = [
        sys.executable, "-I", "-B", "-m", "yt_dlp",
        "--ignore-config", "--no-plugin-dirs", "--no-cache-dir",
        "--no-cookies", "--no-cookies-from-browser", "--xff", "never",
        "--no-js-runtimes", *runtime, "--no-remote-components",
        "--use-extractors", "youtube", "--no-playlist",
        "--match-filters", "availability=public & !is_live",
        "--socket-timeout", "5", "--retries", "0", "--extractor-retries", "0",
        "--no-check-formats", "--simulate", "--skip-download", "--ignore-no-formats-error",
        "--print", template, f"https://www.youtube.com/watch?v={video_id}",
    ]

    def extract() -> str:
        # Absolute executables only. Do not inherit credentials, proxy or runtime settings.
        try:
            with TemporaryDirectory() as work:
                result = subprocess.run(
                    command, check=True, timeout=20, cwd=work,
                    env={"PATH": os.devnull, "HOME": work, "TMPDIR": work, "LANG": "C.UTF-8"},
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
            if not result.stdout.strip():
                raise _diagnostic((result.stderr or b"").decode("utf-8", "ignore"))
            if len(result.stdout) <= limit:
                line = result.stdout.decode("utf-8").strip()
                if len(line.splitlines()) == 1:
                    return line
        except subprocess.TimeoutExpired:
            raise _diagnostic("timeout") from None
        except subprocess.CalledProcessError as exc:
            raise _diagnostic((exc.stderr or b"").decode("utf-8", "ignore")) from None
        except OSError:
            raise _diagnostic("missing EJS") from None
        except UnicodeError:
            pass
        raise ToolFailure("invalid_response", "Invalid or oversized YouTube response.")

    return _retry_once(extract)


def _recording(video_id, mode, quality, smaller, timeout):
    """Run the native downloader with no inherited credentials or user configuration."""
    command = [
        sys.executable, "-I", "-B", str(Path(__file__).with_name("_youtube.py")),
        video_id, mode, str(quality or 0), str(MAX_BYTES), "small" if smaller else "best",
    ]
    with TemporaryDirectory() as work:
        try:
            result = subprocess.run(
                command, cwd=work, check=True, timeout=timeout, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env={"PATH": MEDIA_PATH, "HOME": work, "TMPDIR": work, "LANG": "C.UTF-8",
                     "YTDLP_NO_PLUGINS": "1"},
            )
        except subprocess.TimeoutExpired:
            raise _diagnostic("timeout") from None
        except subprocess.CalledProcessError as exc:
            raise _diagnostic((exc.stderr or b"").decode("utf-8", "ignore")) from None
        except OSError:
            raise _diagnostic("missing EJS") from None

        # Inspect only the fixed final filenames. A partial download or a stray
        # track from a failed merge must never become the cached recording.
        kind = result.stdout.strip().decode("ascii", "ignore")
        if kind == "video" or (mode == "audio" and kind == "audio"):
            for ext, mime in MEDIA_TYPES[kind].items():
                path = Path(work, f"clip.{ext}")
                if path.is_file() and not path.is_symlink():
                    if path.stat().st_size > MAX_BYTES:
                        raise _diagnostic("too large")
                    if path.stat().st_size:
                        return path.read_bytes(), f"{video_id}.{ext}", mime
        raise ToolFailure("invalid_response", "No completed recording was returned.")


def fetch_youtube(url: str, mode: str, *, quality: int | None = 720) -> tuple[bytes, str, str]:
    """Fetch one public track or a merged clip. Quality caps height in pixels.

    A smaller rendition may help when an unknown length exceeds the size limit.
    Network failures share a single retry. Never retry access restrictions.
    """
    check_source(url)
    video_id = _video_id(url)
    if not video_id or mode not in ("visual", "audio", "both"):
        raise ToolFailure("invalid_request", "Choose a YouTube URL and visual, audio or both.")
    if quality is not None and (type(quality) is not int or quality <= 0):
        raise ToolFailure("invalid_request", "Choose a positive maximum height or None.")
    if not _runtimes():
        raise _diagnostic("missing EJS or JavaScript runtime")
    deadline = monotonic() + 80
    smaller = False

    def attempt():
        nonlocal smaller
        while (remaining := deadline - monotonic()) > 0:
            try:
                return _recording(video_id, mode, quality, smaller, remaining)
            except ToolFailure as failure:
                if smaller or failure.code != "size_limit":
                    raise
                smaller = True
        raise _diagnostic("timeout")

    return _retry_once(attempt)


def fetch_url(url: str) -> tuple[bytes, str, str]:
    """Return original bytes, a safe basename and MIME type including any charset."""
    if _video_id(url):
        return fetch_youtube(url, "both")
    data, name, mime = download(url, limit=MAX_BYTES, timeout=60)
    # Neither a remote Content-Disposition nor a URL can select a local path.
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(". ")[-180:]
    return data, name or "download", mime
