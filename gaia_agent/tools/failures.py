"""Small, safe error reports for agents. Keep private diagnostics out of prompts."""

from typing import NamedTuple
from urllib.parse import quote, urldefrag

from openai import APIStatusError

from ..benchmark.integrity import SourceViolation


class ToolUnavailable(RuntimeError):
    """Abort one attempt when a service cannot deliver a usable response.

    Unlike a missing resource or an invalid request, this must pass through
    the graph's normal error recovery without asking a model to guess.
    Only controlled tool names and error codes belong in the exception.
    """

    def __init__(self, tool: str, code: str, attempts: int = 1):
        self.tool, self.code, self.attempts = tool, code, attempts
        unit = "attempt" if attempts == 1 else "attempts"
        super().__init__(f"{tool} unavailable ({code}) after {attempts} {unit}. No answer scored.")


class ToolFailure(ValueError):
    """Describe a failed operation without raw logs, signed URLs or credentials.

    Retryable describes a transient condition. The adapter owns immediate retries.
    Capabilities are observed alternatives, never commands for the director.
    An available artifact is a completed acquisition even if this reader failed.
    """

    def __init__(self, code: str, message: str, *, retryable=False, capabilities=(), http_status=None,
                 retry_after: float | None = None, available_artifact_id: str | None = None):
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.capabilities = tuple(capabilities)
        self.http_status = http_status  # Transport metadata stays out of normal planner messages.
        self.retry_after = retry_after
        self.available_artifact_id = available_artifact_id

    def report(self) -> dict:
        """Return JSON-compatible details for the planner and director."""
        report = dict(code=self.code, message=str(self), retryable=self.retryable,
                      capabilities=list(self.capabilities))
        if self.retry_after is not None:
            report["retry_after"] = self.retry_after
        return report


def describe(exc: Exception) -> ToolFailure:
    """Reduce untrusted library exceptions to safe categories at the tool boundary."""
    if isinstance(exc, ToolFailure):
        return exc
    if isinstance(exc, SourceViolation):
        return ToolFailure("source_blocked", str(exc))
    if isinstance(exc, APIStatusError):
        # A specialist (such as transcription) can fail while other roles still work.
        return ToolFailure("model_error", f"Specialist request failed (HTTP {exc.status_code}).")
    if isinstance(exc, OSError):
        return ToolFailure("io_error", "Tool could not access this resource.")
    if type(exc) is ValueError:
        return ToolFailure("invalid_input", str(exc)[:400])
    return ToolFailure("processing_failed", "Tool could not process this input.")


class ResourceKey(NamedTuple):
    """Two readers can depend on the same underlying file, track or language."""

    kind: str
    source: str
    variant: str | None


def source_key(source: str) -> str:
    """Match URL aliases for the same recording without fetching the resource."""
    from .sources import _video_id

    if not source.startswith(("https://", "http://")):
        return source
    try:
        url = urldefrag(source).url
        video_id = _video_id(url)
        return f"https://www.youtube.com/watch?v={video_id}" if video_id else url
    except ValueError:
        # A lookup key grants no access. Each tool validates its original input.
        return source


def video_window(video) -> tuple:
    """Use the reader's defaults for both duplicate checks and resumable views."""
    options = video.model_dump(exclude_none=True) if video else {}
    timing = options.get("start", 0), options.get("end"), options.get("fps")
    if options.get("mode") == "audio":
        return timing  # This reader ignores all visual sampling choices.
    return (*timing, options.get("strategy", "adaptive"), options.get("detail"),
            options.get("comparison", "none"), tuple(sorted(set(options.get("timestamps", [])))))


def operation_keys(action) -> tuple[tuple, ResourceKey]:
    """Identify both a precise request and a failed acquisition shared by many queries."""
    tool, source = action.action, action.source
    source = "" if tool == "web_search" else source_key(source)
    # Audio-only video inspection and speech transcription request the same
    # track. Share acquisition failures, but keep their actual readings distinct.
    kind, variant = tool, None
    if tool in ("analyze_audio", "analyze_video"):
        kind = "media"
        variant = "audio" if tool == "analyze_audio" else (action.video.mode if action.video else "visual")
    elif tool == "read_captions":
        variant = (action.language or "").lower()
    elif tool == "read_wikipedia":
        # Use the same validated title as the revision cache. Do not remove
        # arbitrary query parameters from other sources, including oldid links.
        from .wikipedia import _article

        try:
            base, title = _article(action.source)
        except ToolFailure:
            pass  # The reader reports invalid URLs once, under their original keys.
        else:
            source = f"{base}/wiki/" + quote(title.replace(" ", "_"), safe="/:")
        variant = action.as_of
    elif tool == "execute_python":
        variant = action.package
    resource = ResourceKey(kind, source, variant)
    text = action.text.strip()
    if tool == "web_search":
        text = " ".join(text.casefold().split())
    if tool in {"acquire_resource", "inspect_file", "inspect_metadata", "read_file",
                "list_artifacts", "get_evidence", "troubleshoot"}:
        text = ""
    window = None
    if tool == "analyze_video":
        window = video_window(action.video)
        if measurement := getattr(action, "measurement", None):
            window = (*window, tuple(sorted(measurement.model_dump().items())))
    offset = action.offset if tool in ("read_file", "get_evidence") else 0
    return (tool, resource, text, offset, window), resource


# Asking a different question about a resource cannot fix an inaccessible stream.
RESOURCE_ERRORS = {
    "access_denied", "dependency_missing", "network_error", "timeout", "not_found",
    "format_unavailable", "size_limit", "rate_limited", "captions_unavailable",
    "storyboard_unavailable", "captions_too_large", "no_audio", "no_video", "extractor_error",
    "missing_ffprobe", "missing_ffmpeg", "missing_prlimit", "sandbox_unavailable",
}
