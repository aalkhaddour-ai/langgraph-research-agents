"""Reject likely benchmark answer sources before they become agent evidence."""

import html
import re
import unicodedata
from collections.abc import Iterable
from urllib.parse import unquote


class SourceViolation(ValueError):
    """A search or source could reveal benchmark labels or another agent's result."""

    def __init__(self):
        # Never pass a rejected URL or a snippet of its answer back to the planner.
        super().__init__("Possible benchmark answer leakage. Use an independent source.")


_UUID = re.compile(r"(?<![a-f0-9])[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}(?![a-f0-9])")
_URL = re.compile(r"""https?://[^\s<>"']+""")
_REPO = re.compile(
    r"(?P<selector>/(?:datasets|spaces)/|[?&#;]dataset(?:_id)?=)"
    r"(?:(?P<owner>[^/\s?#&;]+)/)?(?P<name>[\w.-]+)"
)
_DATASET_MARKERS = {"benchmark", "questions", "tasks", "evaluation", "labels"}
_GAIA_DATASET = re.compile(r"gaia(?: (?:subset|validation|test|train|l[123]|v\d+|\d{4}))*")
_LOG = re.compile(r"\b(?:tasks?\s*runs?|solver|agent\s*run)\s*logs?\b")
_COURSE = re.compile(r"\b(?:gaia|agents? course|unit ?4|final assignment)\b")
_LABEL = re.compile(
    r"\b(?:answers?|solutions?|solved|solver|ground truth|gold labels?|"
    r"submissions?|run logs?|scoring|leaderboard)\b"
)
_GAIA_SOURCE = re.compile(
    r"\bgaia ?(?:benchmark|dataset|discussions?|mirror|validation|metadata|"
    r"level ?[123]|tasks?|agents?|eval(?:uation)?|solutions?|answers?)\b"
    r"|\bagents? course (?:unit ?4|final (?:assignment|project))\b"
    r"|\bfinal assignment template\b"
)
_TASK_CONTEXT = re.compile(r"\b(?:tasks?|results?|solutions?|answers?|gaia|logs?|jsonl?)\b")


def _decode(value: str) -> str:
    """Expose encoded path segments and nested URLs in redirects and snippets."""
    for _ in range(3):
        decoded = html.unescape(unquote(value))
        if decoded == value:
            break
        value = decoded
    return unicodedata.normalize("NFKC", value).casefold()


def _words(value: str) -> str:
    """Treat punctuation, URL delimiters and repository separators alike."""
    # re.sub keeps one temporary string per match. Bound that working set on
    # long pages, then rejoin before screening so threats can span any boundary.
    width = 128 * 1024
    parts = []
    for start in range(0, len(value), width):
        part = re.sub(r"[\W_]+", " ", value[start:start + width])
        if parts and parts[-1].endswith(" ") and part.startswith(" "):
            part = part[1:]
        if part:
            parts.append(part)
    return "".join(parts)


def _leaks(words: str) -> bool:
    """Detect explicit answer requests and characteristic benchmark result records."""
    return bool(
        _LOG.search(words)
        or re.search(r"\banswer ?keys?\b", words)
        or re.search(r"\bbenchmark (?:answers?|solutions?|ground truth)\b", words)
        or (_COURSE.search(words) and _LABEL.search(words))
        or ("task id" in words and ("final answer" in words or "submitted answer" in words))
    )


def _benchmark_repository(text: str) -> bool:
    """Recognize a dataset by its repository name, including row API selectors.

    Keep the marker and the benchmark name in the same slug. A query's
    split, a search term or another dataset on the same host proves nothing.
    """
    for match in _REPO.finditer(text):
        # A bare /datasets/GAIA/... path has no owner segment.
        if match["selector"].startswith("/") and match["owner"] == "gaia":
            return True
        # A subset of an independently named dataset can share a subject
        # with the benchmark. A generic split label alone cannot identify it.
        name = _words(match["name"]).strip()
        words = set(name.split())
        if _GAIA_DATASET.fullmatch(name) or ("gaia" in words and words & _DATASET_MARKERS):
            return True
    return False


def check_source(url: str) -> None:
    """Refuse dataset mirrors, discussions, solved course repositories and task logs."""
    source = _decode(url)
    words = _words(source)
    if (
        _leaks(words) or _benchmark_repository(source) or _GAIA_SOURCE.search(words)
        or (_UUID.search(source) and _TASK_CONTEXT.search(words))
    ):
        raise SourceViolation()


def _check_text(text: str) -> None:
    """Check result wording as well as links embedded in prose or Markdown."""
    if _leaks(_words(text)) or _benchmark_repository(text):
        raise SourceViolation()
    for url in _URL.finditer(text):
        check_source(url[0].rstrip(".,;:)]}"))


def check_query(query: str) -> None:
    """Keep task identifiers and requests for solved records out of search requests."""
    text = _decode(query)
    if _UUID.search(text) or _GAIA_SOURCE.search(_words(text)):
        raise SourceViolation()
    _check_text(text)


def check_search(text: str, urls: Iterable[str] = ()) -> None:
    """Discard the whole answer when any cited or embedded source is contaminated."""
    for url in urls:
        check_source(url)
    _check_text(_decode(text))
