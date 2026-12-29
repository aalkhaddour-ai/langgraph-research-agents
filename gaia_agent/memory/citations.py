"""Literal evidence boundaries for readers, selection and independent review."""

import re
from collections.abc import Iterator
from typing import TypedDict


# A description of a signal is an interpretation, even when it contains
# quoted words. Its own recorded text can be compared with another reading.
INTERPRETIVE_READERS = frozenset({"analyze_video", "analyze_image", "analyze_audio", "read_storyboard"})


class SourceSpan(TypedDict):
    """Offsets in one whitespace-normalized reader input passage, never across omissions.

    The enclosing observation pins the artifact, its content ID and the observation
    revision. The trace retains the reader input, including its passage separators.
    """

    passage: int
    start: int
    end: int
    text: str


def passages(material: str) -> list[str]:
    body = material.removeprefix("[Incomplete page. Selected passages only.]")
    return [" ".join(part.split()) for part in body.split("\n[…]\n")]


def _numeric_separator(text: str, index: int) -> bool:
    """Keep both sides of a decimal, fraction or digit group inside the same value."""
    if not 0 < index < len(text) - 1 or not (text[index - 1].isdigit() and text[index + 1].isdigit()):
        return False
    separator = text[index]
    if separator in ".,/⁄∕":
        return True
    # Space-separated thousands can reach the reader as ordinary spaces after
    # whitespace normalization. A plain sequence of individual digits stays separate.
    return (separator in " \u00a0\u202f" and (index < 4 or not text[index - 4:index].isdigit())
            and bool(re.match(r"\d{3}(?!\d)", text[index + 1:index + 5])))


def _cuts_token(text: str, index: int) -> bool:
    """Reject fragments of words and quantities even when the quote itself was cut."""
    if not 0 < index < len(text):
        return False
    left, right = text[index - 1], text[index]
    if (left.isalnum() or left == "_") and (right.isalnum() or right == "_"):
        return True
    if left == "." and right.isdigit():
        return True
    following_digit = index + 1 < len(text) and text[index + 1].isdigit()
    if left in "+-−" and (right.isdigit() or (right == "." and following_digit)):
        return True
    if left in "eE" and right in "+-−" and following_digit and index >= 2 and text[index - 2].isdigit():
        return True
    return _numeric_separator(text, index - 1) or _numeric_separator(text, index)


def anchor(text: str, quote: str) -> int | None:
    """Return a literal occurrence bounded in the original passage."""
    if not quote.strip():
        return None
    position = text.find(quote)
    while position >= 0:
        if not (_cuts_token(text, position) or _cuts_token(text, position + len(quote))):
            return position
        position = text.find(quote, position + 1)
    return None


def source_span(passage: str, index: int, start: int, end: int) -> SourceSpan:
    return SourceSpan(passage=index, start=start, end=end, text=passage[start:end])


def _reader_excerpts(finding: str) -> Iterator[tuple[str, ...]]:
    """Prefer a labelled reading when both pieces can be located together."""
    for match in re.finditer(r'["“]([^"”]+)["”]', finding):
        detail = match[1]
        prefix = finding[finding.rfind("\n", 0, match.start()) + 1:match.start()].lstrip()
        prefix = re.sub(r"\s+", " ", prefix)
        # A list marker, emphasis and a field separator can be presentation.
        # The label alone is never a candidate. Keep the quote as a fallback.
        field = re.fullmatch(r'(?:(?:[-*+•]|\d+[.)]) )?([^"“”]+?)( ?[:–—|] ?| - )', prefix)
        if field and detail.strip():
            label, separator = field.groups()
            label = re.sub(r"^(\*{1,2}|_{1,2})(.+)\1$", r"\2", label)
            if any(letter.isalpha() for letter in label):
                yield label + separator + detail, label + " " + detail, detail
                continue
        yield (detail,)
    for line in finding.splitlines():
        yield (line,)


def _locate_excerpt(parts: list[str], value: str) -> SourceSpan | None:
    quote = " ".join(value.split())
    for index, passage in enumerate(parts):
        start = anchor(passage, quote)
        if start is not None:
            return source_span(passage, index, start, start + len(quote))
    return None


def reader_spans(material: str, finding: str) -> list[SourceSpan]:
    """Pin only the isolated reader's own verbatim excerpts.

    A summary can include an interpretation alongside a quote. Never expand
    its visible text with neighboring page content or link destinations.
    """
    parts = passages(material)
    result = {}
    for candidates in dict.fromkeys(_reader_excerpts(finding)):
        for value in candidates:
            if span := _locate_excerpt(parts, value):
                result[span["passage"], span["start"], span["end"]] = span
                break
    return list(result.values())


def literal_texts(row: dict) -> Iterator[str]:
    """Generated prose, status messages and clipped summaries cannot certify a quotation."""
    provenance = row.get("provenance") or {}
    if provenance.get("scope") == "workspace_output":
        return
    if "source_spans" in provenance:
        for span in provenance["source_spans"]:
            yield span["text"]
        return
    if (row.get("omitted_details") or provenance.get("reader_generated")
            or provenance.get("discovered_by") == "web_search"):
        return
    if row.get("partial"):
        return
    if row.get("tool") in INTERPRETIVE_READERS:
        return
    yield row.get("text", "")


def prompt_provenance(row: dict) -> dict:
    """Send verbatim excerpts once, retaining offsets separately for audit."""
    details = row.get("provenance") or {}
    spans = details.get("source_spans")
    if spans and row.get("text") == "\n[…]\n".join(span["text"] for span in spans):
        offsets = [{k: v for k, v in span.items() if k != "text"} for span in spans]
        return dict(details, source_spans=offsets)
    return details
