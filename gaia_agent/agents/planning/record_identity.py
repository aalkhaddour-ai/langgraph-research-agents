"""Check titles, record labels and publisher credits against original excerpts."""

import calendar
import re

from ...memory.citations import _cuts_token, anchor
from .contracts import RecordGroup


LINK = re.compile(r"https?://[^\s<>]+", re.I)
QUOTE_STYLES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def literal_phrase(text: str) -> str:
    """Keep word order and punctuation. Only spacing and quote styles may vary."""
    return r"\s+".join(map(re.escape, text.translate(QUOTE_STYLES).split()))


def title_pattern(name: str) -> re.Pattern:
    """Keep both ends of a name intact, including a numeric edition or version."""
    prefix = r"(?<!\w)(?<!\d\.)" if name[:1].isdigit() else r"(?<!\w)"
    suffix = r"(?!\w|\.\d)" if name[-1:].isdigit() else r"(?!\w)"
    return re.compile(prefix + literal_phrase(name) + suffix, re.I)


def _identifying_terms(text: str) -> set[str]:
    excluded = {"the", "and", "for", "from", "with", "that", "this", "read", "find", "use",
                "using", "look", "consult", "according", "available", "published", "posted"}
    return set(re.findall(r"\b[^\W\d_]{3,}\b", text.casefold())) - excluded


def _shared_terms(description: str, quote: str) -> set[str]:
    return _identifying_terms(description).intersection(re.findall(r"\w+", LINK.sub("", quote.casefold())))


def possessives(text: str) -> str:
    """Compare s' and 's inside an anchored clause without moving any span boundaries."""
    return re.sub(r"(?<=\w)([sS])'(?=\W|$)", r"'\1", text.translate(QUOTE_STYLES))


def reading_titles(name: str, text: str):
    """Keep title and qualifier in the same literal excerpt, excluding addresses."""
    content = LINK.sub("\0", possessives(text))
    for match in title_pattern(possessives(name)).finditer(content):
        yield content, match


def source_title_in(name: str, text: str) -> bool:
    """Check identity in a reading separately from locating the caller's instruction."""
    return bool(name.strip() and any(reading_titles(name, text)))


_WORD = r"[^\W\d_]{3,}"
_NUMBERED_WORD = re.compile(rf"(?P<word>{_WORD})(?:-|\s+)(?P<number>[1-9][0-9]*)")
_WORD_PREFIX = re.compile(rf"(?<![\w‐‑/-])({_WORD})-\Z")
_LITERAL_LABELS = {
    "version", "ver", "edition", "revision", "rev", "release", "year", "month", "day", "sept",
    *(month.casefold() for month in calendar.month_name),
    *(month.casefold() for month in calendar.month_abbr),
}


def _whole_record(text: str, match: re.Match) -> bool:
    """Keep the other components of a quantity, range, compound code or date out of an ID."""
    start, end = match.span()
    if _cuts_token(text, end) or re.match(r"[-‐‑/⁄∕%°]|[–—:±+−]\d", text[end:end + 2]):
        return False
    # A planner can supply the name and number as two separate identifiers.
    # In that case the hyphen may belong to a record, never to a minus sign.
    if start and text[start - 1] == "-" and re.fullmatch(r"[1-9][0-9]*", match[0]):
        prefix = _WORD_PREFIX.search(text, 0, start)
        return bool(prefix and prefix[1].casefold() not in _LITERAL_LABELS)
    if start and text[start - 1] in "-‐‑/":
        return False
    return not _cuts_token(text, start)


def identifier_in(term: str, quote: str) -> bool:
    """Match a described ID such as 'Beacon 27' or 'Beacon-27' inside one original quote.

    Only the word-to-integer separator can vary. Never normalize the quotation,
    a literal title, a longer clause, a letter code, or a signed quantity.
    """
    record = _NUMBERED_WORD.fullmatch(term.strip())
    if record and record["word"].casefold() not in _LITERAL_LABELS:
        spellings = (record["word"] + separator + record["number"] for separator in (" ", "-"))
    elif re.fullmatch(r"[+−-]?\d+", term.strip()):
        spellings = (term,)
    else:
        return source_title_in(term, quote)

    return any(_whole_record(text, match) for spelling in spellings
               for text, match in reading_titles(spelling, quote))


def quoted_passage(material, identity_quote: str) -> str:
    """Locate a single unbroken quotation in the original reading."""
    quote = " ".join(identity_quote.split())
    return quote if quote and any(anchor(" ".join(text.split()), quote) is not None
                                  for text in material) else ""


def _publisher_credit(row: dict, material: tuple[str, ...]) -> str:
    """Only use a separately selected and anchored credit in this same reading."""
    data = row.get("provenance") or {}
    credit = data.get("publisher_quote", "")
    if not credit or not data.get("source_spans") or re.search(r"https?://", credit, re.I):
        return ""
    return quoted_passage(material, credit)


def matching_groups(source: str, groups: list[RecordGroup], quote: str, row: dict, material: tuple[str, ...]) -> set[int]:
    """Use one matcher for citation admission and the director's recovery message."""
    credit = _publisher_credit(row, material)
    return {index for index, group in enumerate(groups) if _matches_record(source, group, quote, credit)}


def _matches_record(source: str, group: RecordGroup, quote: str, publisher: str = "") -> bool:
    """Distinguish records sharing a description without inventing a combined title."""
    if not quote or not group:
        return False
    if isinstance(group, dict):
        terms = [group["key"], *group["qualifiers"]]
        if not all(identifier_in(term, quote) for term in terms):
            return False
        # A separate masthead may establish only the declared issuing name.
        issuer = group.get("publisher")
        if issuer and source_title_in(issuer, quote):
            terms.append(issuer)
        elif issuer:
            if not source_title_in(issuer, publisher):
                return False
            source = ""  # The record must remain distinctive without that credit.
    else:
        # Legacy recordings had no key or publisher field. Retain their one
        # detached nonnumeric term rule without extending it to new plans.
        terms = group
        absent = [term for term in terms if not identifier_in(term, quote)]
        if absent:
            if (len(absent) != 1 or re.search(r"\d", absent[0])
                    or not source_title_in(absent[0], publisher)):
                return False
            terms = [term for term in terms if term != absent[0]]
            source = ""
    # A bare year or ID alone cannot identify the record. Require either
    # multiple distinctive terms or a named entity and its distinguishing ID.
    labels = " ".join(terms)
    if _shared_terms(labels, quote) and re.search(r"\d", labels):
        return True
    return len(_shared_terms(source + " " + labels, quote)) >= 2


def identifies_work(requirements, source, material, identity_quote):
    """Check an exact title or a grounded descriptor in one actual reading.

    Titles must be intact. An untitled work can be described differently by
    the caller and the publisher. Require a literal identifying passage with
    common identifying terms and intact numbers, leaving entailment to review.
    """
    if any(source_title_in(source, text) for text in material):
        return True
    if source not in requirements.get("described_sources", ()) or not identity_quote.strip():
        return False
    quote = quoted_passage(material, identity_quote)
    if not quote:
        return False
    identifiers = re.findall(r"\b\w*\d\w*(?:[./-]\w+)*\b", source)
    if not all(source_title_in(identifier, quote) for identifier in identifiers):
        return False
    shared = _shared_terms(source, quote)
    return len(shared) >= 2 or bool(len(_identifying_terms(source)) == 1 and shared and identifiers)
