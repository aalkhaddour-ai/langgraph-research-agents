"""Distinguish literal question excerpts from observations of an attached source."""

from pydantic import Field

from ...memory.authority import direct_reading
from ..contracts import FactCheck, question_contains


class DocumentCitation(FactCheck):
    """Keep the original attribution for the host's audit, outside the model schema."""

    original_quotes: list[str] = Field(exclude=True)


def _direct_extraction(row: dict, snapshot: dict) -> bool:
    """Only a currently visible, complete extraction can justify moving a citation."""
    ref = row["id"]
    details = row.get("provenance") or {}
    if (ref in snapshot.get("non_evidence", ())
            or ("shown" in snapshot and ref not in snapshot["shown"])
            or ("available" in snapshot and snapshot["available"].get(ref) != row.get("revision", 1))):
        return False
    if (row.get("kind", "fact") != "fact" or row.get("coverage", {}).get("complete") is False
            or row.get("status", "success") != "success"
            or any(row.get(key) for key in ("failed", "error", "guidance", "partial", "inactive_reason",
                                           "uncertainty", "omitted_details"))
            or details.get("computation")
            or details.get("requested_page") is False or details.get("scope") not in (None, "content")):
        return False
    return bool(row.get("files") or row.get("urls")) and direct_reading(row.get("tool", ""), details)


def check_given(check: FactCheck, question: str, snapshot: dict,
                cited: set[str]) -> tuple[DocumentCitation | None, str]:
    """Keep question quotes, relabel exact source quotes, or explain a citation error."""
    guidance = "Use literal question excerpts for given and cite source observations as evidence."
    quotes = check.references
    in_question = [question_contains(question, quote) for quote in quotes]
    if quotes and all(in_question):
        return None, ""
    if not quotes or any(in_question):
        return None, guidance
    # Do not let a number, part of a word or a phrase inside a negation stand
    # for the entire premise. Every excerpt must identify the same source.
    if any(len(quote.split()) < 2 for quote in quotes):
        return None, guidance
    occurrences = {quote: [] for quote in quotes}
    for row in snapshot.get("evidence", ()):
        if _direct_extraction(row, snapshot):
            for line in row.get("text", "").splitlines():
                if line in occurrences:
                    occurrences[line].append(row["id"])
    matches = sorted({ref for ids in occurrences.values() for ref in ids})
    if len(matches) != 1 or matches[0] not in cited or any(len(ids) != 1 for ids in occurrences.values()):
        hint = " Check matching excerpts in " + ", ".join(matches) + "." if matches else ""
        return None, guidance + hint
    return DocumentCitation(fact=check.fact, basis="evidence", references=matches,
                            original_quotes=quotes), ""
