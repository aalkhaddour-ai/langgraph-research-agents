"""Ground the investigation handoff and any first answer assembled from readings."""

from ..memory.citations import INTERPRETIVE_READERS, anchor, literal_texts
from ..tools.contracts import InvestigationConclusion, StrictInput
from ..tools.failures import source_key
from .planning.requirements import eligible_reading, reading_sources, unresolved_sources


def support_issue(state: dict, conclusion: InvestigationConclusion) -> str:
    """Check proposed references while the investigator can still repair them."""
    if conclusion.evidence_status == "insufficient":
        return "Resolve the material gap or report why further investigation is blocked."
    references = set(conclusion.supporting_observations)
    if not references:
        return ""
    observations = state["memory"].get_observations(references, evidence_only=True)
    usable = {item.id for item in observations if item.kind == "fact"
              and not item.provenance.get("opaque") and not item.provenance.get("provisional")
              and item.provenance.get("scope") not in {"catalog", "receipt", "search"}}
    if references != usable:
        return ("Cite only active factual observation IDs in the conclusion. "
                "Correct the references or gather the missing evidence before proposing again.")
    return ""


def can_retain_conclusion(state: dict, context: dict) -> bool:
    """Require a current, independently attributable director conclusion after a disrupted selection.

    An archived proposal without an explicit assessment is still usable in a
    completed selection. It cannot authorize its own emergency fallback.
    """
    conclusion = context.get("conclusion") or {}
    if (not context.get("proposal") or context.get("attempts")
            or conclusion.get("evidence_status") not in {"sufficient", "qualified"}
            or not conclusion.get("justification", "").strip()):
        return False
    references = set(conclusion["supporting_observations"])
    receipt = context.get("audited_program") or {}
    linked = references.union(receipt.get("references", ()),
                              (link["evidence_id"] for link in context.get("source_matches", ())))
    items = state["memory"].get_observations(linked, evidence_only=True) if linked else []
    if ({item.id for item in items} != linked
            or any(item.coverage.get("complete") is False or item.kind != "fact"
                   or item.provenance.get("provisional") for item in items)):
        return False
    # A missing selector cannot resolve an unaddressed warning. Limit this
    # check to the support actually used for the proposed answer.
    if (any(item.uncertainty.strip() for item in items)
            and not any(note.strip() for note in conclusion.get("remaining_uncertainties", ()))):
        return False
    if receipt:
        return receipt["answer"] == context["proposal"] and not receipt.get("concern")
    if not references or not context.get("allow_best_effort"):
        return False
    if supports_proposal(state, context):
        return True
    # A calculation on givens can provide support without a separate reading.
    from .review.evidence import _calculated_answer, _valid_calculation

    return any(row["id"] in references and _valid_calculation(row)
               and row["provenance"].get("assignment_scope", "question") == "question"
               and not row.get("subgoal_id")
               and _calculated_answer(row["text"], state["question"], state["plan"]) == context["proposal"]
               for row in context.get("evidence", ()))


def supports_proposal(state: dict, context: dict) -> bool:
    """Residual uncertainty may qualify a grounded answer. Never waive a required input."""
    conclusion = context.get("conclusion")
    if not context.get("proposal") or not conclusion:
        return False
    requirements = state.get("requirements") or {}
    if requirements.get("program") or context.get("audited_program"):
        # The checked program result has its own admission policy.
        return False
    references = set(conclusion["supporting_observations"])
    references.update(link["evidence_id"] for link in context.get("source_matches", ()))
    if not references:
        return False
    memory = state["memory"]
    items = memory.get_observations(references, evidence_only=True)
    readings = [memory.context.row(item) for item in items if item.kind == "fact"
                and eligible_reading(item.provenance, requirements.get("evidence_need"))]
    return bool(readings) and not unresolved_sources(state, snapshot={"evidence": readings})


def interpretation_groups(state: dict, context: dict) -> list[list[str]]:
    """Group original interpretations by input, including a single cited reading.

    A reader can draw an inference at odds with its own details. A recall,
    stale revision or partial operation cannot create a separate interpretation.
    These IDs authorize comparing descriptions, never quoting the source.
    """
    requirements = state.get("requirements") or {}
    if (not context.get("proposal") or not context.get("allow_best_effort")
            or context.get("attempts") or context.get("audited_program") or context.get("calculation")
            or any(requirements.get(key) for key in ("program", "arithmetic", "named_sources", "web_search"))
            or requirements.get("evidence_need") == "properties"):
        return []
    cited = set(context.get("conclusion", {}).get("supporting_observations", ()))
    if not cited:
        return []
    groups: dict[tuple[str, str], dict[str, str]] = {}
    for item in state["memory"].get_observations(evidence_only=True):
        data = item.provenance
        if (item.kind != "fact" or item.tool not in INTERPRETIVE_READERS
                or not data.get("origin_id") or not data.get("content_id")
                or data.get("scope") or data.get("excerpt_of") or data.get("measurement")
                or data.get("result_support") or data.get("discovered_by")
                or item.coverage.get("complete") is False or not eligible_reading(data, "content")):
            continue
        if "correction_readings" in context and item.id not in context["correction_readings"]:
            continue
        readings = groups.setdefault((data["origin_id"], data["content_id"]), {})
        # Identical reports add no corroboration. Keep the ID the investigator used.
        reading = item.raw_result_id or item.text
        if reading not in readings or (item.id in cited and readings[reading] not in cited):
            readings[reading] = item.id
    return [list(readings.values()) for readings in groups.values() if cited.intersection(readings.values())]


def set_interpretation_options(context: dict, groups: list[list[str]]) -> None:
    """Offer only the comparisons that can be grounded in the current request.

    Size the request with the original groups, then keep the visible IDs.
    A shortened view of a completed reading can establish a visible detail.
    It cannot establish the contents of omitted passages.
    """
    if not groups:
        return
    context.pop("cited_interpretations", None)
    context.pop("comparable_readings", None)
    if "evidence" in context:
        visible = {row["id"] for row in context["evidence"] if row.get("text", "").strip()}
        groups = [[ref for ref in group if ref in visible] for group in groups]
    cited = set(context["conclusion"]["supporting_observations"])
    if available := [ref for group in groups for ref in group if ref in cited]:
        context["cited_interpretations"] = available
    if comparable := [group for group in groups if len(group) > 1 and cited.intersection(group)]:
        context["comparable_readings"] = comparable


class ReadingContrast(StrictInput):
    """An observed detail, the claim it contradicts and the decisive difference."""

    preferred_id: str
    preferred_excerpt: str
    competing_id: str
    competing_excerpt: str
    difference: str


def supported_contrast(context: dict, contrast: ReadingContrast | None) -> bool:
    """Validate visible support without treating a justification as new evidence."""
    if not contrast or not contrast.difference.strip():
        return False
    preferred_id, competing_id = contrast.preferred_id, contrast.competing_id
    cited = context.get("cited_interpretations", ())
    texts = {row["id"]: row["text"] for row in context.get("evidence", ())}
    if competing_id == "conclusion" or preferred_id == competing_id:
        if preferred_id not in cited:
            return False
        if competing_id == "conclusion":
            texts[competing_id] = context["conclusion"]["justification"]
    else:
        references = {preferred_id, competing_id}
        groups = context.get("comparable_readings", ())
        if competing_id not in cited or not any(references.issubset(group) for group in groups):
            return False

    preferred, competing = contrast.preferred_excerpt.strip(), contrast.competing_excerpt.strip()
    if any(len(part.splitlines()) != 1 or part == "…" for part in (preferred, competing)):
        return False
    if preferred.casefold().split() == competing.casefold().split():
        return False
    preferred_start = anchor(texts.get(preferred_id, ""), preferred)
    competing_start = anchor(texts.get(competing_id, ""), competing)
    if preferred_start is None or competing_start is None:
        return False
    # One passage cannot serve as both the supporting detail and the disputed claim.
    return (preferred_id != competing_id or preferred_start + len(preferred) <= competing_start
            or competing_start + len(competing) <= preferred_start)


class SynthesisInput(StrictInput):
    """One exact passage used to derive a first answer after the investigation stops."""

    reference: str
    quote: str


def synthesis_sources(state: dict, reading_ids: list[str]) -> list[list[str]]:
    """Each mandatory input needs a cited reading. Omit this option if any is absent."""
    requirements = state.get("requirements") or {}
    if not reading_ids or requirements.get("program") or requirements.get("named_sources"):
        return []
    items = state["memory"].get_observations(reading_ids, evidence_only=True)
    sources = {item.id: reading_sources(item.provenance, item.files, item.urls) for item in items}
    groups = [[ref for ref, keys in sources.items() if source_key(source) in keys]
              for source in requirements.get("required_sources", ())]
    if requirements.get("web_search"):
        groups.append([item.id for item in items if item.urls and item.provenance.get("discovered_by") == "web_search"])
    return groups if all(groups) else []


def supported_synthesis(context: dict, inputs: list[SynthesisInput]) -> bool:
    """Check provenance and quote boundaries. The model remains responsible for the inference."""
    groups = context.get("synthesis_sources")
    if not groups or context.get("proposal") or context.get("attempts"):
        return False
    rows = {row["id"]: row for row in context.get("evidence", [])
            if row["id"] in context.get("correction_readings", ())}
    cited = {item.reference for item in inputs}
    if not all(cited.intersection(group) for group in groups):
        return False
    passages = {(item.reference, item.quote.strip()) for item in inputs}
    return len(passages) >= 2 and all(
        ref in rows and any(anchor(text, quote) is not None for text in literal_texts(rows[ref]))
        for ref, quote in passages)
