"""Bind semantic verdicts to this task and this independent view of its evidence."""

from ..contracts import Assessment, ReviewGround, question_contains
from ..formatting import planned_answer


INVALID_BASIS = "Invalid review basis: "


def _invalid(review: Assessment, problem: str) -> Assessment:
    """A defective audit supports neither approval nor imposing a new task requirement."""
    # Keep the raw reply in the trace, never forward its unsupported rules as recovery instructions.
    return review.model_copy(update=dict(
        sufficient=False, semantic_status="unsupported", objection="attribution", grounds=[],
        gaps=INVALID_BASIS + problem, contradictions="", confidence="low", grade="weak", support="",
        next_check="Check the requested result against the task and cited facts without adding requirements."))


def _grounded(ground: ReviewGround, snapshot: dict, cited: set[str]) -> bool:
    """Python checks reference identity. The reviewer must explain entailment and relevance."""
    if not all(text.strip() for text in (ground.requirement, ground.justification, ground.impact)):
        return False
    references = set(ground.references)
    linked = references & cited
    evidence = {row["id"]: row for row in snapshot.get("evidence", ())
                if row["id"] in linked and not row.get("failed") and not row.get("guidance")
                and not row.get("inactive_reason") and not row.get("omitted_details")
                and not row["provenance"].get("provisional")
                and row["provenance"].get("scope") not in {"catalog", "receipt", "search"}}
    sources = [snapshot["question"], *(row["text"] for row in evidence.values()
                                      if row["provenance"].get("task_instruction_source"))]
    observed = set(evidence)
    if snapshot.get("code") and snapshot.get("facts") and "facts" in references:
        observed.add("facts")
    quotes = references - observed
    if not references or any(not any(question_contains(text, quote) for text in sources) for quote in quotes):
        return False
    if ground.origin == "explicit":
        return bool(quotes)
    if ground.origin == "evidence":
        return bool(observed)
    return True


def _compare_readings(review: Assessment, snapshot: dict, plan: dict) -> Assessment:
    """Only material, unresolved differences should send the director back for evidence."""
    readings = review.interpretations
    if not readings:
        if review.semantic_status == "ambiguous" or any(
                item.origin == "interpretation" and item.disposition == "blocks" for item in review.grounds):
            return _invalid(review, "Identify the competing readings and how the requested result changes.")
        return review
    if (len({" ".join(item.reading.split()).casefold() for item in readings}) < 2
            or any(not item.reading.strip() or not item.justification.strip() for item in readings)):
        return _invalid(review, "Give distinct plausible readings and their factual bases.")
    answers = [planned_answer(item.answer, snapshot["question"], plan) if item.answer.strip() else ""
               for item in readings]
    preferred = [i for i, reading in enumerate(readings) if reading.preferred]
    if not all(answers) or len(set(answers)) != 1:
        if len(preferred) != 1 or not answers[preferred[0]]:
            if review.semantic_status == "contradicted":
                return review
            choices = " / ".join(item.reading for item in readings)
            gap = "Plausible readings leave the requested result unresolved: " + choices
            check = f"Check which reading the task or source establishes ({choices}), then compare the results."
            if review.semantic_status == "ambiguous" and review.next_check.strip():
                check = f"{review.next_check.strip()} Compare {choices}."
            if review.sufficient:
                review.grounds.append(ReviewGround(
                    disposition="blocks", requirement="Resolve the requested result.", origin="interpretation",
                    references=list(dict.fromkeys(ref for g in review.grounds if g.origin != "preference"
                                                  for ref in g.references)),
                    justification=gap, impact="The answer depends on the unresolved reading."))
            return review.model_copy(update=dict(
                semantic_status="ambiguous", sufficient=False, objection="comparison", gaps=gap,
                next_check=check))
        index = preferred[0]
        selected = readings[index]
        if review.sufficient and not any(g.origin == "interpretation" and g.disposition == "supports"
                                         for g in review.grounds):
            return _invalid(review, "Ground the stronger interpretation in the task or cited evidence.")
        review.concerns.append(f"Preferred reading: {selected.reading}. {selected.justification}")
    else:
        index = 0
    if review.sufficient and answers[index] != planned_answer(snapshot["candidate"], snapshot["question"], plan):
        return _invalid(review, "The supported interpretation does not yield this candidate.")
    if review.semantic_status == "ambiguous":
        return _invalid(review, "Show how the unresolved distinction changes the requested result.")
    return review


def check_basis(review: Assessment, snapshot: dict, plan: dict) -> Assessment:
    """Check affirmative and adverse reasons symmetrically. Never infer approval from a bad objection."""
    if review.grounds is None:
        if review.interpretations or ("semantic_status" in review.model_fields_set
                                      and "grounds" not in review.model_fields_set):
            return _invalid(review, "Give the basis of the semantic verdict.")
        return review  # A null field is reserved for archived decisions.
    cited = set(review.supporting_evidence)
    for reason in review.grounds:
        if reason.origin == "preference":
            if reason.disposition != "qualifies":
                return _invalid(review, "A preference alone cannot decide the result.")
            continue
        if not _grounded(reason, snapshot, cited):
            return _invalid(review, "Cite the actual task words or relevant observations and explain their impact.")
    blocking = [g for g in review.grounds if g.disposition == "blocks"]
    if review.sufficient and (blocking or review.gaps.strip() or review.contradictions.strip()):
        return _invalid(review, "Resolve material objections before accepting the candidate.")
    required = "supports" if review.sufficient else "blocks"
    if not any(reason.disposition == required for reason in review.grounds):
        return _invalid(review, "Give a grounded reason for the verdict, including its effect on the result.")
    if blocking and not (review.gaps.strip() or review.contradictions.strip()):
        detail = " ".join(f"{r.requirement}: {r.impact}" for r in blocking)
        if review.semantic_status == "contradicted":
            review.contradictions = detail
        else:
            review.gaps = detail
    return _compare_readings(review, snapshot, plan)
