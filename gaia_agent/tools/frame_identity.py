"""Reconcile visual descriptions across a clip without changing when they were seen."""

from ..models import BudgetExhausted



def original_rows(previous):
    """Rebuild the observation layer for a follow-up. Never classify earlier predictions."""
    catalog = previous.get("identification", {}).get("features", [])
    for row in previous["frames"]:
        if "visible_refs" not in row:
            yield row
            continue
        yield dict(_source(row),
                   labels=[catalog[i - 1] for i in row["visible_refs"]],
                   uncertain=[catalog[i - 1] for i in row["uncertain_refs"]])


def _source(row):
    """Keep the original image address across identification and subsequent rechecks."""
    return {key: row[key] for key in ("frame_id", "seconds", "note", "image_id") if key in row}


def _examples(rows, limit=16):
    """Prefer new features and co-occurrences, then spread ties across the recording."""
    remaining = {row["seconds"]: set(row["visible_refs"] + row["uncertain_refs"]) for row in rows}
    remaining = {t: ids for t, ids in remaining.items() if ids}
    chosen, seen = [], set()
    while remaining and len(chosen) < limit:
        def rank(t):
            ids = remaining[t]
            distance = min((abs(t - other) for other in chosen), default=0)
            # Reserve alternating slots for co-occurrences that could change
            # the result even if the individual features are already known.
            if len(chosen) % 2:
                return len(ids), distance, len(ids - seen)
            return len(ids - seen), distance, len(ids)

        best = max(remaining, key=rank)
        seen.update(remaining.pop(best))
        chosen.append(best)
    return sorted(chosen)


def identify_frames(models, brief, observations, *, guide=()):
    """Return canonical Python inputs and the evidence linking each label to actual pixels.

    Only the model decides equivalence and scope. The host checks complete assignment
    and preserves every occurrence, timestamp and visibility constraint.
    """
    refs = {}

    def encode(descriptors):
        return [refs.setdefault(s, len(refs) + 1) for s in descriptors]

    rows = [dict(_source(r),
                 visible_refs=encode(r["labels"]), uncertain_refs=encode(r["uncertain"]))
            for r in observations]
    examples = _examples(rows)
    proof = dict(features=list(refs), examples=examples, groups=[], checks=[], guide=list(guide))
    identities = {}
    if refs:
        # Class discovery and name alignment need one call each before computation.
        if not models.available(reserve=5):
            return [], dict(proof, error="identity_budget")
        descriptors = {i: text for text, i in refs.items()}
        catalog = dict(descriptors=descriptors, guide=guide)
        query = {key: brief[key] for key in ("unit", "grouping")}
        try:
            reply = models.identify_frames(query, catalog)
        except BudgetExhausted:
            return [], dict(proof, error="identity_budget")
        # Validate even adapter-provided results before allowing a computation.
        assigned = [i for group in reply.groups for i in group.refs]
        if sorted(assigned) != list(refs.values()) or not all(g.label.strip() for g in reply.groups):
            return [], dict(proof, error="invalid_identity_map")
        proof.update(reply.model_dump())
        identities = {i: group for group in reply.groups for i in group.refs}

    for row in rows:
        row.update(labels=[], uncertain=[])
        for field in ("visible_refs", "uncertain_refs"):
            for i in row[field]:
                group = identities[i]
                if group.status != "excluded":
                    sure = field == "visible_refs" and group.status == "confirmed"
                    row["labels" if sure else "uncertain"].append(group.label.strip())

    return rows, proof
