"""Check one bounded comparison without relying on a particular score unit."""



def _comparison_rows(facts):
    """Read one report without mixing or choosing between competing measurements."""
    checks = facts.get("checks") if isinstance(facts, dict) else None
    # A host adapter may already have wrapped the solver's validation record.
    if isinstance(checks, dict) and set(checks) == {"checks"}:
        checks = checks["checks"]
    if not isinstance(checks, dict) or "checks" in checks:
        return []
    basis = checks.get("score_basis")
    # The independent setup check still verifies direction, units and neutral zero.
    descriptions = basis.values() if isinstance(basis, dict) else [basis]
    if not any(isinstance(v, str) and v.strip() for v in descriptions):
        return []
    rows = checks.get("comparisons")
    return rows if isinstance(rows, list) else []


def stable_comparison(facts, answer):
    """Require the same positive winner with a relative lead at every work limit."""
    rows = _comparison_rows(facts)
    if len(rows) < 3:
        return False
    last = 0
    for row in rows:
        if not isinstance(row, dict) or row.get("choice") != answer:
            return False
        budget, best, second = (row.get(k) for k in ("budget", "score", "runner_up"))
        if any(type(n) not in (int, float) or not -1e100 < n < 1e100 for n in (budget, best, second)):
            return False
        # A change of units multiplies both scores by the same positive factor.
        # Doubling the runner-up avoids rounding a large integer winner to float.
        if budget <= last or best <= 0 or 2 * second > best:
            return False
        last = budget
    return True
