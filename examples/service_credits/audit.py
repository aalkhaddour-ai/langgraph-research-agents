"""Example code writer output. The workspace provides the answer helper."""


def solve(inputs):
    """Return March's credit and a record of how each export row was handled."""
    import csv
    from datetime import datetime, timedelta

    with open(inputs["files"][inputs["attachment"]["id"]], newline="") as stream:
        rows = list(csv.DictReader(stream))

    fee, cap_percent = 2400, 12
    targets = {"P1": (15, 5), "P2": (60, 2)}  # Minutes allowed, credit percentage
    seen, audit, credits = set(), [], {}
    for row in rows:
        ticket = row["incident_id"]
        start = datetime.fromisoformat(row["opened_utc"])
        elapsed = datetime.fromisoformat(row["first_engineer_reply_utc"]) - start
        minutes, rate = targets[row["priority"]]
        if ticket in seen:
            decision = "duplicate"
        elif (start.year, start.month) != (2026, 3):
            decision = "outside March"
        elif row["planned_maintenance"] == "yes":
            decision = "planned maintenance"
        elif elapsed <= timedelta(minutes=minutes):
            decision = "on time"
        else:
            credits[ticket] = fee * rate // 100
            decision = f"credit USD {credits[ticket]}"
        seen.add(ticket)
        audit.append([ticket, str(elapsed), decision])

    total = sum(credits.values())
    capped = min(total, fee * cap_percent // 100)
    summary = f"{', '.join(credits)}. USD {total} before cap and USD {capped} after."
    return answer(summary, facts={"audit": audit, "before": total, "after": capped})
