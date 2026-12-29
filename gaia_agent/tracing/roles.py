"""Display model roles without changing the request names used for replay."""

from collections import Counter
from collections.abc import Mapping, Sequence

# Only reporting translates archived request IDs. New requests use their role directly.
_RECORDED_NAMES = {
    "assistant": "director", "investigator": "delegated_researcher",
    "compiler": "code_writer", "evaluator": "answer_evaluator", "final_selection": "final_decision",
}


def require_current_role(role: str) -> None:
    """Avoid interpreting a retired reviewer name as an unrestricted custom reader."""
    if role in _RECORDED_NAMES:
        raise ValueError(f"Use {_RECORDED_NAMES[role]!r} for the retired role {role!r}.")


def request_role(receipt: Mapping) -> str:
    """Older receipts cannot distinguish an ordinary assistant turn from a final decision."""
    return receipt.get("model_role") or receipt["role"]


def model_role_counts(calls_by_role: Mapping[str, int]) -> dict[str, int]:
    """The run budget already separates final decisions, including their retries."""
    counts = Counter()
    for role, count in calls_by_role.items():
        counts[_RECORDED_NAMES.get(role, role)] += count
    return dict(counts)


def retry_roles(retries: Sequence[str], calls_by_role: Mapping[str, int]) -> list[str]:
    """Only retries of the same selection can follow the first final request."""
    final_retries = max(0, calls_by_role.get("final_decision", 0) - 1)
    names = [_RECORDED_NAMES.get(role, role) for role in retries]
    for index in range(max(0, len(names) - final_retries), len(names)):
        if names[index] == "director":
            names[index] = "final_decision"
    return names
