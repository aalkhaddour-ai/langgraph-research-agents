"""Private per-operation diagnostics, never included in the reasoning context."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExecutionTrace:
    """Timing and retry counts associated with one recorded workflow operation."""

    event_id: str
    operation: str
    duration_seconds: float
    model_requests: int = 0
    retries: int = 0
