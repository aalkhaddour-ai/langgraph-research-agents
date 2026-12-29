"""Decision-relevant events, task findings and explicit outcomes of operations."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from ..tools.contracts import ScopedCandidate
    from .store import EvidenceStore

Status = Literal["success", "failure", "blocked"]
FindingKind = Literal["fact", "hypothesis", "contradiction", "gap"]


@dataclass(frozen=True)
class WorkflowEvent:
    """An operation affecting the workflow, whether or not it produced evidence."""

    id: str
    operation: str
    status: Status
    step: int
    subgoal_id: str | None
    input_refs: tuple[str, ...]
    artifact_ids: tuple[str, ...]
    observation_ids: tuple[str, ...]
    failure: dict | None
    coverage: dict
    uncertainty: str
    resolves: tuple[str, ...] = ()
    previous_event_id: str | None = None
    raw_result_id: str | None = None


class _RecordedText:
    """Hold only a catalog reference when the result exceeds one retrieval page."""

    @property
    def text(self) -> str:
        if self.raw_result_id:
            return self._store.read(self.raw_result_id).decode("utf-8")
        return self._inline


def audited_subgoal(provenance: dict, subgoal_id: str | None) -> bool:
    """Only an approved computation for a named target can support a dependent task."""
    proof = provenance.get("computation") or {}
    audit = proof.get("audit") or {}
    assignment = provenance.get("assignment") or proof.get("assignment")
    if assignment and (assignment.get("scope") != "subgoal" or assignment.get("subgoal_id") != subgoal_id):
        return False
    return bool(subgoal_id and audit.get("approved") is True and not audit.get("issues")
                and not (proof.get("failed") or proof.get("error") or proof.get("provisional")
                         or provenance.get("provisional")))


@dataclass(frozen=True)
class Observation(_RecordedText):
    """One finding. Revision links survive even after the finding leaves active use."""

    id: str
    tool: str
    _inline: str = field(repr=False)
    _store: "EvidenceStore" = field(repr=False, compare=False)
    files: tuple[str, ...] = ()
    urls: tuple[str, ...] = ()
    provenance: dict = field(default_factory=dict)
    event_ids: tuple[str, ...] = ()
    subgoal_id: str | None = None
    kind: FindingKind = "fact"
    coverage: dict = field(default_factory=dict)
    uncertainty: str = ""
    raw_result_id: str | None = None
    revision: int = 1
    supersedes: str | None = None
    inactive_reason: str = ""

    @property
    def evidence(self) -> bool:
        return not self.inactive_reason and self.kind in ("fact", "contradiction")

    # Older trace consumers inspect these on a mixed stream of results and findings.
    failed = guidance = False
    error = None


@dataclass(frozen=True)
class OperationResult(_RecordedText):
    """What a single call actually returned, independent of subsequent memory updates."""

    id: str
    event_id: str
    tool: str
    status: Status
    _inline: str = field(repr=False)
    _store: "EvidenceStore" = field(repr=False, compare=False)
    artifact_ids: tuple[str, ...]
    observation_ids: tuple[str, ...]
    urls: tuple[str, ...]
    provenance: dict
    coverage: dict
    uncertainty: str
    failure: dict | None
    guidance: bool
    subgoal_id: str | None = None
    supporting: bool = False
    candidate: "ScopedCandidate | None" = None
    raw_result_id: str | None = None
    requested_task: str = ""  # The focused reader question or expression, never executable code.

    @property
    def files(self) -> tuple[str, ...]:
        return self.artifact_ids

    @property
    def failed(self) -> bool:
        return self.status != "success"

    @property
    def error(self) -> dict | None:
        return self.failure

    @property
    def evidence(self) -> bool:
        """A search report may link findings without being a finding itself."""
        return self.supporting and self.id in self.observation_ids and not self.failed and not self.guidance
