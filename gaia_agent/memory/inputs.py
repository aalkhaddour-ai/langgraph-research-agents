"""Normalize caller-authorized inputs once, before planning or dispatch."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .store import Artifact, EvidenceStore

# These caller-assigned roles designate task material even when the question omits a locator.
TASK_ROLES = frozenset({"instructions", "question", "task"})


@dataclass(frozen=True)
class ArtifactReference:
    """One position in the caller's ordered list. Authoritative premises remain scoped."""

    artifact_id: str
    role: str = "input"
    instructions: str = ""
    required: bool = False
    authoritative: bool = False

    def __post_init__(self):
        if not all(isinstance(value, str) and value.strip() for value in (self.artifact_id, self.role)):
            raise ValueError("Each attachment needs an artifact ID and an input role.")
        if not isinstance(self.instructions, str) or type(self.required) is not bool or type(self.authoritative) is not bool:
            raise ValueError("Use text instructions and explicit boolean input policies.")


Attachment = ArtifactReference | Artifact | str | Mapping


def _reference(value: Attachment) -> ArtifactReference:
    if isinstance(value, ArtifactReference):
        return value
    if isinstance(value, Artifact):
        return ArtifactReference(value.id)
    if isinstance(value, str):
        return ArtifactReference(value)
    if isinstance(value, Mapping):
        fields = dict(value)
        if "id" in fields and "artifact_id" not in fields:
            fields["artifact_id"] = fields.pop("id")
        return ArtifactReference(**fields)
    raise TypeError("Use an artifact ID, unambiguous filename or ArtifactReference.")


def prepare_inputs(store: EvidenceStore | None = None, *, file_id: str | None = None,
                   attachments: Sequence[Attachment] | None = None, filename: str | None = None,
                   temp_parent: str | Path | None = None) -> tuple[EvidenceStore, list[dict]]:
    """Return a fresh authorized catalog and ordered, lightweight attachment summaries."""
    if file_id is not None and attachments is not None:
        raise ValueError("Use either file_id or attachments.")
    if attachments is not None and (isinstance(attachments, (str, bytes)) or not isinstance(attachments, Sequence)):
        raise TypeError("Use an ordered collection of input references.")
    if attachments is None:
        single = file_id if file_id is not None else filename
        attachments = [single] if single else []
    if store is None:
        if attachments:
            raise ValueError("An input reference requires a supplied evidence store.")
        return EvidenceStore(temp_parent=temp_parent), []

    summaries = []
    for position, value in enumerate(attachments):
        ref = _reference(value)
        key = ref.artifact_id
        if not key.startswith("file_"):
            key = store.resolve_name(key)
        artifact = store.get(key)
        summaries.append(dict(artifact.summary(), position=position, origin="supplied", role=ref.role,
                              instructions=ref.instructions, required=ref.required, authoritative=ref.authoritative))
    authorized = store.authorized([item["id"] for item in summaries], temp_parent=temp_parent)
    for summary in summaries:
        authorized.inputs_by_id.setdefault(summary["id"], []).append(summary.copy())
    return authorized, summaries
