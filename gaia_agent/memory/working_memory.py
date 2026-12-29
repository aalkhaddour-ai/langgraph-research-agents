"""One run's events, active observations and queryable revision history."""

from dataclasses import replace
from typing import Iterable

from .recorder import ExecutionRecorder
from .records import Observation, OperationResult, Status, WorkflowEvent
from .settings import ContextConfig
from .store import EvidenceStore


def _offset(text: str, folded_query: str) -> int:
    """Translate a case-folded match back to the original character index."""
    folded = text.casefold()
    pos = folded.find(folded_query)
    if pos > 0 and len(folded) != len(text):
        # A single character, for example ß, can expand to several characters.
        # Count only up to the match, without building a second index of the page.
        for index, char in enumerate(text):
            pos -= len(char.casefold())
            if pos < 0:
                return index
    return pos


class WorkingMemory:
    """Retain the complete history of one question, independent of prompt size."""

    def __init__(self, *, store: EvidenceStore | None = None, context: ContextConfig | None = None,
                 models=None, question: str = ""):
        from .context import ContextBuilder

        self.store = store or EvidenceStore()
        self.question = question
        self.entries: list[Observation | OperationResult] = []
        self.events: list[WorkflowEvent] = []
        self.operations: dict[str, OperationResult] = {}
        self.recorder = ExecutionRecorder(self)
        self.context = ContextBuilder(self, context or ContextConfig(), models)

    def store_result(self, text: str) -> str | None:
        """A short exact value stands alone. Larger raw results get a stable file ID."""
        return self.store.save_result(text).id if len(text) > 2000 else None

    def next_id(self) -> str:
        """Preserve historical e-IDs for findings and non-evidence recall handles."""
        return f"e{len(self.entries) + 1}"

    def record_event(self, operation: str, *, status: Status = "success", step=None, subgoal_id=None,
                     input_refs=(), artifact_ids=(), failure=None, coverage=None, uncertainty="",
                     resolves=(), raw_result_id=None, recovery=False) -> WorkflowEvent:
        """Link recoveries by goal and input. Unrelated successes do not clear blockers."""
        if status not in {"success", "failure", "blocked"}:
            raise ValueError("Invalid workflow status.")
        inputs = tuple(input_refs)
        previous = next((prior for prior in reversed(self.events)
                         if (inputs or subgoal_id) and prior.subgoal_id == subgoal_id
                         and prior.input_refs == inputs and prior.status != "success"), None)
        resolved = list(resolves)
        if recovery and previous and status == "success" and inputs:
            # Matching a subgoal alone is insufficient. A catalog, opaque preview or
            # metadata receipt for the same file cannot fix a failed content read.
            resolved.extend(item.id for item in self.unresolved_issues()
                            if item.input_refs == inputs and item.subgoal_id == subgoal_id)
        if resolved and (status != "success" or not set(resolved) <= {
                event.id for event in self.events if event.status != "success"}):
            raise ValueError("Only a successful operation can resolve a known failed event.")
        number = len(self.events) + 1
        event = WorkflowEvent(id=f"w{number}", operation=operation, status=status,
                              step=number if step is None else step, subgoal_id=subgoal_id,
                              input_refs=inputs, artifact_ids=tuple(artifact_ids), observation_ids=(),
                              failure=failure, coverage=coverage or {}, uncertainty=uncertainty,
                              resolves=tuple(dict.fromkeys(resolved)),
                              previous_event_id=previous.id if previous else None, raw_result_id=raw_result_id)
        self.events.append(event)
        return event

    def add_observation(self, tool: str, text: str, *, files=(), urls=(), provenance=None, coverage=None,
                        uncertainty="", kind="fact", event_ids=(), subgoal_id=None, supersedes=None,
                        raw_result_id=None) -> Observation:
        """Record a finding linked to one or more successful operations."""
        if kind not in {"fact", "hypothesis", "contradiction", "gap"} or not text.strip():
            raise ValueError("Provide a nonempty finding and a valid observation kind.")
        previous = self.get_observation(supersedes) if supersedes else None
        if not event_ids:
            event_ids = (self.record_event(tool, subgoal_id=subgoal_id, artifact_ids=files).id,)
        linked = [event for event in self.events if event.id in event_ids]
        if len(linked) != len(set(event_ids)) or any(event.status != "success" for event in linked):
            raise ValueError("Findings require successful recorded operations.")
        ref = self.next_id()
        raw_result_id = raw_result_id or self.store_result(text)
        item = Observation(id=ref, tool=tool, _inline="" if raw_result_id else text, _store=self.store,
                           files=tuple(files), urls=tuple(urls),
                           provenance=provenance or {}, event_ids=tuple(event_ids), subgoal_id=subgoal_id,
                           kind=kind, coverage=coverage or {}, uncertainty=uncertainty,
                           raw_result_id=raw_result_id,
                           revision=previous.revision + 1 if previous else 1, supersedes=supersedes)
        if previous:
            self._invalidate(previous.id, f"Superseded by {ref}")
        for event in linked:
            self.events[int(event.id[1:]) - 1] = replace(event, observation_ids=(*event.observation_ids, ref))
        self.entries.append(item)
        return item

    def _invalidate(self, ref: str, reason: str) -> None:
        """An excerpt or computation depending on an old record also needs rechecking."""
        invalid = {ref}
        for index, item in enumerate(self.entries):
            if not isinstance(item, Observation) or item.inactive_reason:
                continue
            inputs = item.provenance.get("computation", {}).get("inputs", ())
            if item.id in invalid or item.provenance.get("excerpt_of") in invalid or invalid.intersection(inputs):
                self.entries[index] = replace(item, inactive_reason=reason)
                invalid.add(item.id)

    def reject_observation(self, ref: str, reason: str) -> None:
        self.get_observation(ref)
        if not reason.strip():
            raise ValueError("Specify a rejection reason.")
        self._invalidate(ref, reason)
        self.record_event("reject_observation", input_refs=(ref,), uncertainty=reason)

    def add(self, tool: str, text: str, **details) -> Observation | OperationResult:
        """Compatibility path for existing readers. New execution code uses the recorder."""
        result = self.recorder.record(tool, text, **details)
        return self.get(result.id)

    def get(self, ref: str) -> Observation | OperationResult:
        """An explicit lookup may also identify a technical failure for troubleshooting."""
        if isinstance(ref, str) and ref.startswith("e") and ref[1:].isdigit():
            index = int(ref[1:]) - 1
            if 0 <= index < len(self.entries) and self.entries[index].id == ref:
                return self.entries[index]
        raise ValueError("Unknown observation ID.")

    def get_observation(self, ref: str, *, include_inactive=False) -> Observation:
        item = self.get(ref)
        if not isinstance(item, Observation) or (item.inactive_reason and not include_inactive):
            raise ValueError("This reference is not an active observation.")
        return item

    def get_observations(self, ids: Iterable[str] | None = None, *, subgoal_id=None, source=None,
                         evidence_only=False, include_inactive=False) -> list[Observation]:
        """Batch retrieval in acquisition order. Skip stale versions unless explicitly requested."""
        selected = set(ids) if ids is not None else None
        return [item for item in self.entries if isinstance(item, Observation)
                and (selected is None or item.id in selected)
                and (not item.inactive_reason or include_inactive)
                and (not evidence_only or item.evidence)
                and (subgoal_id is None or item.subgoal_id == subgoal_id)
                and (source is None or source in (*item.files, *item.urls, item.provenance.get("origin_id"))
                     or any(source in self.events[int(event[1:]) - 1].input_refs for event in item.event_ids))]

    def observations_for_subgoal(self, subgoal_id: str) -> list[Observation]:
        return self.get_observations(subgoal_id=subgoal_id)

    def observations_for_source(self, source: str) -> list[Observation]:
        return self.get_observations(source=source)

    def unresolved_issues(self) -> list[WorkflowEvent]:
        resolved = {ref for event in self.events for ref in event.resolves}
        return [event for event in self.events if event.status != "success" and event.id not in resolved
                and (event.failure or {}).get("code") != "duplicate"]

    def changes_since(self, checkpoint: int | str) -> list[WorkflowEvent]:
        """Use a prior event count or its w-ID as the cursor."""
        if isinstance(checkpoint, str) and checkpoint.startswith("w"):
            checkpoint = int(checkpoint[1:])
        if not isinstance(checkpoint, int) or not 0 <= checkpoint <= len(self.events):
            raise ValueError("Invalid event checkpoint.")
        return self.events[checkpoint:]

    @staticmethod
    def _finding_key(item: Observation) -> tuple:
        """Relabeling a reading for a different subgoal cannot make the source independent."""
        scope = item.provenance.get("scope")
        reading = (item.files or item.urls) and scope not in {"calculation", "computation"}
        return (None if reading else item.subgoal_id, item.kind, item.files, item.urls,
                item.raw_result_id or item.text, item.revision)

    def evidence_counts(self, checkpoint: int) -> tuple[int, int]:
        """Count distinct active findings overall and first seen since an entry checkpoint."""
        seen = set()
        new = 0
        for index, item in enumerate(self.entries):
            if not isinstance(item, Observation) or not item.evidence:
                continue
            key = self._finding_key(item)
            if key not in seen:
                seen.add(key)
                if index >= checkpoint:
                    new += 1
        return len(seen), new

    @property
    def progress(self) -> int:
        """Unchanged repeated observations and repeated failures do not advance progress."""
        facts = {self._finding_key(item) for item in self.get_observations()}
        resolved = {ref for event in self.events for ref in event.resolves}
        # A newly available input gives the director a chance to change readers.
        # Repeated errors for the same file cannot create further progress.
        acquired = {ref for event in self.events for ref in event.artifact_ids
                    if event.status == "success" or (event.failure or {}).get("available_artifact_id") == ref}
        return len(facts) + len(resolved) + len(acquired)

    def full_history(self) -> tuple[Observation | OperationResult, ...]:
        """Explicit audit access, including failed operations and inactive versions."""
        return tuple(self.entries)

    def frames(self, observation_id: str, frame_id: str | None = None, *, query: str = "",
               value: str | int | float | None = None) -> list[dict]:
        """Find recorded readings by instant or description. Use store.read(image_id) for pixels."""
        from .frame_evidence import frame_records
        import json

        item = self.get_observation(observation_id)
        if not item.evidence or item.tool != "analyze_video":
            raise ValueError("Select an active video observation.")
        return [row for row in frame_records(item.provenance)
                if (frame_id is None or row["frame_id"] == frame_id)
                and (value is None or row.get("value") == value)
                and (not query or query.casefold() in json.dumps(row, ensure_ascii=False).casefold())]

    def search(self, query: str, **filters) -> list[dict]:
        """Find the first match per active evidence ID, in original character offsets."""
        term = query.casefold()
        matches, offsets = [], {}
        for item in self.get_observations(evidence_only=True, **filters):
            key = item.raw_result_id or item.id
            if key not in offsets:
                offsets[key] = _offset(item.text, term)
            if offsets[key] >= 0:
                matches.append(dict(id=item.id, offset=offsets[key]))
        return matches

    def excerpt(self, ref: str, offset: int = 0, length: int = 2000) -> str:
        """Recover exact characters, independent of any previous model-facing summary."""
        if length < 1:
            raise ValueError("Excerpt length must be positive.")
        item = self.get_observation(ref)
        text = item.text
        if not 0 <= offset <= len(text):
            raise ValueError("Offset is outside the observation.")
        return text[offset:offset + length]

    def transcript(self) -> list[dict]:
        """Explicit archival view for older notebook and trace readers."""
        return [self.context.row(item) for item in self.full_history()]

    def view(self, *, evidence_only=False, ids=None, share_text=True) -> list[dict]:
        """Compatibility projection. Runtime callers use named role contexts."""
        return self.context.rows("answer_evaluator" if evidence_only else "director",
                                 evidence_only=evidence_only, ids=ids)
