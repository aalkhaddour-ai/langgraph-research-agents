"""Record each operation once, before the next workflow step chooses a route."""

from dataclasses import replace
from time import monotonic
from typing import TYPE_CHECKING

from ..tracing.execution import ExecutionTrace
from .records import OperationResult

if TYPE_CHECKING:
    from .working_memory import WorkingMemory

_RECEIPTS = {"acquire_resource", "list_artifacts", "search_evidence"}
_BLOCKED = {"disabled", "duplicate", "access_denied", "invalid_request", "source_blocked", "budget"}


class ExecutionRecorder:
    """Shared by the parent run, delegated work, planning inspections and corrections."""

    def __init__(self, memory: "WorkingMemory"):
        self.memory = memory
        self.traces: list[ExecutionTrace] = []

    def record(self, tool: str, text: str, *, files=(), urls=(), provenance=None, error=None,
               failed=False, guidance=False, findings=None, source="", subgoal_id=None, step=None,
               uncertainty="", coverage=None, resolves=(), supersedes=None, kind="fact",
               started=None, model_requests=0, retries=0, candidate=None, requested_task="") -> OperationResult:
        """Zero or more findings share an event. A failure only informs recovery."""
        memory = self.memory
        provenance = dict(provenance or {})
        coverage = dict(coverage or {})
        if failed and not error:
            error = dict(code="failed", message=text)
        status = "success"
        if error:
            status = "blocked" if error.get("code") in _BLOCKED else "failure"
        opaque = tool == "read_file" and text.startswith("hex: ")
        if opaque:
            text = "Binary preview. Use an appropriate reader to inspect the contents."
            provenance.pop("task_instruction_source", None)
            provenance.update(scope="receipt", opaque=True)
        if tool == "read_file":
            coverage.update(complete=not opaque and bool(provenance.get("whole_file")),
                            byte_offset=provenance.get("byte_offset", 0))
        elif tool == "get_evidence":
            coverage.update(complete=False, character_offset=provenance.get("character_offset", 0))
        elif provenance.get("provisional"):
            coverage["complete"] = False
        receipt = tool in _RECEIPTS or provenance.get("scope") in {"receipt", "catalog"}
        if findings is None:
            findings = [] if receipt or guidance or error or not text.strip() else [
                dict(tool=tool, text=text, files=files, urls=urls, provenance=provenance,
                     coverage=coverage, uncertainty=uncertainty, kind=kind, supersedes=supersedes)
            ]
        if error and findings:
            raise ValueError("A failed operation cannot establish observations.")
        artifacts = tuple(dict.fromkeys([*files, *(ref for row in findings for ref in row.get("files", ()))]))
        raw_id = memory.store_result(text)
        refs = (source,) if source else ()
        recovery = any(row.get("kind", "fact") in {"fact", "contradiction"}
                       and row.get("provenance", {}).get("scope") != "properties"
                       and not row.get("provenance", {}).get("provisional") for row in findings)
        event = memory.record_event(tool, status=status, input_refs=refs, artifact_ids=artifacts,
                                    subgoal_id=subgoal_id, step=step, failure=error, coverage=coverage,
                                    uncertainty=uncertainty, resolves=resolves, raw_result_id=raw_id,
                                    recovery=recovery)
        observations = []
        for finding in findings:
            details = dict(finding)
            details.setdefault("subgoal_id", subgoal_id)
            if details.get("text") == text:
                details.setdefault("raw_result_id", raw_id)
            item = memory.add_observation(**details, event_ids=(event.id,))
            observations.append(item.id)
        # A report summarizing several pages carries its own recall handle. Only
        # individual page findings can establish claims for independent review.
        separate = guidance or len(observations) != 1
        ref = memory.next_id() if separate else observations[0]
        result = OperationResult(id=ref, event_id=event.id, tool=tool, status=status,
                                 _inline="" if raw_id else text, _store=memory.store,
                                 artifact_ids=artifacts, observation_ids=tuple(observations), urls=tuple(urls),
                                 requested_task=requested_task,
                                 provenance=provenance, coverage=coverage, uncertainty=uncertainty,
                                 failure=error, guidance=guidance, raw_result_id=raw_id, subgoal_id=subgoal_id,
                                 supporting=not separate and memory.get_observation(ref).evidence)
        if separate:
            memory.entries.append(result)
        memory.operations[event.id] = result
        duration = max(0.0, monotonic() - started) if started is not None else 0.0
        self.traces.append(ExecutionTrace(event.id, tool, duration, model_requests, retries))
        return self.assign_candidate(result, candidate)

    def assign_candidate(self, result, candidate):
        """Attach a capability proposal only after its supporting IDs exist."""
        if candidate is None:
            return result
        active = self.memory.get_observations(result.observation_ids, evidence_only=True)
        if result.failed or not candidate.references or not set(candidate.references) <= {item.id for item in active}:
            raise ValueError("A candidate must cite this operation's active findings.")
        updated = replace(result, candidate=candidate)
        self.memory.operations[result.event_id] = updated
        return updated
