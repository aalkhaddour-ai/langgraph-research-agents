"""State shared by the directors and execution windows that preserve it."""

from typing import Literal, NotRequired, TypedDict

from langgraph.errors import GraphRecursionError

from ..memory.working_memory import WorkingMemory
from ..memory.records import OperationResult
from .planning.requirements import TaskRequirements
from .review.snapshots import AnswerAttempt
from ..tools.contracts import Assignment, SourceMatch


class InputArtifact(TypedDict):
    """One position in the caller's authorized inputs. Derivation is a separate relation."""

    id: str
    name: str
    mime: str
    size: int
    position: int
    origin: Literal["supplied"]
    role: str
    instructions: str
    required: bool
    authoritative: bool
    parent_id: str | None
    operation: str | None
    retrieved_at: NotRequired[str]


class TaskUnderstanding(TypedDict):
    goal: str
    givens: list[str]
    constraints: list[str]
    open_questions: list[str]


class PlannedSubgoal(TypedDict):
    id: str
    target: str
    depends_on: list[str]
    success_criteria: str


class RecordedPlan(TypedDict):
    """Serialized Plan after validation and contract correction by the planner node."""

    understanding: TaskUnderstanding
    output_contract: dict[str, object]
    subgoals: list[PlannedSubgoal]


class InspectionRequest(TypedDict):
    """What the planner lacks. The director controls how to acquire it."""

    kind: Literal["context_required"]
    missing: str
    reason: str
    sources: list[str]


class WorkflowState(TypedDict, total=False):
    """Nodes return partial updates. New questions never inherit this state."""

    # The run factory supplies the original question for every prompt and reviewer.
    question: str
    # Ordered input metadata from the caller, shared by readers and Python.
    attachments: list[InputArtifact]
    # Fixed at run creation from the caller alone. File IDs or URLs, never tool permissions.
    task_instruction_sources: tuple[str, ...]
    # First input for single-source readers and replay of historical requests.
    attachment: InputArtifact | None
    # One per-question catalog of events and findings, shared with delegates.
    memory: WorkingMemory
    # The recorder returns the operation that the director must inspect next.
    operation: OperationResult | None

    # Validated task definition from the planner, consumed by both directors.
    plan: RecordedPlan
    # Revision numbers assigned at acceptance and bound to review snapshots.
    plan_revision: int
    contract_revision: int
    # Plan validation records corrections for the run report and later repairs.
    contract_history: list[dict]
    plan_changes: list[dict]
    # Requirements survive replanning and bind independent checks and submission.
    requirements: TaskRequirements
    # Planner and director share a pending request, independent of the active plan.
    pending_context: InspectionRequest | None
    # Previous requests let the director reject unchanged planning inspections.
    context_history: list[dict]
    # The director compares new evidence and attempts with this planning checkpoint.
    plan_checkpoint: tuple[int, int]
    # Planner hints about missing facts and metadata for importing archived requests.
    # Neither grants permissions nor adds mandatory sources.
    planning_metadata: dict
    # The director binds methods and inputs for specialists after validation.
    execution: dict
    # A director-selected method for intermediate work lasts only for this program and its input requests.
    assignment_method: dict | None
    # Reader-produced selection inputs, consumed by computation and review.
    inventory: dict

    # The director supplies an explicit target before dispatching a capability.
    assignment: Assignment
    # Nodes count completed or prevented actions for diagnostics only.
    steps: int
    # The director counts unproductive actions to trigger a fresh decision.
    stalled: int
    # Each step leaves a recovery message for the next controller decision.
    notice: str
    reason: str
    # A conditional edge reads the destination selected by the director.
    route: str
    # A specialist reports an outcome separately from the graph destination.
    outcome: str
    # A window boundary preserves the pending transition and the current state.
    continue_window: bool
    # The director records the number of window restarts for the run report.
    windows: int

    # Independent assessments retained for the director, never for a new reviewer.
    attempts: list[AnswerAttempt]
    # In unreviewed modes the proposing step binds named sources for this
    # candidate only. The director clears these links when it returns to work.
    source_matches: list[SourceMatch]
    # The director selects the exact value and status for deterministic assembly.
    answer: str
    submission_status: Literal["supported", "unreviewed", "best_effort", "unresolved"]
    # The director records presentation failures separately from independent reviews.
    format_rejections: list[dict]
    # The assembler reports evidential support. Only the formatter certifies the rendering.
    semantic_status: Literal["supported", "unsupported", "contradicted", "ambiguous", "unreviewed"]
    format_status: Literal["valid", "invalid", "missing"]
    # The assembler checks approval and the formatter can revoke it.
    verified: bool
    # The assembler supplies supporting evidence and stop reason to the caller.
    explanation: dict
    # Formatter records the result of applying the current output contract.
    output_validation: dict


def invoke_workflow(builder, controller, initial, **options):
    """Resume persistent windows at the director, preserving pending work and services."""
    profile = controller.budget.profile
    persistent = profile.max_calls is None
    state = initial
    while True:
        controller.budget.check_cancelled()
        graph = builder(controller, persistent=persistent, resume=bool(state.get("continue_window")), **options)
        try:
            state = graph.invoke(state, config={"recursion_limit": profile.recursion_limit})
        except GraphRecursionError as exc:
            raise RuntimeError("Graph safeguard reached before a valid submission.") from exc
        if not state.get("continue_window"):
            return state
        controller.window_steps = 0


def window_boundary(controller, state):
    """Each round traverses at most one specialist and one director node."""
    profile = controller.budget.profile
    controller.window_steps += 2
    if (profile.max_calls is None and not state.get("continue_window")
            and controller.window_steps >= profile.reassess_at):
        # A window can end immediately after a delegated blocker. Keep its reason
        # visible to the next decision and avoid appending duplicate reminders.
        notice = state.get("notice") or state.get("reason") or ""
        reminder = "Reassess remaining dependencies and the last operation before continuing."
        if reminder not in notice:
            notice = f"{notice} {reminder}".strip()
        return dict(continue_window=True, windows=state.get("windows", 0) + 1, notice=notice)
    return None
