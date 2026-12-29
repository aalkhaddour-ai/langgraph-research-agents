"""Per-question setup for independent agents using the same evidence tools."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

from openai import OpenAI

from .. import config
from ..benchmark import course
from ..memory import Attachment, EvidenceStore
from ..memory.authority import restrict_urls
from ..memory.working_memory import WorkingMemory
from ..models import Models
from ..budget import RunBudget
from ..tracing.roles import model_role_counts, retry_roles
from ..tools.toolbox import Toolbox
from .contracts import Prediction
from .settings import AgentConfig


def _answer_metadata(final: dict) -> dict:
    """Match the selected answer to its latest review on the same evidence.

    The final decision may reuse an earlier candidate or supply a new one. A
    review of a different answer cannot establish confidence in the selection.
    """
    stopped = final["explanation"].get("stopped", "")
    statuses = dict(semantic_status=final["semantic_status"], format_status=final["format_status"])
    if final["submission_status"] == "unresolved":
        return dict(status="unresolved", verified=False, confidence=None, gaps=stopped, stopped=stopped, **statuses)
    if final["submission_status"] == "unreviewed":
        return dict(status="unreviewed", verified=False, confidence=None, gaps="", stopped=stopped, **statuses)
    review = final["explanation"].get("assessment") or {}
    verified = bool(final["verified"] and review.get("sufficient")
                    and statuses == dict(semantic_status="supported", format_status="valid"))
    gaps = " ".join(filter(None, (review.get("gaps"), review.get("contradictions"))))
    return dict(status="supported" if verified else "best_effort", verified=verified,
                **({"grade": review["grade"], "concerns": review["concerns"]} if review.get("grade") else {}),
                confidence=review.get("confidence"), gaps=gaps,
                stopped=stopped, **statuses)


class BaseWorkflowAgent(ABC):
    """Use isolated specialist calls and optional independent review for one task at a time.

    Model overrides use role or reader names. A role can select a model by name
    or override reasoning_effort, verbosity and max_output_tokens independently.
    The final_decision role inherits the director's settings. Each call gets a
    fresh store. The optional cache_dir selects its parent directory.

    The default final mode gives the director one tool-free selection call.
    Set answer_mode="review" for independent answer review or "direct" for
    immediate submission. Requiring verification implies review when omitted.
    Program audits, source checks, formatting and sandbox rules apply in all modes.
    """

    def __init__(self, client: OpenAI | None = None, *, trace=False, disabled_features=(),
                 cache_dir: str | Path | None = None,
                 settings: AgentConfig | None = None, shared_settings=None, agent_settings=None,
                 model_factory=None, search_factory=None, cancellation=None, **options):
        self.disabled_features = frozenset(disabled_features)
        if self.disabled_features - {"comparison", "video", "classification"}:
            raise ValueError("Unknown experimental feature.")
        self.settings = AgentConfig.resolve(settings, shared_settings, agent_settings,
                                            **{key: value for key, value in options.items() if value is not None})
        model, policy = self.settings.model, self.settings.execution
        self.answer_mode = policy.answer_mode
        self.client = client or config.create_client()
        self.default_model = model.default
        # The model factory receives names. Each request applies its own role settings.
        resolved = model.resolved_roles()
        self.models = {role: resolved[role].get("model", self.default_model)
                       for role in model.roles}
        self.search_provider = self.settings.search.provider
        self.model_name = config.resolve_model_name("director", self.models, self.default_model)
        self.native_reasoning = model.native_reasoning
        self.reasoning_effort = model.reasoning_effort
        self.trace = trace
        self.max_calls = self.settings.budget.max_calls
        self.timeout = self.settings.budget.timeout
        self.force_best_answer = policy.force_best_answer
        self.allow_code = policy.allow_code
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.model_factory = model_factory or Models
        self.search_factory = search_factory
        self.cancellation = cancellation
        self.last_run = None
        self.usage = []
        self.search_events = []
        self.tool_retries = []

    def _new_run(self, task, store, file_id, attachments):
        """Create per-question service instances. Delegation reuses these instances."""
        budget = RunBudget(self.settings.budget, search_limit=self.settings.search.allowance,
                           cancellation=self.cancellation, final_reserve=int(self.force_best_answer))
        models = self.model_factory(self.client, self.default_model, self.models, self.native_reasoning,
                                    self.max_calls, self.timeout, budget=budget)
        models.reasoning = config.reasoning_options(self.native_reasoning, self.reasoning_effort,
                                                    model=self.default_model)
        preferences = self.settings.model.resolved_roles()
        if any(values.keys() - {"model"} for values in preferences.values()):
            models.role_options = preferences
        models.search_question = task.question
        models.search_provider = self.search_provider
        if self.search_factory:
            models.search_service = self.search_factory(models)
        else:
            models.search_service.fallback = self.settings.search.fallback
            models.search_service.matched = self.settings.search.matched
        # Also retain completed request metrics if a later call ends the run early.
        self.usage = models.usage
        self.search_events = models.search_events
        self.tool_retries = models.tool_retries
        budget.check_cancelled()
        store, inputs = course.prepare_task_inputs(task, store, file_id=file_id, attachments=attachments,
                                                   temp_parent=self.cache_dir)
        toolbox = Toolbox(store, models, self.allow_code, question=task.question)
        toolbox.search_service = models.search_service
        toolbox.trace = self.trace
        toolbox.disabled_features = self.disabled_features
        memory = WorkingMemory(store=store, question=task.question, context=self.settings.context, models=models)
        initial = dict(question=task.question, attachment=inputs[0] if inputs else None,
                       attachments=inputs, task_instruction_sources=tuple(sorted(toolbox.task_instruction_sources)),
                       memory=memory, attempts=[], steps=0)
        return initial, models, toolbox

    def __call__(self, task: course.Task, *, store: EvidenceStore | None = None,
                 file_id: str | None = None, attachments: Sequence[Attachment] | None = None) -> Prediction:
        """Authorize only the ordered input references selected by this caller."""
        self.last_run = None
        initial, models, toolbox = self._new_run(task, store, file_id, attachments)
        with restrict_urls(toolbox.excluded_urls):
            final = self.solve(initial, models, toolbox)
        metadata = _answer_metadata(final)
        if self.trace and metadata["status"] == "unreviewed":
            print("Answer review → skipped ·", self.answer_mode, flush=True)
        if validation := final.get("output_validation"):
            if self.trace:
                print("Output format →", validation["issue"] or final["format_status"], flush=True)
            if validation["issue"]:
                metadata["format_issue"] = validation["issue"]
        selection = final.get("decision_context") or {}
        if failure := selection.get("selection_failure"):
            metadata["selection_failure"] = failure
        if basis := selection.get("selection_basis"):
            metadata["selection_basis"] = basis
        if (final["answer"] and final["answer"] == selection.get("proposal")
                and (conclusion := selection.get("conclusion"))):
            metadata["investigation_confidence"] = conclusion["confidence"]
            metadata["remaining_uncertainties"] = conclusion["remaining_uncertainties"]
        self.last_run = dict(**final, store=toolbox.store, answer_mode=self.answer_mode,
                             calls=models.calls, max_calls=models.max_calls, settings=self.settings.effective(),
                             calls_by_role=dict(models.calls_by_role), retries=models.retries,
                             calls_by_model_role=model_role_counts(models.calls_by_role),
                             calculations=toolbox.calculations, usage=models.usage, search_requests=models.budget.searches,
                             search_events=models.search_events, tool_retries=models.tool_retries,
                             answer_metadata=metadata)
        if not self.force_best_answer and not metadata["verified"]:
            raise ValueError("No verified candidate satisfies the requested output contract.")
        if self.trace and models.retries:
            print("Model retries →", ", ".join(retry_roles(models.retries, models.calls_by_role)), flush=True)
        links = [url for item in final["memory"].entries if item.evidence for url in item.urls]
        return Prediction(final["answer"], tuple(dict.fromkeys(links)), metadata.copy())

    @abstractmethod
    def solve(self, initial: dict, models: Models, toolbox: Toolbox) -> dict:
        """Run this agent's graph, returning its final state and inspection data."""
