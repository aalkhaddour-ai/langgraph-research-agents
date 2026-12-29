"""One per-run catalog for role schemas, permission checks and evidence dispatch."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Literal, Union, get_args

from pydantic import BaseModel, Field, create_model
from pydantic.json_schema import SkipJsonSchema

from .calculator import EXPRESSION_PATTERN
from .contracts import (
    Assignment, ENVIRONMENT_TOOLS, FrameTask, InvestigationConclusion, LOOKUP_ARGS, LOOKUPS, NextStep, ScopedCandidate,
    SourceMatch, SourceReference, StrictInput, TOOL_SUMMARIES, WorkspaceStep, operation_role,
)
from .failures import ToolFailure


@dataclass(frozen=True)
class Capability:
    """Registered by trusted application code. Availability is checked again on dispatch."""

    name: str
    description: str
    inputs: type[BaseModel]
    handler: Callable
    permission: Literal["evidence", "workspace", "python"] = "evidence"
    available: Callable[[], bool] = lambda: True
    roles: tuple[str, ...] = ("director", "researcher", "delegated_researcher")
    proposes: bool = False


@lru_cache
def _inputs(name: str, fields: tuple[str, ...], *, measurement=True):
    definitions = {key: (WorkspaceStep.model_fields[key].annotation, WorkspaceStep.model_fields[key])
                   for key in fields}
    if "offset" in fields:
        definitions["offset"] = (int, Field(ge=0, strict=True))
    if "packages" in fields:
        definitions["packages"] = (list[str], Field(min_length=1, max_length=32))
    if name in {"evaluate", "finish"}:
        # Both proposal actions put the public support before the value in the wire schema.
        # Older recordings lack this field. The strict live schema requires the object.
        definitions = {
            "conclusion": (InvestigationConclusion | SkipJsonSchema[None], None),
            "text": (str, Field(description=(
                "Exact answer supported by the conclusion. Include explanations, labels or citations only if requested."))),
        }
    if name in {"completed", "blocked"}:
        detail = ("Identify which findings meet the assigned target and any limitations." if name == "completed"
                  else "Identify the specific missing prerequisite and why the available actions cannot resolve it.")
        definitions["text"] = (str, Field(pattern=r"\S", description=detail))
    if name == "calculate":
        definitions["text"] = (str, Field(pattern=EXPRESSION_PATTERN, description=(
            "One arithmetic expression over known numbers. Use + - * / and optional round or round_even.")))
    if name == "analyze_video" and measurement:
        definitions["measurement"] = (FrameTask | None, Field(default=None, description=(
            "Supply when the answer combines measurements from individual instants. "
            "Use null for a description of every sampled image without a calculation.")))
    if name == "execute_python":
        definitions["text"] = (str, Field(description="Executable Python source. Print the result. "
                                          "Empty only to run an explicitly requested attached script."))
    if name == "compute":
        from ..agents.planning import Method

        # A proposed execution strategy cannot declare or waive a requested proof.
        allowed = {key: (info.annotation, info) for key, info in Method.model_fields.items()
                   if key != "proof_required"}
        strategy = create_model("ComputationMethod", __base__=StrictInput, **allowed)
        definitions["method"] = (strategy | None, None)
    if name == "investigate":
        definitions["sources"] = (list[SourceReference], Field(default_factory=list))
    return create_model(name + "_inputs", __base__=StrictInput, **definitions)


_WORKFLOW = {
    "compute": ("text",), "investigate": ("text",), "replan": ("text",),
    "evaluate": ("text",), "finish": ("text",), "completed": ("text",), "blocked": ("text",),
    "done": (),  # Reserved for replay.
}
_WORKSPACE = {
    "inspect_environment": ("modules", "commands"),
    "install_packages": ("packages",),
    "reset_environment": (),
    "execute_python": ("source", "text", "package"),
}
# Only the parent directors can use the persistent workspace. The Code agent
# calls its director's action schema "researcher" for historical reasons.
TASK_WORKSPACE_ROLES = ("director", "researcher")


@lru_cache
def _envelope(name, options, role, bind_sources=False, source_evidence_ids=()):
    # Share a wire variant only when allowed operations have the same input
    # class and assignment policy. Always filter by role before grouping.
    actions_by_input = {}
    for action, inputs, scoped in options:
        actions_by_input.setdefault((inputs, scoped), []).append(action)
    match_type = SourceMatch
    if bind_sources and source_evidence_ids:
        # Restrict only the citation field. Readers and other workflow actions
        # keep their own arguments, including unrelated input identifiers.
        match_type = create_model(
            "SourceMatch", __base__=SourceMatch, __doc__=SourceMatch.__doc__,
            evidence_id=(Literal[source_evidence_ids], SourceMatch.model_fields["evidence_id"]))
    variants = {}
    for (inputs, scoped), actions in actions_by_input.items():
        fields = {key: (info.annotation, info) for key, info in inputs.model_fields.items()}
        if scoped:
            fields["assignment"] = (Assignment | None, None)
        if bind_sources and actions[0] in {"finish", "evaluate"}:
            fields["source_matches"] = (list[match_type], Field(
                min_length=1, description="Pair each exact name in requirements.named_sources with the ID "
                "of a reading of that material. matching_titles shows literal titles, not factual support. "
                "For described_sources include identity_quote. "
                "Cover every group in source_identifiers. If any reading is missing, keep looking."))
        label = actions[0] if len(actions) == 1 else inputs.__name__ + ("_scoped" if scoped else "")
        variant = create_model("Use_" + label, __base__=StrictInput, action=(Literal[tuple(actions)], ...), **fields)
        variants.update(dict.fromkeys(actions, variant))
    if not variants:
        raise ValueError("No authorized action is available.")
    schema = create_model(name, __base__=NextStep, step=(Union[tuple(variants.values())], ...))
    schema.caller_role = role
    schema.variants = variants
    return schema


class CapabilityRegistry:
    """Bind the application permissions and default reader dispatcher to this run."""

    def __init__(self, toolbox):
        self.toolbox = toolbox
        self._items: dict[str, Capability] = {}
        for name, (shape, description) in LOOKUPS.items():
            # Built-in readers reuse the same argument definitions. A capability
            # with additional settings always has its own input contract.
            input_name = name if name in {"analyze_video", "calculate"} else shape.replace(" ", "_")
            inputs = _inputs(input_name, tuple(shape.split()))
            self.register(Capability(name, description, inputs, toolbox._dispatch,
                                     proposes=name in {"calculate", "web_search", "analyze_video"}))
        for name, fields in _WORKSPACE.items():
            self.register(Capability(
                name, TOOL_SUMMARIES.get(name, "Run a sandboxed snippet"), _inputs(name, fields),
                toolbox._dispatch, permission="workspace" if name in ENVIRONMENT_TOOLS else "python",
                roles=TASK_WORKSPACE_ROLES if name in ENVIRONMENT_TOOLS else ("director", "delegated_researcher")))

    def register(self, capability: Capability):
        if (not capability.name.isidentifier() or capability.name in self._items or
                capability.name in _WORKFLOW or not callable(capability.handler)):
            raise ValueError("Provide a distinct capability name and a handler.")
        self._items[capability.name] = capability

    def available(self, role="director"):
        """Return the permitted operations for this role at this instant."""
        disabled = getattr(self.toolbox, "disabled_features", ())
        budget = getattr(getattr(self.toolbox, "models", None), "budget", None)
        if budget is not None and budget.remaining_search_requests() == 0:
            # Technical troubleshooting also searches external documentation.
            disabled = {*disabled, "web_search", "troubleshoot"}
        return {name: item for name, item in self._items.items()
                if role in item.roles and (item.permission == "evidence" or self.toolbox.allow_code)
                and name not in disabled and not (name == "analyze_video" and "video" in disabled)
                and item.available()}

    def choices(self, role="director"):
        """A model decision itself consumes a request before any selected tool can start."""
        from ..agents.research import WebResearch

        choices = self.available(role)
        budget = getattr(getattr(self.toolbox, "models", None), "budget", None)
        if ("web_search" in choices and budget is not None and getattr(self.toolbox, "question", "")
                and not WebResearch.can_offer(budget)):
            choices.pop("web_search")
        return choices

    def _permitted_inputs(self, item, *, read_only=False):
        if item.name == "analyze_video" and (read_only or not self.toolbox.allow_code):
            return _inputs(item.name, tuple(LOOKUP_ARGS[item.name]), measurement=False)
        return item.inputs

    def _can_compute(self, role):
        return self.toolbox.allow_code and role in TASK_WORKSPACE_ROLES

    def catalog(self, role="director") -> str:
        rows = []
        for name, item in self.choices(role).items():
            fields = self._permitted_inputs(item).model_fields
            description = item.description
            if name == "analyze_video" and "measurement" not in fields:
                description = description.removesuffix(" or frame measurements")
            rows.append(f"- {name} ({', '.join(fields)}) · {description}")
        if self._can_compute(role):
            rows.append("- compute · " + TOOL_SUMMARIES["compute"])
        return "\n".join(rows)

    def action_guide(self, schema) -> str:
        """Explain exactly this snapshot, including registered extensions."""
        from ..prompts.readers import action_guide

        extensions = [f"{name} · {self._items[name].description}" for name in schema.variants
                      if name in self._items and name not in LOOKUPS and name not in _WORKSPACE]
        guide = action_guide(schema, shared_workspace=schema.caller_role in TASK_WORKSPACE_ROLES)
        return "\n".join([guide, *extensions])

    def schema(self, allowed, *, role=None, bind_sources=False, allow_blocked=False, source_evidence_ids=()):
        """Intersect the controller's permitted workflow transitions with live capabilities."""
        actions = get_args(allowed.model_fields["action"].annotation)
        if role is None:
            role = operation_role(allowed)
        if role == "delegated_researcher" and "done" in actions:
            actions = tuple(name for name in actions if name != "done") + ("completed", "blocked")
        if allow_blocked and "evaluate" in actions and "blocked" not in actions:
            actions = (*actions, "blocked")
        variants = []
        read_only = getattr(allowed, "read_only", False)
        for name, capability in self.choices(role).items():
            if read_only and capability.permission != "evidence":
                continue
            if name in actions or name not in LOOKUPS and name not in _WORKSPACE:
                inputs = self._permitted_inputs(capability, read_only=read_only)
                variants.append((name, inputs, capability.proposes))
        for action in actions:
            if action not in _WORKFLOW or (action == "compute" and not self._can_compute(role)):
                continue
            variants.append((action, _inputs(action, _WORKFLOW[action]), action in {"compute", "investigate"}))
        return _envelope(allowed.__name__, tuple(variants), role, bind_sources, tuple(source_evidence_ids))

    def authorize(self, action, *, role=None) -> Capability:
        """A stale schema or a hand-built step cannot grant execution permission."""
        if role is None:
            role = operation_role(type(action))
        capability = self.available(role).get(action.action)
        if capability is None:
            raise ToolFailure("disabled", "This operation is unavailable for the current role.")
        if isinstance(action, NextStep):
            fields = action.step.model_dump(exclude={"action", "assignment"})
            if set(fields) - capability.inputs.model_fields.keys():
                raise ToolFailure("invalid_input", "Unexpected arguments for this operation.")
            capability.inputs.model_validate(fields)
            if getattr(action, "measurement", None) and not self.toolbox.allow_code:
                raise ToolFailure("disabled", "A reviewed measurement needs permission for computation.")
        return capability


def validate_evidence_request(request):
    """Nothing in a sandbox reply can expand the evidence interface."""
    fields = LOOKUP_ARGS.get(request.action)
    data = request.model_dump(exclude_defaults=True, exclude_none=True)
    if fields is None or set(data) - {"action", *fields}:
        raise ToolFailure("invalid_tool", "Use need only with the selected evidence operation's arguments.")


def operation_candidate(action, result) -> ScopedCandidate | None:
    """Report a proposed result only for explicitly assigned, supported work."""
    assignment = getattr(action, "assignment", None)
    if not assignment or result.failed or result.provenance.get("provisional"):
        return None
    references = list(result.observation_ids)
    if result.tool == "calculate":
        answer = result.text
    elif result.tool == "analyze_video":
        measurement = result.provenance.get("measurement") or {}
        if measurement.get("error") or not measurement.get("review", {}).get("approved"):
            return None
        answer = measurement.get("answer")
    else:
        answer = result.provenance.get("proposal")
    if not answer or not references:
        return None
    return ScopedCandidate(assignment=assignment, answer=str(answer), references=references)
