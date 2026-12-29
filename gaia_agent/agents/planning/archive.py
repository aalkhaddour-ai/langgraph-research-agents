"""Decode pre-migration planner recordings without advertising their fields to a model."""

from pydantic import BaseModel, Field, create_model, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema
from typing import Literal, Union

from ...tools.contracts import EvidenceTool, FrameTask, LOOKUP_ARGS, LOOKUP_FIELDS, PageEvidence, ResearchStep
from ..formatting import OutputFormat


class Term(BaseModel):
    """A definition in context. A missing meaning flags a concept to clarify."""

    term: str = Field(description="Expression needing interpretation in this question.")
    meaning: str | None = Field(description="Meaning in context, null if unresolved.")


class Understanding(BaseModel):
    """Describe the task without proposing a solution or asserting new evidence."""

    domains: list[str] = Field(min_length=1, description="Areas of knowledge needed for this task.")
    goal: str = Field(min_length=1, description="What the user asks to establish, without an answer.")
    terms: list[Term] = Field(description="Potentially ambiguous or specialized terms.")
    givens: list[str] = Field(default_factory=list, description="Verbatim premises in the question.")
    constraints: list[str] = Field(description="Restrictions on sources, scope and output.")
    missing: list[str] = Field(description="Unknown facts required for a solution.")


class Subgoal(BaseModel):
    """A fact or result the planner needs, independent of any particular tool."""

    target: str = Field(min_length=1, description="An intermediate result to obtain.")
    depends_on: list[int] = Field(description="One-based indices of earlier prerequisites, or [].")
    evidence: str = Field(min_length=1, description="What would establish this target.")
    method: str = Field(min_length=1, description="A possible way to obtain or derive that evidence.")


class FirstLookup(ResearchStep):
    """Planning can schedule a read. Only a controller may authorize a workspace action."""

    action: EvidenceTool


def lookup_schema():
    """Expose just the selected operation's arguments in strict JSON output."""
    branches = []
    for shape, actions in LOOKUP_FIELDS.items():
        fields = {key: (ResearchStep.model_fields[key].annotation, ...) for key in shape.split()}
        branches.append(create_model("Lookup_" + shape.replace(" ", "_"),
                                     action=(Literal[actions], ...), **fields))
    return Union[tuple(branches)]


SelectionUnit = Literal["page", "slide", "row", "line"]


class RecordedPlan(BaseModel):
    """Interpret the question before choosing how much work to do next."""

    understanding: Understanding
    deliverable: str | None = Field(default=None, description=(
        "Describe the expected result and presentation constraints. Leave candidate values for the solver."))
    subgoals: list[Subgoal] | None = Field(None, description="Ordered intermediate work with prerequisites.")
    selection_rule: str | None = Field(None, description=(
        "One yes/no predicate for each item selected for the final list or count."))
    selection_inputs: list[str] = Field(default_factory=list, description=(
        "For a list or count over explicit items, copy each input verbatim in order, including duplicates. "
        "Leave empty for other tasks. Assign classification before filtering to a subgoal."))
    verification: str | None = Field(None, description="How to independently check the result and coverage.")
    derivation: Literal["formal_solver", "direct", "arithmetic", "general_reasoning", "frame_measurement", "script_output"] = "direct"
    defer_solver: bool | None = Field(None, description="Gather multiple prerequisite observations first.")
    answer_type: Literal["count", "as_requested"] | None = None
    output_format: OutputFormat | None = None
    count_label: str | None = Field(None, description="Exact noun phrase counted in the question.")
    selection_unit: SelectionUnit | None = None
    sort_order: Literal["alphabetical", "numeric"] | None = None
    approach: Literal["clarify", "reason", "compute", "inspect", "research"]
    objective: str = Field(description="Next actionable objective and its prerequisites.")
    difficulty: Literal["simple", "medium", "complex"] = Field(description="Effort justified by the dependencies.")
    actions: int = Field(description="Estimated action allowance before reassessing progress.")
    page: PageEvidence | None = None
    evidence_need: Literal["givens", "properties", "content"] | None = None
    frame_task: FrameTask | None = None
    first_lookup: FirstLookup | None = None

    @field_validator("first_lookup", mode="before", json_schema_input_type=lookup_schema() | None)
    @classmethod
    def lookup_only(cls, value):
        """Ignore legacy executable first steps and continue through the normal controller."""
        if isinstance(value, ResearchStep):
            value = value.model_dump()
        if isinstance(value, dict) and value.get("action") in ("execute_python", "done"):
            return None
        if isinstance(value, dict) and value.get("action") in LOOKUP_ARGS:
            # Rehydrate the internal graph type, including legacy saved plans.
            return dict({"source": "", "text": "", "offset": 0, "video": None},
                        action=value["action"], **{k: value[k] for k in LOOKUP_ARGS[value["action"]] if k in value})
        return value


class SolverStep(BaseModel):
    """A mandatory computation that must produce a checked result."""

    kind: Literal["formal_solver"]
    defer_solver: bool = Field(description="Gather additional prerequisites before computation.")
    expected: str = Field(min_length=1, description="What the executed method must return and demonstrate.")


class ScriptOutput(BaseModel):
    """Only for an explicit request for the output of the supplied Python attachment."""

    kind: Literal["script_output"]
    request: str = Field(min_length=1, description="Exact question excerpt asking for execution or printed output.")


class MeasurementStep(BaseModel):
    """An observation across instants, followed by a reviewed aggregation."""

    kind: Literal["frame_measurement"]
    frame_task: FrameTask


class CountForm(BaseModel):
    """Render one nonnegative integer."""

    kind: Literal["count"]
    count_label: str | None = Field(description="Verbatim counted phrase if present.")
    selection_unit: SelectionUnit | None = Field(None, description=(
        "For a count of qualifying pages, slides, table rows or text lines in one supplied file, "
        "request a complete inventory by naming the counted unit. Set selection_rule. "
        "Use null for other counts, including occurrences within units."))


class RequestedForm(BaseModel):
    """Describe only presentation constraints the user requested."""

    kind: Literal["as_requested"]
    output_format: OutputFormat | None
    sort_order: Literal["alphabetical", "numeric"] | None


class RecordedResponse(RecordedPlan):
    """Accept the compact request schema and normalize to the existing graph state."""

    derivation: Literal["formal_solver", "direct", "arithmetic", "general_reasoning", "frame_measurement", "script_output"] = Field(
        default_factory=lambda: "direct", description="How the final result will be derived from its inputs.")
    request: SkipJsonSchema[str | None] = None
    expected: SkipJsonSchema[str | None] = None
    frame_task: SkipJsonSchema[FrameTask | None] = None
    defer_solver: SkipJsonSchema[bool | None] = None
    count_label: SkipJsonSchema[str | None] = None
    selection_unit: SkipJsonSchema[SelectionUnit | None] = None
    sort_order: SkipJsonSchema[Literal["alphabetical", "numeric"] | None] = None
    output_format: SkipJsonSchema[OutputFormat | None] = None

    @model_validator(mode="before")
    @classmethod
    def unpack(cls, data):
        """Keep old flat plans replayable. Validate each new branch before merging."""
        if not isinstance(data, dict):
            return data
        data = data.copy()
        for key, branches in (("answer_type", {"count": CountForm, "as_requested": RequestedForm}),
                              ("derivation", {"formal_solver": SolverStep, "script_output": ScriptOutput, "frame_measurement": MeasurementStep})):
            if isinstance(data.get(key), dict):
                branch = branches.get(data[key].get("kind"))
                if not branch:
                    raise ValueError("Unknown planning branch")
                fields = branch.model_validate(data[key]).model_dump()
                data[key] = fields.pop("kind")
                data.update(fields)
        return data

    @field_validator("answer_type", mode="before", json_schema_input_type=CountForm | RequestedForm)
    @classmethod
    def presentation(cls, value):
        return value
