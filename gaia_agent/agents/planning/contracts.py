"""Model-facing task structure and the two distinct outcomes of a planning turn."""

from graphlib import CycleError, TopologicalSorter
from typing import Literal, NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, create_model, model_validator
from pydantic.json_schema import SkipJsonSchema

from ..formatting import OutputFormat
from ..format_constraints import FormatConstraint
from .archive import RecordedResponse


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Understanding(_Record):
    """Premises, user requirements and remaining ambiguity, separate from observations."""

    goal: str = Field(min_length=1)
    givens: list[str]
    constraints: list[str]
    open_questions: list[str]


def _output_variants(schema):
    """Constrain new plans before generation. Historical input can omit a kind."""
    properties = schema.pop("properties")
    schema.pop("type")
    schema.pop("additionalProperties")
    # Keep one flat object for callers. Each branch permits values only
    # for the fields the formatter can actually use for that kind.
    variants = []
    for kind in ("other", "list", "decimal"):
        fields = {name: {k: v for k, v in spec.items() if k != "title"}
                  for name, spec in properties.items()}
        if kind == "other":
            scalar_kinds = ["literal", "text", "word", "yes_no", "integer", "count"]
            fields["kind"] = {"anyOf": [{"type": "string", "enum": scalar_kinds}, {"type": "null"}]}
        else:
            fields["kind"] = {"type": "string", "enum": [kind]}
        if kind != "decimal":
            fields["decimal_places"] = {"type": "null"}
        if kind != "list":
            for name in ("item_count", "ordering", "separator"):
                fields[name] = {"type": "null"}
        else:
            for name in ("unit", "unit_symbol", "unit_request"):
                fields[name] = {"type": "null"}
        variants.append(dict(type="object", properties=fields, required=list(fields), additionalProperties=False))
    schema["anyOf"] = variants


class OutputContract(OutputFormat):
    """Requested answer shape and explicit presentation constraints. Leave unspecified fields open."""

    model_config = ConfigDict(extra="forbid", json_schema_extra=_output_variants)
    kind: Literal["literal", "text", "word", "yes_no", "integer", "decimal", "list", "count"] | None = None
    ordering: Literal["alphabetical", "numeric"] | None = Field(default=None, description=(
        "Sort the returned items themselves ascending. Numeric requires decimal items. "
        "For a separate ranking key use null and describe the requested sequence in requirements."
    ))
    labels: list[str] = Field(default_factory=list, description="Exact user-requested output labels.")
    format_constraints: list[FormatConstraint] = Field(default_factory=list)
    requirements: list[str] = Field(default_factory=list, description="Other explicit presentation instructions.")

    @model_validator(mode="after")
    def consistent(self):
        if self.decimal_places is not None and self.kind not in (None, "decimal"):
            raise ValueError("Decimal precision requires a decimal answer.")
        if self.kind not in (None, "list") and (self.ordering or self.separator or self.item_count):
            raise ValueError("Item order, count and separator apply only to lists.")
        return self


class Subgoal(_Record):
    """An independently identifiable target. A prerequisite can occur anywhere in the plan."""

    id: str = Field(min_length=1)
    target: str = Field(min_length=1)
    depends_on: list[str]
    success_criteria: str = Field(min_length=1)


class Plan(_Record):
    """A complete, validated task interpretation. Operational settings live outside it."""

    understanding: Understanding
    output_contract: OutputContract
    subgoals: list[Subgoal]
    _recording: RecordedResponse | None = PrivateAttr(default=None)

    @model_validator(mode="wrap")
    @classmethod
    def read_recording(cls, data, validate):
        """One-way import for historical traces containing numbered dependencies."""
        if not isinstance(data, dict) or "actions" not in data or "output_contract" in data:
            return validate(data)
        old = RecordedResponse.model_validate(data)
        form = old.output_format.model_dump(exclude_none=True) if old.output_format else {}
        if old.answer_type == "count" or old.answer_type is None and old.count_label:
            form = {"kind": "count"}
        elif old.sort_order and form.get("kind") in {None, "list"}:
            form.update(kind="list", ordering=old.sort_order)
        goals = [
            dict(id=f"g{i}", target=goal.target, success_criteria=goal.evidence,
                 depends_on=list(dict.fromkeys(f"g{j}" for j in goal.depends_on if 0 < j < i)))
            for i, goal in enumerate(old.subgoals or [], 1)
        ]
        task = old.understanding
        result = validate(dict(
            understanding=dict(goal=task.goal, givens=task.givens, constraints=task.constraints,
                               open_questions=[t.term for t in task.terms if not t.meaning] + task.missing),
            output_contract=form, subgoals=goals))
        result._recording = old
        return result

    @model_validator(mode="after")
    def validate_dependencies(self):
        dependencies = {item.id: item.depends_on for item in self.subgoals}
        if len(dependencies) != len(self.subgoals):
            raise ValueError("Subgoal IDs must be unique.")
        if any(len(set(refs)) < len(refs) for refs in dependencies.values()):
            raise ValueError("Duplicate dependency.")
        if any(set(refs) - dependencies.keys() for refs in dependencies.values()):
            raise ValueError("Unknown subgoal dependency.")
        try:
            TopologicalSorter(dependencies).prepare()
        except CycleError as error:
            raise ValueError("Cyclic subgoal dependencies.") from error
        return self


class ContractCorrection(_Record):
    """Justification for a change, separate from the proposed revised contract."""

    reason: str = Field(min_length=1)
    reference: str | None = Field(default=None, description="question or caller-designated artifact ID.")
    quote: str | None = Field(default=None, description="Exact supporting instruction, when one exists.")
    unsupported_assumption: str | None = Field(default=None, description="Invented restriction to remove.")


class RecordIdentity(TypedDict):
    """Keep the caller's record terms separate from a potentially detached publisher credit."""

    key: str
    qualifiers: list[str]
    publisher: NotRequired[str]


# Earlier source mentions contained an unordered group of terms with no attribution roles.
RecordGroup = RecordIdentity | list[str]


def record_terms(group: RecordGroup) -> list[str]:
    """All terms must be grounded in the same caller input, including a named publisher."""
    if isinstance(group, list):
        return group
    terms = [group["key"], *group["qualifiers"]]
    if group.get("publisher"):
        terms.append(group["publisher"])
    return terms


class DescribedRecord(_Record):
    """All terms here identify one record. Copy them verbatim from the same caller input."""

    key: str = Field(min_length=1, description=(
        "One distinguishing ID, date or subject copied verbatim from the task. This key must identify "
        "the record in its own passage. Put each other required record in a new entry."))
    qualifiers: list[str] = Field(description=(
        "Use [] if the key suffices. Otherwise copy only distinguishing terms such as a series or edition "
        "that must occur alongside the key in one excerpt. Omit the issuer and directions for finding the source."))
    publisher: str | None = Field(default=None, min_length=1, description=(
        "Required issuing organization's distinctive proper name copied verbatim from the task. "
        "Omit adjacent role words unless part of the name. Use null if no named issuer is required. "
        "Never substitute a subject, record ID or guessed alias."))

    @property
    def identity(self) -> RecordIdentity:
        return self.model_dump(exclude_none=True)


def _source_mention_variants(schema):
    """Make the literal-title and described-record shapes disjoint during generation."""
    properties = schema.pop("properties")
    schema.pop("type")
    schema.pop("additionalProperties")
    schema.pop("required")
    named = dict(properties,
                 name=dict(type="string", pattern=r"\S", description="Exact title from the task."),
                 records=dict(type="array", items=properties["records"]["items"], maxItems=0))
    described = dict(properties, name=dict(type="null"))
    schema["anyOf"] = [
        dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
        for fields in (named, described)
    ]


class SourceMention(_Record):
    """Keep a literal title and independently described records in separate mentions."""

    model_config = ConfigDict(json_schema_extra=_source_mention_variants)
    name: str | None = Field(min_length=1, description=(
        "Exact name from the task. Use null for a work identified only by its description."))
    role: Literal["subject", "optional_lead", "required_reading"]
    task_quote: str = Field(description="Exact clause identifying the material and how the caller wants it used.")
    records: list[DescribedRecord | SkipJsonSchema[list[str]]] = Field(default_factory=list, description=(
        "One entry per distinct record covered by this description, resolving references to earlier "
        "clauses. Use [] if no identifiers are supplied."))

    @model_validator(mode="before")
    @classmethod
    def import_recording(cls, value):
        """Historical planners emitted one flat identifier group per mention."""
        if isinstance(value, dict) and "records" not in value and isinstance(value.get("identifiers"), list):
            value = dict(value)
            terms = value.pop("identifiers")
            # The old contract ignored identifiers for works with literal titles.
            # Keep the old shape on round-trip. Its first term could have been the publisher.
            value["records"] = [terms] if terms and not value.get("name") else []
        return value

    @property
    def identifier_groups(self) -> list[RecordGroup]:
        return [record.identity if isinstance(record, DescribedRecord) else list(dict.fromkeys(record))
                for record in self.records]

    @model_validator(mode="after")
    def distinct_records(self):
        if self.records and self.name is not None:
            raise ValueError("A literal title and a record description need separate mentions.")
        groups = {frozenset(term.casefold() for term in record_terms(group)) for group in self.identifier_groups}
        if len(groups) != len(self.records):
            raise ValueError("Each requested record needs distinct identifying terms.")
        return self


class PlanReady(_Record):
    kind: Literal["plan_ready"] = Field(default_factory=lambda: "plan_ready")
    plan: Plan
    external_facts: list[str] = Field(default_factory=list, description=(
        "Missing facts that need outside records. Exclude givens, supplied inputs, common knowledge "
        "and deductions. Use [] for self-contained tasks or when outside research is excluded."))
    source_mentions: list[SourceMention] = Field(default_factory=list, description=(
        "External works or records named without a URL. Exclude attachments and supplied extracts. "
        "Use [] if none."))
    # Historical recordings had no role or clause. Keep them out of the live schema.
    required_external_sources: SkipJsonSchema[list[str]] = Field(default_factory=list)
    reason: str = Field(default_factory=str, description="What changed since the previous plan. Empty initially.")
    correction: ContractCorrection | None = None


class ContextRequired(_Record):
    kind: Literal["context_required"] = Field(default_factory=lambda: "context_required")
    missing: str = Field(min_length=1)
    reason: str = Field(min_length=1, description="Why the task cannot yet be defined.")
    sources: list[str] = Field(description="Likely URLs, observation IDs or file IDs, if known.")


class PlannerResponse(_Record):
    """A single initial model call either defines the task or asks for missing context."""

    outcome: PlanReady | ContextRequired

    @model_validator(mode="before")
    @classmethod
    def import_recording(cls, value):
        if isinstance(value, dict) and "outcome" not in value:
            if "understanding" in value:
                return dict(outcome=PlanReady(plan=Plan.model_validate(value)))
            if value.get("kind") in ("plan_ready", "context_required"):
                return dict(outcome=value)
        return value


# Preserve the historical role name used in API receipts and saved recordings.
_REQUEST_SCHEMA = create_model("Plan", __base__=PlannerResponse)


def planner_schema() -> type[PlannerResponse]:
    """Capabilities affect feasibility, never the shape of the task."""
    return _REQUEST_SCHEMA
