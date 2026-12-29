"""Typed inputs and results shared by evidence tools and their callers."""

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, RootModel, create_model, model_validator
from pydantic.json_schema import SkipJsonSchema


def source_url(token: str) -> str:
    """Remove sentence punctuation around a URL, retaining balanced article names."""
    url = token.rstrip(".,?!:;'\"”’")
    while url and url[-1] in ")]}":
        opening = {")": "(", "]": "[", "}": "{"}[url[-1]]
        if url.count(opening) >= url.count(url[-1]):
            break
        url = url[:-1].rstrip(".,?!:;'\"”’")
    return url


class PageEvidence(BaseModel):
    """Source requested by the question and optional revision cutoff."""

    source_phrase: str | None = Field(description="Verbatim source instruction, if the user names one.")
    required: bool = Field(description="The question makes this source authoritative, not just suggested.")
    url: str | None = Field(description="Exact resource URL provided in the question, if any.")
    as_of: str | None = Field(description="Inclusive source revision cutoff as YYYY-MM-DD, if requested.")


Sampling = Literal["uniform", "random", "scenes", "shots", "keyframes", "adaptive"]
Detail = Literal["preview", "360p", "detail"]


class VideoOptions(BaseModel):
    """Select one view. A different view requires another tool request."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    start: float
    end: float | None = None
    fps: float | None = Field(default=None, description=(
        "Null for automatic adaptive density. A number requests a baseline frame rate in Hz."))
    mode: Literal["visual", "audio", "both"]
    strategy: Sampling | None = None
    detail: Detail | None = Field(default=None, description=(
        "Null for automatic scale. Use detail for small features. Resolution does not set sample count."))
    timestamps: list[float] | None = Field(
        default=None, description="Exact presentation seconds from prior observations, within the window. "
        "When provided, read just these instants instead of resampling. Start is inclusive. "
        "Set end to null or strictly after the last requested instant.")
    comparison: Literal["none", "across_scenes", "fine_distinctions"] | None = Field(
        default=None, description="Choose before seeing the frames. Use across_scenes for "
        "changes or extrema, fine_distinctions when the comparison also requires identifying "
        "distinct types or small features, none for a simple observation.")


@dataclass(frozen=True)
class FrameSequence:
    """Ordered input instants and the subset that requires new observations."""

    times: tuple[float, ...]
    targets: tuple[float, ...]
    cuts: tuple[float, ...] = ()

    def labels(self, names):
        keys = dict(zip(self.targets, names, strict=True))
        labels = []
        for t in self.times:
            boundary = " · possible scene change" if t in self.cuts else ""
            labels.append(f"{keys.get(t, 'Context only')} at {t:.3f}s{boundary}")
        return labels


def description_schema(size: int):
    """Require one caption for every local image position. The host owns the timestamps."""
    return create_model("FrameDescriptions", __config__=ConfigDict(extra="forbid"),
                        **{f"image_{i}": (str, ...) for i in range(1, size + 1)})


class FrameReading(BaseModel):
    """Local position binds a response to pixels. Labels describe appearances only."""

    position: int = Field(strict=True)
    labels: list[str]
    uncertain: list[str]
    note: str


class FrameBatch(BaseModel):
    """Each image needs its own row, including empty and ambiguous frames."""

    rows: list[FrameReading]


class CandidateType(BaseModel):
    """A name mentioned by the source and visual cues to test, never a sighting."""

    mention: str = Field(min_length=1)
    label: str = Field(min_length=1)
    markers: str = Field(min_length=1)


class VisualGuide(BaseModel):
    """Keep the possible vocabulary separate from any claims of visual presence."""

    candidates: list[CandidateType] = Field(max_length=16)


class Identity(BaseModel):
    """A question-level identity shared by visually equivalent appearances."""

    label: str = Field(min_length=1, description="Canonical identity at the requested level of equivalence.")
    status: Literal["confirmed", "uncertain", "excluded"] = Field(
        description="Confirmed requires both an identifiable class and eligibility for this measurement.")
    basis: str


class IdentityCatalog(BaseModel):
    """Names at the requested granularity, including explicit exclusion categories."""

    groups: list[Identity] = Field(min_length=1)

    def unique(self) -> list[Identity]:
        """One key per exact name. Conflicting classifications require a closer look."""
        named = {}
        for group in self.groups:
            label = group.label.strip()
            if not label:
                raise ValueError("An identity needs a nonempty name.")
            if label not in named:
                named[label] = group.model_copy(update={"label": label})
                continue
            previous = named[label]
            if previous.status != group.status:
                previous.status = "uncertain"
            if group.basis != previous.basis:
                previous.basis += " " + group.basis
        return list(named.values())


class VisualClass(Identity):
    """The host binds a resolved identity back to its input descriptors."""

    refs: list[int]  # A proposed type can be absent from every survey descriptor.


class VisualClasses(BaseModel):
    """Every descriptor needs an explicit disposition before Python can use it."""

    groups: list[VisualClass]


def identity_schema(refs, names):
    """Require one declared class name per input. Share the enum across all slots."""
    class Category(RootModel[Literal[tuple(names)]]):
        pass

    return create_model("Assignments", **{f"d{i}": (Category, ...) for i in refs})


# Register each evidence operation once. Its name, inputs and public result
# description drive the catalog and role-specific action alternatives.
LOOKUPS = {
    "calculate": ("text", "expression using + - * / or round(value, places), ties away from zero "
                  "(round_even for ties to even) → arithmetic result"),
    "acquire_resource": ("source", "URL or file ID → stored file receipt"),
    "list_artifacts": ("source", "optional parent ID → file catalog"),
    "inspect_file": ("source", "file → metadata"),
    "inspect_metadata": ("source", "media URL → properties"),
    "analyze_spreadsheet": ("source", "XLSX, CSV or TSV file only → table data"),
    "troubleshoot": ("source", "failure ID → recovery guidance"),
    "read_file": ("source offset", "file and offset → byte excerpt"),
    "get_evidence": ("source offset", "observation ID or ID/frames or ID/frame_id and character offset → stored evidence"),
    "web_search": ("text", "information need → ranked source findings"),
    "search_evidence": ("text", "query → matching observations and files"),
    "retrieve_webpage": ("source text", "URL and query → page findings"),
    "read_storyboard": ("source text", "video → sparse visual preview"),
    "analyze_image": ("source text", "image and query → visual observations"),
    "analyze_audio": ("source text", "audio and query → speech observations"),
    "read_document": ("source text", "text, PDF, DOCX or PPTX and query → document findings"),
    "read_wikipedia": ("source text as_of", "article URL and optional revision cutoff → source findings"),
    "read_captions": ("source text language", "media → timed text"),
    "analyze_video": ("source text video", "video and query → sampled observations or frame measurements"),
}
EvidenceTool = Literal[tuple(LOOKUPS)]
Tool = Literal[EvidenceTool, "execute_python"]
EnvironmentTool = Literal["inspect_environment", "install_packages", "reset_environment"]
ENVIRONMENT_TOOLS = get_args(EnvironmentTool)

LOOKUP_ARGS = {name: fields.split() for name, (fields, _) in LOOKUPS.items()}
LOOKUP_FIELDS = {
    shape: tuple(name for name, (fields, _) in LOOKUPS.items() if fields == shape)
    for shape in dict.fromkeys(fields for fields, _ in LOOKUPS.values())
}
TOOL_SUMMARIES = {
    **{name: summary for name, (_, summary) in LOOKUPS.items()},
    "compute": "method and inputs → reviewed Python result",
    "inspect_environment": "dependencies → workspace availability",
    "install_packages": "package names → installation status",
    "reset_environment": "current workspace → fresh workspace",
}


class ToolResult(BaseModel):
    """Normalized evidence envelope, checked before adding any reader output to memory."""

    text: str
    files: list[str]
    urls: list[str]


class ResearchStep(BaseModel):
    """Source operations and the historical done marker used in old recordings.

    The registry gives delegated researchers separate completed and blocked
    outcomes. A generated program can request evidence operations only.
    """

    action: Literal[Tool, "done"]
    source: str
    text: str
    offset: int
    video: VideoOptions | None
    language: str | None = None
    package: Literal["pypdf", "openpyxl"] | None = None
    as_of: str | None = None

    def with_question(self, question: str):
        """Bind caller-supplied links without silently delegating the whole question."""
        # Resolve a shorthand ID only when it uniquely identifies a link in
        # the user's question. Never reconstruct a URL from a search result.
        if self.action in {"inspect_metadata", "analyze_video", "analyze_audio", "read_captions",
                           "analyze_image", "read_storyboard", "read_document", "retrieve_webpage"}:
            if not self.source.startswith(("https://", "http://", "file_")):
                links = re.findall(r"https?://[^\s<>]+", question)
                identifiers = re.findall(r"[\w-]{8,}", self.source)
                if len(links) == 1:
                    link = source_url(links[0])
                    mentioned = re.findall(r"https?://[^\s<>]+", self.text)
                    if len(mentioned) == 1 and source_url(mentioned[0]) == link:
                        # The reader sometimes puts the link in its question.
                        # Bind only an exact match and retain any focused query.
                        query = "" if self.text.strip() == mentioned[0] else self.text
                        self = self.model_copy(update={"source": link, "text": query})
                    elif (not self.source or any(token in link for token in identifiers)
                          or re.fullmatch(r"(?:(?:the|provided|linked|supplied|youtube) )*"
                                          r"(?:video|audio|clip|document|image|page|file)(?: metadata)?",
                                          self.source.strip(), re.I)):
                        self = self.model_copy(update={"source": link})
        if self.action == "read_captions" and self.language:
            # Providers index tracks by language tags. Keep explicit regional
            # codes unchanged and let the reader validate unknown inputs.
            tags = {"english": "en", "french": "fr", "spanish": "es", "german": "de",
                    "polish": "pl", "japanese": "ja", "arabic": "ar", "italian": "it",
                    "portuguese": "pt", "chinese": "zh"}
            language = self.language.strip().lower()
            self = self.model_copy(update={"language": tags.get(language, language)})
        if self.action == "analyze_video" and self.video and self.video.start == self.video.end == 0:
            # Empty whole-file defaults occasionally arrive as end=0. Preserve
            # track choice and comparison, delegate sampling to the video reader.
            self = self.model_copy(update={"video": self.video.model_copy(update={
                "end": None, "fps": None, "strategy": "adaptive", "detail": None,
            })})
        if self.action == "web_search" and not self.text.strip():
            # Some models put their explicit keywords in the URL field. Accept
            # only plain search phrases here. Normal query screening, logging
            # and duplicate detection still happen in the toolbox.
            phrase = self.source.strip()
            if (phrase and phrase != question.strip() and " " in phrase
                    and re.fullmatch(r"""[\w .,:’'"()-]{1,300}""", phrase)
                    and not re.search(r"(?i)\b(?:file_|e\d+\b|sk-|hf_|bearer\b|https?:)", phrase)):
                return self.model_copy(update={"text": phrase, "source": ""})
        if self.action == "analyze_spreadsheet":
            return self.model_copy(update={"text": ""})
        readers = {"read_wikipedia", "read_storyboard", "read_captions", "analyze_image", "analyze_audio",
                   "analyze_video", "read_document", "retrieve_webpage"}
        if self.action in readers and not self.text.strip():
            # A missing focus requests a descriptive read. Only an explicit
            # instruction from the director can assign a specific inference.
            return self.model_copy(update={"text": "Describe the supplied material. Preserve locations, "
                                                   "observed details and any unreadable portions."})
        return self


class PlanningDocumentRead(ResearchStep):
    """Host-only request to extract source text before a task is fully defined."""

    action: Literal["read_document"] = "read_document"
    text: str = "Extract the document text for planning."
    offset: int = 0
    video: None = None


class WorkspaceStep(ResearchStep):
    """Setup is a controller action. Readers and generated need() requests cannot install."""

    packages: list[str] | None = Field(default=None, max_length=32, description="Distributions for install_packages.")
    modules: list[str] | None = Field(default=None, max_length=32, description="Top-level imports to check.")
    commands: list[str] | None = Field(default=None, max_length=32, description="Executable names to locate.")


def operation_role(schema):
    """Keep the caller's permissions across variants, regardless of the class name."""
    if schema is ResearchStep:
        return "delegated_researcher"
    return getattr(schema, "caller_role", "director")


@lru_cache
def read_only(schema, *, observe_first=False):
    """Omit execution actions and, when an input is still required, arithmetic."""
    blocked = {*ENVIRONMENT_TOOLS, "compute", "execute_python"}
    if observe_first:
        blocked.add("calculate")
    allowed = tuple(a for a in get_args(schema.model_fields["action"].annotation) if a not in blocked)
    restricted = create_model(schema.__name__, __base__=ResearchStep, action=(Literal[allowed], ...))
    restricted.caller_role = operation_role(schema)
    restricted.read_only = True
    return restricted


class StrictInput(BaseModel):
    """External action arguments reject undeclared fields and non-finite numbers."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def _assignment_variants(schema):
    """Expose the cross-field rule as nested alternatives for structured outputs."""
    properties = schema.pop("properties")
    schema.pop("type")
    schema.pop("additionalProperties")
    schema.pop("required")
    variants = []
    for scopes, identifier in ((["question", "research"], {"type": "null"}),
                               (["subgoal"], {"type": "string", "pattern": r"\S"})):
        fields = dict(properties, scope={"type": "string", "enum": scopes}, subgoal_id=identifier)
        variants.append(dict(type="object", properties=fields, required=list(fields), additionalProperties=False))
    schema["anyOf"] = variants


class Assignment(StrictInput):
    """A director's target. Only question scope can supply a submission candidate."""

    model_config = ConfigDict(json_schema_extra=_assignment_variants)
    scope: Literal["question", "subgoal", "research"]
    target: str = Field(pattern=r"\S", description="Exact original question, subgoal target or focused question.")
    subgoal_id: str | None = Field(default=None, pattern=r"\S")

    @model_validator(mode="after")
    def check_subgoal_id(self):
        if (self.scope == "subgoal") != (self.subgoal_id is not None):
            raise ValueError("Subgoal assignments require an ID. Other scopes require a null subgoal ID.")
        return self


class ScopedCandidate(StrictInput):
    """A capability's claim, pending director validation and any required review."""

    assignment: Assignment
    answer: str = Field(min_length=1)
    references: list[str] = Field(min_length=1)


class InvestigationConclusion(StrictInput):
    """Public support for one proposed answer. The director supplies the stop reason."""

    supporting_observations: list[str] = Field(description=(
        "Active IDs for the decisive findings. An excerpt refers to its original. Use [] for givens alone."))
    justification: str = Field(pattern=r"\S", max_length=800, description=(
        "Briefly state the decisive details, how the task rule applies and what follows. Resolve contrary claims."))
    remaining_uncertainties: list[str] = Field(description=(
        "Include flagged uncertainties in the evidence you rely on and explain why they cannot change "
        "the answer. Include other residual limitations. Use [] when none apply."))
    # Older captures lack this field. Live structured calls must supply it.
    evidence_status: Literal["sufficient", "qualified", "insufficient"] | SkipJsonSchema[None] = Field(
        default_factory=lambda: None, description=(
            "Sufficient if the evidence establishes the requested answer. Qualified if unresolved details "
            "cannot change it. Insufficient if a missing fact or competing interpretation could change it."))
    confidence: Literal["low", "medium", "high"] = Field(description=(
        "Investigator's confidence in the answer, separate from independent verification."))


class SourceMatch(StrictInput):
    """Bind the required name to a reading of that specific source."""

    source: str = Field(description=(
        "Exact entry from requirements.named_sources. Cite each requested edition or version "
        "in source_qualifiers, repeating the name for separate readings."))
    evidence_id: str = Field(description="Observation ID identifying and inspecting this source.")
    identity_quote: str = Field(default_factory=str, description=(
        "For a described source copy one continuous heading, sentence or row containing the key and qualifiers. "
        "The answer may appear elsewhere. Never join excerpts. Only a named issuer may appear separately "
        "in publisher_quote. Use one match per source_identifiers group under the exact source clause, "
        "even when clauses share a reading. Leave empty only for a literal name."))


class SourceReference(StrictInput):
    """A pointer with its factual relevance, without an interpretation of the answer."""

    source: str = Field(min_length=1, description="A URL, file ID or observation ID.")
    relevance: str = Field(min_length=1)


class FrameTask(StrictInput):
    """Video measurement settings travel with the video request only."""

    unit: str = Field(min_length=1)
    grouping: str = Field(min_length=1)
    aggregate: str = Field(min_length=1)
    sampling: Literal["shots", "adaptive", "combined", "keyframes", "requested"]


class NextStep(StrictInput):
    """Single strict action envelope. A role-specific subclass binds the allowed variants.

    Old recordings sent a flat action with placeholders. Accept that shape at the
    replay boundary only. The wire schema and stored step contain only real inputs.
    """

    step: StrictInput
    caller_role: ClassVar[str] = "director"
    variants: ClassVar[dict[str, type[StrictInput]]] = {}

    @model_validator(mode="before")
    @classmethod
    def from_recording(cls, value):
        if cls.caller_role == "delegated_researcher" and "completed" in cls.variants and isinstance(value, dict):
            # A historical done had no reason. Preserve unknown fields so the
            # strict envelope still rejects unauthorized arguments.
            step = value.get("step", value)
            if isinstance(step, dict) and step.get("action") == "done":
                converted = dict(step, action="completed", text=step.get("text") or "Historical delegation ended.")
                value = dict(value, step=converted) if "step" in value else converted
        if not isinstance(value, dict) or "action" not in value:
            return value
        variant = cls.variants.get(value["action"])
        if not variant:
            raise ValueError("Action unavailable for this role.")
        if {"source", "text", "offset", "video"} <= value.keys():
            # Historical tools accepted empty placeholders for unrelated arguments.
            value = {k: v for k, v in value.items()
                     if k in variant.model_fields or k not in WorkspaceStep.model_fields
                     or v not in (None, "", 0, [])}
            if value["action"] == "investigate":
                source = value.pop("source", "")
                value.setdefault("sources", [dict(source=source, relevance="Supplied reference")] if source else [])
        return {"step": value}

    @property
    def action(self) -> str:
        return self.step.action

    @property
    def text(self) -> str:
        return getattr(self.step, "text", "")

    @text.setter
    def text(self, value: str):
        self.step.text = value

    @property
    def source(self) -> str:
        return getattr(self.step, "source", "")

    @source.setter
    def source(self, value: str):
        self.step.source = value

    def __getattr__(self, name):
        # Adapt shared reader helpers without adding irrelevant defaults to the schema.
        if name.startswith("_"):
            return super().__getattr__(name)
        if name == "offset":
            return getattr(self.step, name, 0)
        if name in WorkspaceStep.model_fields or name in {"method", "assignment", "measurement", "sources", "conclusion"}:
            return getattr(self.step, name, None)
        return getattr(self.step, name)

    def model_copy(self, *, update=None, deep=False):
        if update and "step" not in update:
            fields = type(self.step).model_fields
            update = {"step": self.step.model_copy(update={k: v for k, v in update.items() if k in fields})}
        return super().model_copy(update=update, deep=deep)

    def with_question(self, question: str):
        return ResearchStep.with_question(self, question)
