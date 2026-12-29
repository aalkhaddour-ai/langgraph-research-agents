"""Shared question-to-prediction interface and neutral review schemas."""

import re
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel, Field, create_model, model_validator
from pydantic.json_schema import SkipJsonSchema

from ..benchmark.course import Task


@dataclass(frozen=True)
class Prediction:
    """Keep review metadata separate from the answer and its scoring identity."""

    answer: str
    sources: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict, compare=False)


def extract_answer(text: str) -> str:
    """Remove labels and citations outside the tags. Preserve punctuation and zeros."""
    match = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.I)
    answer = match.group(1) if match else text
    answer = re.sub(r"^\s*final answer\s*:\s*", "", answer, flags=re.I).strip()
    if not answer or "<answer>" in answer.lower():
        raise ValueError("Missing or incomplete answer.")
    return answer


class Agent(Protocol):
    """The benchmark supplies only a task. It keeps reference answers separate."""

    def __call__(self, task: Task) -> Prediction: ...


def question_contains(question: str, quote: str) -> bool:
    """Verify attribution, allowing whitespace differences. The model checks meaning."""
    phrase = " ".join(quote.split())
    return bool(phrase) and phrase in " ".join(question.split())


class FactCheck(BaseModel):
    """One material input to a verdict. Derivations belong in the support summary."""

    fact: str = Field(min_length=1)
    basis: Literal["given", "common_knowledge", "evidence", "missing", "contradicted"]
    references: list[str] = Field(description=(
        "For given, verbatim question excerpts. For stable common knowledge, []. "
        "For evidence, supporting e-IDs or "
        "'facts' for the current Python result. For gaps or conflicts, relevant e-IDs if any."
    ))


SemanticStatus = Literal["supported", "unsupported", "ambiguous", "contradicted"]


class ReviewGround(BaseModel):
    """A checkable reason for accepting, qualifying or rejecting a result."""

    disposition: Literal["supports", "blocks", "qualifies"]
    requirement: str = Field(min_length=1)
    origin: Literal["explicit", "logical", "evidence", "interpretation", "preference"]
    references: list[str] = Field(description="Exact task quotes, cited observation IDs or current Python facts.")
    justification: str = Field(min_length=1, description="Why this follows from those references.")
    impact: str = Field(min_length=1, description="How it bears on the specific requested result.")


class Interpretation(BaseModel):
    """The consequence of one plausible reading of a disputed instruction."""

    reading: str = Field(min_length=1)
    answer: str = Field(description="Result under this reading, empty if unknown.")
    justification: str = Field(min_length=1, description="Basis in the task or evidence for this reading.")
    preferred: bool = Field(description="True only for a substantially better supported reading. Explain why.")


class ReviewBasis(BaseModel):
    """Provider schemas require these fields. Historical reviews may omit them."""

    # None preserves historical recordings across a serialize / replay cycle.
    # The provider must always return an array, even if it cannot justify a verdict.
    grounds: list[ReviewGround] | SkipJsonSchema[None] = None
    interpretations: list[Interpretation] = Field(default_factory=list)


class SpecialistBasis(ReviewBasis):
    """A blind classification or setup review cannot certify the candidate on its own."""

    semantic_status: SemanticStatus | SkipJsonSchema[None] = None
    next_check: str = Field(default_factory=str)

    def verdict_fields(self) -> dict:
        """Do not replace an older checklist's host verdict with a missing status."""
        return {key: getattr(self, key) for key in SpecialistBasis.model_fields
                if key in self.model_fields_set and getattr(self, key) is not None}


class Assessment(ReviewBasis):
    """Assess one claim. Cite observation IDs and describe gaps without routing work."""

    # The strict response schema asks for the audit. Older saved reviews omit it.
    fact_checks: list[FactCheck] = Field(default_factory=list, min_length=1)
    supporting_evidence: list[str]
    derived_answer: str = Field(default_factory=str, description=(
        "Bare answer derived from the checked facts in the requested format. "
        "Empty if the evidence cannot establish a result."
    ))
    support: str
    concerns: list[str] = Field(description="Nonblocking caveats and resolved conflicts.")
    gaps: str = Field(description="Missing evidence that could change the answer. Empty if none.")
    contradictions: str = Field(description="Unresolved conflicts affecting the answer. Empty if none.")
    confidence: Literal["low", "medium", "high"]
    sufficient: bool
    semantic_status: SemanticStatus = Field(default_factory=lambda data: (
        "supported" if data.get("sufficient") else
        "contradicted" if data.get("contradictions", "").strip() else "unsupported"))
    # Old traces can omit the grade. New structured requests require a named level.
    grade: Literal["proven", "strong", "weak"] | SkipJsonSchema[None] = Field(default=None, description=(
        "Proven by direct evidence or deduction, strong for well-supported but nonconclusive facts, weak otherwise."))
    next_check: str = Field(default_factory=str, description=(
        "On rejection, specify a feasible test using available tools, or explain why none is available."))
    objection: Literal["none", "input", "method", "coverage", "attribution", "conflict", "comparison"] = Field(
        default_factory=lambda: "none", description="Primary unresolved factual objection, independent of wording.")

    @model_validator(mode="after")
    def consistent_verdict(self):
        """A conflicting flag can withhold approval, never confer it."""
        if self.semantic_status != "supported":
            self.sufficient = False
        elif not self.sufficient:
            self.semantic_status = "contradicted" if self.contradictions.strip() else "unsupported"
        return self

    def model_copy(self, *, update=None, deep=False):
        """Pydantic skips validators on copy. Keep host vetoes consistent with the verdict."""
        result = super().model_copy(update=update, deep=deep)
        if update and ("sufficient" in update or "semantic_status" in update):
            return result.consistent_verdict()
        return result

    @classmethod
    def for_evidence(cls, ids):
        """Constrain citations to this snapshot. Also check membership after parsing."""
        if not ids:
            return cls
        references = Field(json_schema_extra={"items": {"type": "string", "enum": ids}})
        return create_model("Assessment", __base__=cls, supporting_evidence=(list[str], references))
