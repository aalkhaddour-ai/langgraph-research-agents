"""Model-written programs, their checked return values and the graph state."""

import ast
import re
from decimal import Decimal
from typing import ClassVar, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from ..workflow import WorkflowState
from ...tools.contracts import (
    Assignment, EnvironmentTool, EvidenceTool, InvestigationConclusion, NextStep, ResearchStep, VideoOptions,
    WorkspaceStep,
)


class Program(BaseModel):
    """The code writer chooses its own algorithm and additional libraries."""

    stage: Literal["collect", "compute"] = Field(
        default="compute", description="collect for missing evidence, compute for available data")
    objective: str = Field(description="Operation and expected result, separate from its Python envelope.")
    response_to_review: str = Field(default="", description=(
        "On retry, address blockers with changes or a checkable defense. Otherwise leave empty."))
    packages: list[str] = Field(description="Dependencies to install in the isolated workspace.")
    code: str = Field(min_length=1, max_length=62_000, description="Executable source matching the requested interface.")


class GridProgram(Program):
    """Share only a public type name with the independent decoder."""

    state_type: str = Field(description="Qualified public class of the state returned by build_state.",
                            pattern=r"^[a-zA-Z_]\w*(\.\w+)*$", max_length=120)


class StateReader(BaseModel):
    """The state reader writes an inverse mapping without seeing the builder."""

    code: str = Field(min_length=1, max_length=12_000)


class ProgramReview(BaseModel):
    """Recorded approval and actionable defects for an executed measurement."""

    issues: list[str]
    approved: bool


def _literals(node):
    """Read program literals without executing code or matching text in comments."""
    if isinstance(node, ast.Constant):
        yield str(node.value)
    elif (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd))
          and isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float)):
        value = node.operand.value
        yield str(-value if isinstance(node.op, ast.USub) else value)
    else:
        for child in ast.iter_child_nodes(node):
            yield from _literals(child)


class InputConflict(BaseModel):
    """Two literal inputs for the same field. The model identifies the field."""

    source: str = Field(description="question or one supporting observation ID.")
    observed: str = Field(description="Exact input value copied from that source.")
    used: str = Field(description="Conflicting program literal, without enclosing quotes.")

    def grounded(self, context: dict) -> bool:
        """Only an observable substitution can send a program back to the code writer."""
        source = context["question"] if self.source == "question" else next((
            row["text"] for row in context["evidence"] if row["id"] == self.source
            and not row["provenance"].get("provisional")
            and row["provenance"].get("scope") not in {"receipt", "catalog", "search", "computation"}
        ), "")
        observed, used = self.observed.strip(), self.used.strip()
        if not observed or not used or observed.casefold() == used.casefold():
            return False
        number = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
        if all(re.fullmatch(number, v) for v in (observed, used)):
            if Decimal(observed) == Decimal(used):
                return False
        # A digit inside a decimal or another identifier is not an observation.
        if not re.search(r"(?<![\w.+-])" + re.escape(observed) + r"(?!\w|\.\d)", source):
            return False
        try:
            return used in _literals(ast.parse(context["program"]["code"]))
        except (SyntaxError, ValueError, RecursionError):
            return False


class ExecutionAudit(BaseModel):
    """Only these two findings can stop an executed answer reaching evaluation."""

    blocker: Literal["none", "wrong_input", "hardcoded_answer"]
    detail: str = Field(description="Concrete defect, or a brief question about interpretation. Empty if clear.")
    conflict: InputConflict | None = Field(default=None, description="Required only for wrong_input.")


class Request(ResearchStep):
    """Only a typed request can cross from the offline interpreter to the host."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    source: str = ""
    text: str = ""
    offset: int = Field(default=0, ge=0)
    video: VideoOptions | None = None


class Output(BaseModel):
    """An execution either needs evidence, needs a revision or proposes a result."""

    model_config = ConfigDict(extra="forbid")
    request: Request | None = None
    problem: str = ""
    answer: str = ""
    evidence: list[str] = Field(default_factory=list)
    facts: dict = Field(default_factory=dict)


class Collect(WorkspaceStep):
    """A missing observation may require a tool, a program or a revised plan."""

    caller_role: ClassVar[str] = "researcher"
    action: Literal[EvidenceTool, EnvironmentTool, "compute", "replan"]


class Research(Collect):
    """Choose one observation, pass data to Python, or propose a direct fact."""

    # Only the host chooses whether a proposal goes to review or submission.
    action: Literal[EvidenceTool, EnvironmentTool, "compute", "evaluate", "replan"]


class EvidenceAction(Collect):
    """Resolve a repeated review gap or explain why no permitted check remains."""

    action: Literal[EvidenceTool, EnvironmentTool, "compute", "replan", "blocked"]


class CodeAgentState(WorkflowState, total=False):
    """The Python director distinguishes program outcomes from graph routes."""

    # The researcher or planning inspection chooses one authorized action.
    lookup: NextStep | ResearchStep | None
    # One researcher proposal, consumed on the next director visit. Never inherited by a revised answer.
    proposal_support: InvestigationConclusion | None
    # The writer records a checked version for execution, repair and auditing.
    program: Program
    # The director preserves the target across need, revision and resume.
    program_assignment: Assignment | None
    # The runner or researcher offers the director a result or input request.
    output: Output
    # Only an audited execution may supply a delegated candidate to its parent.
    delegated_status: Literal["audited", "need", "blocked"]
    # The director distinguishes active computation from research proposals.
    computed: bool
    # The runner freezes the exact input scope for the audit and answer review.
    bound_inputs: dict
