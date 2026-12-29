"""Typed interfaces between planning, action selection and independent assessment."""

from typing import Literal

from ...tools.contracts import EnvironmentTool, NextStep, ResearchStep, Tool, WorkspaceStep
from ..delegation import DelegatedResult
from ..workflow import WorkflowState


DirectorTool = Literal[Tool, EnvironmentTool, "compute"]


class Action(WorkspaceStep):
    """Only the director owns strategy, delegation and candidate selection."""

    action: Literal[DirectorTool, "evaluate", "finish", "replan", "investigate"]


class Lookup(WorkspaceStep):
    """Gather a required observation before proposing a direct answer."""

    action: Literal[DirectorTool, "replan", "investigate"]


class EvidenceAction(WorkspaceStep):
    """After a repeated unsupported answer, change methods or end the investigation."""

    action: Literal[DirectorTool, "replan", "investigate", "blocked"]


class LLMAgentState(WorkflowState, total=False):
    """The model proposes one step. The director validates it before dispatch."""

    # The director binds this choice for tools, delegated research or evaluation.
    decision: NextStep | Action | EvidenceAction | ResearchStep
    # A code delegate reports an audited result, missing input or blocked run.
    delegated_result: DelegatedResult
    # The director authorizes a requested input before resuming the same program.
    pending_program: DelegatedResult | None
