"""Independently check inputs and score direction for a ranked search."""

import json
from pydantic import BaseModel, Field
from ...prompts.shared import RANKED_REVIEW
from ...tools.visual_state import positions
from ..contracts import Assessment, SpecialistBasis
from ..formatting import planned_answer
from .checks import review_candidate
from .grounding import check_basis
from .obligations import reviewer_input


class SetupChecks(BaseModel):
    """The host has compared every position against the independent native readback."""

    actor_matches: bool = Field(description="The side to move or optimization objective matches the task.")
    legal_choice: bool = Field(description="The answer represents the solver's selected admissible action.")
    scores_aligned: bool = Field(description="Scores share a scale with neutral zero and favor the intended actor.")
    explanation: str = Field(min_length=1, description="Brief factual basis for these setup checks.")


class SearchChecks(SetupChecks):
    """A general search also needs a check on the supplied input state."""

    state_matches: bool = Field(description="The solver used the actual inputs and constraints.")


class GridSetup(SetupChecks, SpecialistBasis):
    """Independent review using the host's verified native readback."""


class SearchSetup(SearchChecks, SpecialistBasis):
    """Independent review of the setup and the supplied inputs."""


def _ranked_setup(scoped, facts):
    """Compare native positions directly and remove the display matrix from the checklist."""
    for row in scoped["evidence"]:
        if row.get("tool") != "analyze_image":
            continue
        try:
            grid = json.loads(row["text"])
        except ValueError:
            continue
        if not isinstance(grid, dict) or not grid.get("centered_symbols"):
            continue
        if "state_cells" not in facts:
            return None
        try:
            expected = positions(grid)
        except (ValueError, KeyError, TypeError):
            return None
        if facts["state_cells"] != expected or facts.get("matched_cells") != len(expected):
            return None
        row["text"] = json.dumps(dict(native_readback_matches=True,
                                      column_row_symbol=expected, uncertainties=grid.get("uncertainties", [])))
        return GridSetup
    return SearchSetup


def assess_ranked(models, snapshot, page, plan):
    """Bind the candidate to a single execution before asking about its setup."""
    candidate, question = snapshot["candidate"], snapshot["question"]
    # Direct code passes its own inputs. The LLM agent cites a delegated
    # computation and the source observations that were supplied to it.
    refs = snapshot.get("references", [])
    facts = snapshot.get("facts", {})
    if not snapshot.get("code"):
        for row in reversed(snapshot["evidence"]):
            proof = row["provenance"].get("computation")
            if (isinstance(proof, dict) and isinstance(proof.get("inputs"), list)
                    and planned_answer(row.get("text", ""), question, plan) == candidate):
                refs = [row["id"], *proof.get("inputs", [])]
                facts = proof.get("facts", {})
                break
    scoped = dict(snapshot, evidence=[dict(row) for row in snapshot["evidence"] if row["id"] in refs])
    # Keep all ordinary citation, provenance and formatting checks. The host
    # can reject an unsupported result before spending another evaluator call.
    result = review_candidate(Assessment(
        sufficient=True, grade="strong", confidence="medium", support="", concerns=[],
        supporting_evidence=refs, derived_answer=candidate, gaps="", contradictions="",
    ), scoped, page, plan)
    if not result.sufficient:
        result.grade, result.confidence = "weak", "low"
        if not result.next_check:
            result.next_check = "Check computation inputs and citations against the source observations."
            result.objection = "input"
        return result
    schema = _ranked_setup(scoped, facts)
    if schema is None:
        return result.model_copy(update=dict(sufficient=False, grade="weak", confidence="low",
            objection="input", gaps="Missing or inconsistent native coordinate readback.",
            next_check="Rebuild the state using the recorded absolute coordinates and verify the mapping.",
            concerns=[]))
    setup = models.structured("answer_evaluator", RANKED_REVIEW, reviewer_input(scoped), schema)
    result.support = setup.explanation
    result = check_basis(result.model_copy(update=setup.verdict_fields()), scoped, plan)
    if not result.sufficient:
        return result
    for passed, check in (
        (schema is GridSetup or setup.state_matches, "Compare the reconstructed state with the input observations."),
        (setup.actor_matches, "Check the acting side or objective against the question."),
        (setup.legal_choice, "Validate the selected action and convert it to the requested notation."),
        (setup.scores_aligned, "Check the solver's scoring perspective and scale for both alternatives."),
    ):
        if not passed:
            return result.model_copy(update=dict(sufficient=False, grade="weak", confidence="low",
                objection="method", gaps=setup.explanation, next_check=check, concerns=[]))
    return result
