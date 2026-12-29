"""The last request is a choice from the available information, never a tool call."""

from typing import Literal, get_args

from openai import APIConnectionError, AuthenticationError, OpenAIError
from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from ..memory.citations import anchor, literal_texts
from ..models import BudgetExhausted, IncompleteModelResponse, Models
from ..prompts.shared import SELECT_READING, selection_instructions
from ..tools.contracts import InvestigationConclusion, SourceMatch
from ..tools.failures import ToolUnavailable, source_key
from .conclusion import (ReadingContrast, SynthesisInput, interpretation_groups, set_interpretation_options,
                         supported_contrast, supported_synthesis, supports_proposal, synthesis_sources)
from .formatting import has_strict_format, list_delimiter, output_issue, planned_answer, presentation, with_format_quotes
from .planning.requirements import (allows_answer_without_reading, eligible_reading, external_observation,
                                    identifies_readings, reading_sources, requests_properties, task_directions)
from .review.evidence import _calculated_answer, _valid_calculation


AnswerMode = Literal["review", "direct", "final"]
ANSWER_MODES = get_args(AnswerMode)
DEFAULT_ANSWER_MODE: AnswerMode = "final"


class NoConcreteAnswer(ValueError):
    """Selection completed without an answer that can be submitted."""


def final_input(state: dict, proposal: str, reason: str, *, conclusion: InvestigationConclusion | None = None,
                program_receipt: dict | None = None) -> dict:
    """Keep the original output contract, observations and any direct calculation.

    Delegated computations already appear in working memory. Direct Code results
    carry their inputs and facts on the output instead. Neither needs a verdict.
    """
    fields = ("output_contract", "deliverable", "answer_type", "output_format", "sort_order", "count_label")
    contract = {k: state["plan"][k] for k in fields if state["plan"].get(k)}
    extra = {}
    if conclusion:
        extra["conclusion"] = conclusion.model_dump(exclude_none=True)
        if criteria := (state.get("requirements") or {}).get("criteria"):
            extra["planned_criteria"] = criteria
    if program_receipt:
        # A delegated result already has an observation. A direct result has
        # only the execution record, so supply its facts once, under the same cap.
        receipt = program_receipt.copy()
        if facts := receipt.pop("facts", None):
            extra["calculation"] = dict(facts=facts, references=receipt["references"])
        extra["program_observation_id"] = receipt.pop("facts_reference", None)
        extra["audited_program"] = receipt
    output = state.get("output")
    if output and not program_receipt and not state.get("computed") and (output.facts or output.evidence):
        extra["calculation"] = dict(facts=output.facts, references=output.evidence)
    return decision_input(state, reason, plans=[contract], proposal=proposal, **extra)


class Selection(BaseModel):
    """Keep the disposition separate from the answer. Older captures omitted it."""

    basis: str = Field(default_factory=str, description=(
        "Briefly state what follows from the decisive details under the user's rule. "
        "For a blocker, identify the missing fact or conflict and how it affects the answer."))
    limitation: Literal["none", "residual", "missing", "conflict"] = Field(
        default_factory=lambda: "none", description=(
            "Residual uncertainty allows an answer. Missing essential information or an unresolved "
            "material conflict prevents one. Classify the result after any correction."))
    decision: Literal["keep", "correct", "unresolved"] = Field(
        default_factory=lambda: "keep",
        description="Keep the proposal or choose a result when none exists, correct it, or report a blocking gap.")
    answer: str = Field(description="One bare value in the requested format. Empty when unresolved.")
    best_guess: SkipJsonSchema[str] = Field(default_factory=str)  # Read archived responses only.
    reference: str = Field(default_factory=str, description=(
        "Cite the observation ID or 'question' for a supplied choice or task requirement."))
    quote: str = Field(default_factory=str, description=(
        "Exact words in that observation or requirement supporting the replacement."))


class SynthesisSelection(Selection):
    """Only available for a first conclusion from mandatory readings."""

    decision: Literal["correct", "synthesize", "unresolved", "keep"]
    inputs: list[SynthesisInput] = Field(default_factory=list)


class InterpretationSelection(Selection):
    """Resolve competing interpretations separately from literal source corrections."""

    decision: Literal["keep", "correct", "reconcile", "unresolved"]
    contrast: ReadingContrast | None = None


def _selection_schema(context: dict) -> type[Selection]:
    if context.get("cited_interpretations"):
        return InterpretationSelection
    return SynthesisSelection if context.get("synthesis_sources") else Selection


class ReadingSelection(BaseModel):
    """A final extraction from identified material has no best-guess alternative."""

    answer: str
    source_matches: list[SourceMatch]
    reference: str
    quote: str
    basis: str


def reading_input(state: dict, reason: str) -> dict:
    """Show only active external readings. Receipts, search hints and stale revisions cannot be cited."""
    requirements = state["requirements"]
    context = dict(question=state["question"], requirements=requirements, stopped=reason,
                   output_contract=state["plan"]["output_contract"])
    memory = state["memory"]
    ids = [row.id for row in memory.get_observations(evidence_only=True)
           if row.kind == "fact" and external_observation(
               dict(urls=row.urls, provenance=row.provenance), requirements.get("evidence_need"))]
    context["evidence"] = memory.context.rows(
        "final_decision", ids=ids, evidence_only=True, instructions=SELECT_READING,
        schema=ReadingSelection, other_inputs=context, attachments=[], share_text=True)
    return context


def select_reading(models: Models, context: dict) -> ReadingSelection | None:
    """Use the protected call for a directly supported answer after a last tool operation."""
    if not context["evidence"]:
        return None
    try:
        reply = models.structured("final_decision", SELECT_READING, context, ReadingSelection, final=True)
    except AuthenticationError:
        raise
    except IncompleteModelResponse:
        context["selection_failure"] = "incomplete"
        return None
    except BudgetExhausted:
        context["selection_failure"] = "budget_exhausted"
        return None
    except (OpenAIError, ValueError):
        context["selection_failure"] = "invalid_response"
        return None
    rows = {row["id"]: row for row in context["evidence"]}
    required = set(context["requirements"]["named_sources"])
    if {match.source for match in reply.source_matches} != required:
        return None
    for name in required:
        links = [(rows.get(match.evidence_id, {}), match.identity_quote)
                 for match in reply.source_matches if match.source == name]
        if not identifies_readings(context["requirements"], name, links):
            return None
    if (reply.reference not in {match.evidence_id for match in reply.source_matches}
            or not reply.answer.strip() or not reply.basis.strip()
            or not any(_quoted_value(text, reply.quote, reply.answer)
                       for text in literal_texts(rows[reply.reference]))):
        return None
    return reply


def _selection_row(row: dict) -> dict:
    """Keep the result and its scope. Replay manifests can duplicate every input and earlier revision."""
    data = row.get("provenance") or {}
    if not (proof := data.get("computation")):
        return row
    fields = ("answer", "facts", "inputs", "assignment", "version")
    result = {key: proof[key] for key in fields if key in proof}
    if result.get("answer") == row.get("text"):
        result.pop("answer", None)
    if data.get("assignment") == result.get("assignment"):
        result.pop("assignment", None)
    return dict(row, provenance=dict(data, computation=result))


def decision_input(state: dict, reason: str, *, program_observation_id=None, **history) -> dict:
    """Select current evidence and assessment summaries without an automatic transcript."""
    attempts = [{k: v for k, v in attempt.items() if k != "snapshot"} for attempt in state["attempts"]]
    context = dict(
        question=state["question"], attachment=state.get("attachment"), attachments=state.get("attachments", []),
        stopped=reason, actions_taken=state["steps"], attempts=attempts,
        unevaluated=[a["candidate"] for a in attempts if not a["assessment"]], **history,
    )
    if context.get("plans"):
        context["plans"] = [*context["plans"][:-1], with_format_quotes(context["plans"][-1], state)]
    requirements = state.get("requirements") or {}
    if names := requirements.get("named_sources"):
        if "proposal" in context:
            matches = [dict(match) for match in state.get("source_matches", ())]
        else:
            # The director checked the latest assessment before allowing fallback.
            # Keep its candidate and its cited readings together during selection.
            if not attempts:
                raise ValueError("No attributed proposal is available for final selection.")
            latest = attempts[-1]
            context["proposal"] = latest["candidate"]
            review = latest["assessment"] or {}
            matches = [link for link in review.get("source_matches", ())
                       if link["evidence_id"] in review.get("supporting_evidence", ())]
        context["source_matches"] = [{key: value for key, value in link.items() if value}
                                     for link in matches if link["source"] in names]
    source_ids = [link["evidence_id"] for link in context.get("source_matches", ())]
    if "source_matches" not in context and (requirements.get("required_sources") or requirements.get("web_search")):
        # A question may list every possible answer. Only a reading of the
        # required input can establish which choice the caller should receive.
        required = {source_key(source) for source in requirements.get("required_sources", ())}
        for item in state["memory"].get_observations(evidence_only=True):
            if (item.kind != "fact" or item.coverage.get("complete") is False
                    or not eligible_reading(item.provenance, requirements.get("evidence_need"))):
                continue
            sources = reading_sources(item.provenance, item.files, item.urls)
            if required.intersection(sources) or (not required and item.urls):
                source_ids.append(item.id)
        context["correction_readings"] = source_ids
        if "proposal" not in context and not attempts and (groups := synthesis_sources(state, source_ids)):
            context["synthesis_sources"] = groups
    context["allow_best_effort"] = allows_answer_without_reading(requirements) or supports_proposal(state, context)
    interpretations = interpretation_groups(state, context)
    set_interpretation_options(context, interpretations)
    builder = state["memory"].context
    request = dict(instructions=selection_instructions(context), schema=_selection_schema(context), attachments=[])
    # A preliminary reading and the subsequent calculation can share a source.
    # Allocate space for the result first, then show both in chronological order.
    supported = [item.id for item in state["memory"].get_observations(evidence_only=True)
                 if item.kind == "fact" and item.provenance.get("result_support")
                 and not item.provenance.get("excerpt_of") and not item.provenance.get("provisional")
                 and (not source_ids or item.id in source_ids)]
    cited = context.get("conclusion", {}).get("supporting_observations", ())
    alternatives = [ref for group in interpretations for ref in group]
    priority_ids = list(dict.fromkeys([*cited, *alternatives, *reversed(supported), *source_ids]))
    remaining = None
    if receipt := context.get("audited_program"):
        priority_ids = list(dict.fromkeys([*priority_ids, *receipt["references"]]))
        if program_observation_id:
            priority_ids.insert(0, program_observation_id)
        elif calculation := context.pop("calculation", None):
            remaining = builder.evidence_budget("final_decision", other_inputs=context,
                                                reserve={"calculation": calculation}, **request)
            if remaining >= 2:
                context["calculation"] = calculation
            else:
                context["calculation_omitted"] = "Program facts exceeded the evidence allowance."
                remaining = None
    context["evidence"] = builder.rows(
        "final_decision", other_inputs=context, **request, project_row=_selection_row, token_budget=remaining,
        priority_ids=priority_ids, shorten_priority=True, share_text="code" not in context)
    if program_observation_id and not any(
            row["id"] == program_observation_id and not row.get("omitted_details") for row in context["evidence"]):
        context["calculation_omitted"] = "Program facts exceeded the evidence allowance."
    if "source_matches" in context:
        visible = {row["id"] for row in context["evidence"]
                   if external_observation(row, requirements.get("evidence_need"))}
        context["source_matches"] = [link for link in context["source_matches"] if link["evidence_id"] in visible]
    set_interpretation_options(context, interpretations)
    if "correction_readings" in context:
        # A complete observation can still be shortened for this model request.
        visible = {row["id"] for row in context["evidence"]
                   if not row.get("partial") and not row.get("omitted_details")}
        context["correction_readings"] = [ref for ref in source_ids if ref in visible]
        if "synthesis_sources" in context:
            groups = synthesis_sources(state, context["correction_readings"])
            if groups:
                context["synthesis_sources"] = groups
            else:
                del context["synthesis_sources"]
    return context


def _intermediate_computation(row, question):
    """Keep subtotals visible for reasoning without promoting them to complete answers."""
    data = row.get("provenance") or {}
    scope = data.get("scope")
    if scope == "prerequisite":
        return True
    # Older calculator receipts identified intermediate work only by subgoal ID.
    if scope == "calculation" and (row.get("subgoal_id") or data.get("assignment_scope", "question") != "question"):
        return True
    if scope != "computation" and "computation" not in data:
        return False
    proof = data.get("computation") or {}
    assignments = [item["assignment"] for item in (data, proof) if item.get("assignment")]
    if row.get("subgoal_id") or not assignments:
        return True
    for task in assignments:
        if task.get("scope") != "question" or task.get("subgoal_id"):
            return True
        if task.get("target", "").split() != question.split():
            return True
    return False


def _quoted_value(source: str, quote: str, value: str) -> bool:
    """Check token boundaries in the source, including where the quote itself was cut."""
    return (anchor(source, quote) is not None
            and anchor(quote.casefold(), value.casefold()) is not None)


def _selection_plan(context):
    """Keep the last accepted contract, or the initial presentation for old recordings."""
    plans = context.get("plans") or [{}]
    plan = next((item for item in reversed(plans) if "output_contract" in item), plans[0])
    return dict(plan, count_label=context["count_label"]) if context.get("count_label") else plan


def _text_label(plan, value):
    """Allow an explicitly requested textual result while protecting quantities and numeric codes."""
    contract = plan.get("output_contract") or {}
    return (contract.get("kind") in {"literal", "word", "text"}
            and not (contract.get("unit") or contract.get("unit_symbol"))
            and any(char.isalpha() for char in value) and not any(char.isnumeric() for char in value))


def _filter_supplied_items(context, plan, delimiter, proposal, replacement):
    """Allow a narrower selection of whole items when the question supplies the data.

    The model judges the selection criterion. The host checks membership, order
    and multiplicity without treating this operation as independent verification.
    """
    if ("source_matches" in context or context.get("attachments") or context.get("attachment")
            or context.get("evidence") or context.get("calculation")):
        return False
    question = context["question"]
    if output_issue(proposal, question, plan) or output_issue(replacement, question, plan):
        return False
    original = [item.strip() for item in proposal.split(delimiter)]
    selected = [item.strip() for item in replacement.split(delimiter)]
    remaining = iter(original)
    return len(selected) < len(original) and all(
        item and item in remaining and anchor(question, item) is not None for item in selected)


def _correction(context, proposal, replacement, reference, quote, reason, *, intermediate=False):
    """Check that the proposed correction has support in the exact supplied material."""
    reading = next((
        row for row in context.get("evidence", []) if row["id"] == reference
        and not row.get("failed") and not row.get("error") and not row.get("guidance")
        and not row.get("inactive_reason") and row.get("kind", "fact") == "fact"
        and row.get("status", "success") == "success"
        and row.get("provenance", {}).get("scope") not in {"catalog", "receipt", "search"}
        and not row.get("provenance", {}).get("opaque")
        and not row.get("provenance", {}).get("provisional")), {})
    material = [context["question"]] if reference == "question" else list(literal_texts(reading))
    quoted_value = any(_quoted_value(text, quote, replacement) for text in material)
    if reading.get("provenance", {}).get("scope") == "calculation":
        quoted_value = quoted_value and _valid_calculation(reading)
    extraction = False
    delimiter = None
    quoted_operand = False
    if reference == "question" and replacement:
        plan = _selection_plan(context)
        if delimiter := list_delimiter(plan, context["question"]):
            # A literal substring of a list can still begin inside a multiword
            # item. A question-side list correction must use whole proposed items.
            quoted_value = False
            extraction = _filter_supplied_items(context, plan, delimiter, proposal, replacement)
        elif len(replacement) < len(proposal):
            extraction = anchor(proposal.casefold(), replacement.casefold()) is not None
        # A numeric replacement still needs a calculation. A requested label
        # may be selected from the question, subject to the same source checks.
        quoted_operand = bool(quoted_value and not extraction and not _text_label(plan, replacement) and any(
            _valid_calculation(row) and not row.get("inactive_reason")
            and _calculated_answer(row["text"], context["question"], plan) == proposal
            for row in context.get("evidence", ())))
        if quoted_operand:
            quoted_value = False
    if "source_matches" in context or "correction_readings" in context:
        bound_ids = {link["evidence_id"] for link in context.get("source_matches", ())}
        bound_ids.update(context.get("correction_readings", ()))
        quoted_value = quoted_value and reference in bound_ids
        extraction = extraction and any(
            row["id"] in bound_ids and any(_quoted_value(text, text, replacement) for text in literal_texts(row))
            for row in context.get("evidence", ()))
    elif reading.get("provenance", {}).get("scope") == "properties":
        # Optional files have no mandatory source IDs or evidence type.
        quoted_value = quoted_value and requests_properties(task_directions(context["question"]))
    elif reference == "question" and context.get("allow_best_effort") is False:
        quoted_value = False
    supported = bool(not intermediate and reason.strip() and quote.strip() and replacement
                     and (quoted_value or (extraction and quote in context["question"])))
    context["correction"] = dict(original=proposal, replacement=replacement, reference=reference,
                                 quote=quote, reason=reason, accepted=supported)
    if intermediate:
        context["correction"]["blocker"] = "The cited computation does not answer the whole question."
    elif quoted_operand:
        context["correction"]["blocker"] = "An input alone cannot replace the result of a calculation."
    elif supported:
        context["correction"]["support"] = "quoted_value" if quoted_value else (
            "filtered_items" if delimiter else "extraction")
    else:
        context["correction"]["blocker"] = "The cited material does not support this change."
    return supported


def _candidate(question: str, plan: dict, value: str) -> str:
    """Keep a concrete answer or an empty string, including for tagged model text."""
    if not isinstance(value, str) or not value.strip():
        return ""
    result = planned_answer(value, question, plan)
    return "" if output_issue(result, question, plan) else result


def _rank(attempt: dict) -> tuple:
    """Prefer approved, uncontradicted and supported candidates in that order."""
    review = attempt.get("assessment") or {}
    return (
        bool(review.get("sufficient")),
        not review.get("contradictions"), bool(review.get("supporting_evidence")),
        {"high": 2, "medium": 1}.get(review.get("confidence"), 0), attempt.get("step", 0),
    )


def _resolve_conclusion(context: dict, reply: Selection) -> str | None:
    """Resolve synthesis, material gaps and qualified proposals before ordinary selection.

    An empty string withholds the answer. None continues to the existing
    checks for keeping a candidate or making an attributable correction.
    """
    basis = reply.basis.strip()
    limitation = reply.limitation
    context.update(selection_decision=reply.decision, limitation=limitation)
    if limitation in {"missing", "conflict"}:
        context["selection_decision"] = "unresolved"
        context["unresolved"] = "No concrete answer established. " + (basis or "Essential evidence is missing.")
        return ""

    if reply.decision == "synthesize":
        value = _candidate(context["question"], _selection_plan(context), reply.answer)
        if value and basis and supported_synthesis(context, reply.inputs):
            context["selection_basis"] = basis
            context["synthesis_inputs"] = [item.model_dump() for item in reply.inputs]
            return value
        context["unresolved"] = "The proposed synthesis lacked complete, attributable support."
        return ""

    if reply.decision == "reconcile":
        plan = _selection_plan(context)
        original = _candidate(context["question"], plan, context["proposal"])
        replacement = _candidate(context["question"], plan, reply.answer)
        accepted = bool(original and replacement and replacement != original and basis
                        and supported_contrast(context, reply.contrast))
        edit = dict(original=original, replacement=replacement, accepted=accepted, reason=basis)
        context["correction"] = edit
        if accepted:
            edit.update(support="compared_findings", contrast=reply.contrast.model_dump())
            context["selection_basis"] = basis
        else:
            edit["blocker"] = "The comparison did not support changing the proposal."
        context["qualified_selection"] = True
        return replacement if accepted else original

    # A qualification alone cannot veto a grounded proposal or introduce a new value.
    if (limitation == "residual" and reply.decision in {"keep", "unresolved"}
            and context.get("proposal") and context.get("allow_best_effort") and basis
            and context.get("conclusion", {}).get("supporting_observations")):
        original = _candidate(context["question"], _selection_plan(context), context["proposal"])
        if original and (not reply.answer.strip() or reply.answer.strip() == original):
            context.update(qualified_selection=True, selection_basis=basis)
            return original
    if reply.decision == "unresolved":
        context["unresolved"] = "No concrete answer established. " + (basis or "The final choice was empty.")
        return ""
    return None


def _interrupted(context: dict, failure: str, retain_conclusion: bool) -> str:
    """An interrupted final call can preserve a grounded answer, never create one."""
    context["selection_failure"] = failure
    if retain_conclusion and context.get("proposal"):
        context.update(qualified_selection=True, selection_decision="retained_conclusion",
                       selection_basis=context["conclusion"]["justification"])
        return context["proposal"]
    context.update(selection_decision="unresolved",
                   unresolved=f"Final selection failed ({failure}). No independently supported answer available.")
    return ""


def decide(models: Models, context: dict, fallback: str = "", *, retain_conclusion=False) -> str:
    """Spend one logical selection. No usable response is different from a completed decision."""
    choice = guess = basis = reference = quote = ""
    try:
        reply = models.structured("final_decision", selection_instructions(context), context,
                                  _selection_schema(context), final=True)
    except AuthenticationError:
        raise
    except IncompleteModelResponse:
        return _interrupted(context, "incomplete", retain_conclusion)
    except BudgetExhausted:
        return _interrupted(context, "budget_exhausted", retain_conclusion)
    except ToolUnavailable as exc:
        # Keep terminal outages distinct from scored attempts. A lost
        # connection can preserve a signed-off conclusion only.
        if (not retain_conclusion or exc.tool != "final_decision"
                or exc.code not in {"network_error", "http_408", "http_429", "http_500",
                                    "http_502", "http_503", "http_504"}):
            raise
        return _interrupted(context, exc.code, True)
    except APIConnectionError:
        return _interrupted(context, "network_error", retain_conclusion)
    except (OpenAIError, ValueError):
        return _interrupted(context, "invalid_response", False)
    else:
        choice = reply.answer
        basis = getattr(reply, "basis", "").strip()
        reference = getattr(reply, "reference", "").strip()
        quote = getattr(reply, "quote", "").strip()
        if "decision" in getattr(reply, "model_fields_set", set()):
            resolved = _resolve_conclusion(context, reply)
            if resolved is not None:
                return resolved
        elif (context.get("allow_best_effort") is not False and "correction_readings" not in context
              and "source_matches" not in context):
            # Archived replies could include a separate guess on an open task.
            guess = getattr(reply, "best_guess", "")
        if not (choice.strip() or guess.strip()):
            context["selection_decision"] = "unresolved"
            context["unresolved"] = "No concrete answer established. " + (basis or "The final choice was empty.")
            return ""
    if basis:
        context["selection_basis"] = basis
    plan = _selection_plan(context)
    prior = sorted(context.get("attempts", []), key=_rank, reverse=True)
    candidates = [attempt["candidate"] for attempt in prior]
    proposal = context.get("proposal")
    disposition = context.get("selection_decision")
    # Review can end with several attempts instead of a single proposal.
    # Selecting an existing answer is allowed. A new value is a correction
    # and needs the same evidence check as a replacement in Final mode.
    if proposal is None and (disposition or "correction_readings" in context):
        available = [value for candidate in [*candidates, fallback]
                     if (value := _candidate(context["question"], plan, candidate))]
        if disposition == "keep" and available:
            selected = _candidate(context["question"], plan, choice)
            if selected in available:
                return selected
        if available:
            proposal = available[0]
        elif disposition == "correct" or "correction_readings" in context:
            proposal = ""
    if proposal is not None:
        original = _candidate(context["question"], plan, proposal)
        replacement = _candidate(context["question"], plan, choice or guess)
        if context.get("selection_decision") == "keep" and original and replacement != original:
            context.pop("selection_basis", None)
            context["correction"] = dict(original=original, replacement=replacement, accepted=False,
                                         blocker="Keep cannot change a proposal.")
            return original
        row = next((item for item in context.get("evidence", ()) if item.get("id") == reference), {})
        intermediate = _intermediate_computation(row, context["question"])
        if (original or "source_matches" in context or "correction_readings" in context
                or intermediate or disposition == "correct"):
            if original and replacement == original:
                if context.get("selection_decision") == "correct":
                    context.pop("selection_basis", None)
                    context["correction"] = dict(original=original, replacement=replacement, accepted=False,
                                                 blocker="The proposed edit leaves the answer unchanged.")
                return original
            if _correction(context, original or proposal, replacement, reference, quote, basis,
                           intermediate=intermediate):
                return replacement
            context.pop("selection_basis", None)
            if original:
                return original
            # A formatting error cannot release a source or assignment constraint.
            choices = [proposal]
        else:
            choices = [choice, guess, proposal, fallback]
    else:
        if not basis and len(set(candidates)) == 1:
            choices = [*candidates, choice, fallback, guess]
        else:
            choices = [choice, *candidates, fallback, guess]
    # Only an inferred presentation can be relaxed. The host checks explicit
    # constraints even when the last model call offers a different value.
    contracts = [plan]
    strict = has_strict_format(plan, context["question"])
    plan = presentation(plan)
    if not strict and plan.get("answer_type") != "count" and (plan.get("output_format") or plan.get("sort_order")):
        contracts.append({})
    for contract in contracts:
        for value in choices:
            if answer := _candidate(context["question"], contract, value):
                if not contract and (plan.get("output_format") or {}).get("kind") == "yes_no":
                    # The relaxed parser can discard a condition outside answer tags.
                    # Preserve the original so the formatter flags the invalid verdict.
                    return value.strip()
                return answer
    if strict:
        context["format_issue"] = next((
            issue for value in choices if value and
            (issue := output_issue(planned_answer(value, context["question"], contracts[0]),
                                   context["question"], contracts[0]))
        ), "No value satisfying the required format was established.")
        return ""
    raise NoConcreteAnswer("No concrete answer available within the investigation budget.")
