"""Ground quoted requirements and schedule the next evidence operation."""

import re
from ...memory.authority import task_sources
from ...prompts.shared import COMMON
from ...tools.calculator import GUIDE as CALCULATE, OBSERVE
from ...tools.contracts import PageEvidence, PlanningDocumentRead, ResearchStep, read_only
from ...tools.failures import operation_keys
from ..contracts import question_contains
from ..formatting import grounded_format, with_format_quotes
from .archive import RecordedResponse
from .contracts import ContextRequired
from .methods import Method, ProofMethod, SolverTools
from .prompts import DISCOVERY, TOOL_CHECK
from .requirements import proof_instruction, requests_supplied_script, unresolved_sources


def _decision_method(method, prose, question):
    """A guarantee about the result is distinct from a request to submit a proof."""
    method = dict(method)
    quote = method.pop("proof_request", None) or ""
    requested = prose and proof_instruction(question) and question_contains(question, quote) and re.search(
        r"\b(prove|proof|justify|justification|derivation|derive|demonstrate|certificate|show that)\b",
        " ".join(quote.split()), re.IGNORECASE)
    if requested:
        method["proof_request"] = quote
    elif (quote or method.get("proof_required")) and method.get("solver_command"):
        # A previous plan may have suppressed the requested engine search
        # solely because it conflated the goal with a proof deliverable.
        method["ranked_search"] = True
    method["proof_required"] = bool(requested)
    return method


def _resolve_tools(choice, question, models):
    """Give an underspecified method one chance to name a working toolchain."""
    method = choice.model_dump(exclude={"requires_solver", "arithmetic_only"})
    requests = [item for item in method["capabilities"]
                if item["kind"] == "command" or item["name"].isidentifier()]
    named = any(item["kind"] == "command" and item["name"] == choice.solver_command for item in requests)
    if (named and len(requests) == len(choice.capabilities)) or not models.available(reserve=5):
        return method
    tools = models.structured("solver_tools", TOOL_CHECK,
                              dict(question=question, algorithm=choice.algorithm), SolverTools)
    extra = []
    if not named and tools.executable:
        method["solver_command"] = tools.executable
        extra.append(dict(kind="command", name=tools.executable, package=tools.debian_package))
    if tools.import_name:
        extra.append(dict(kind="module", name=tools.import_name, package=tools.distribution))
    # Preserve the three-probe limit and avoid probing duplicate imports.
    by_name = {}
    for item in extra + requests:
        by_name.setdefault((item["kind"], item["name"]), item)
    method["capabilities"] = list(by_name.values())[:3]
    return method


def _ground_source(plan: RecordedResponse, question: str) -> None:
    """A planner may suggest a lookup but cannot invent mandatory source constraints."""
    if plan.count_label and plan.count_label.casefold() not in question.casefold():
        plan.count_label = None
    page = plan.page
    if not page:
        return
    if not page.source_phrase or page.source_phrase.casefold() not in question.casefold():
        plan.page = None
        return
    if page.url and page.url not in question:
        page.url = None
    if page.as_of and page.as_of[:4] not in question:
        page.as_of = None


def _plan_selection(saved, state, toolbox, enabled):
    """Keep verbatim items or request their enumeration, never infer them from a filename."""
    earlier = state.get("inventory") or state.get("execution") or {}
    items = saved.pop("selection_inputs", [])
    unit = saved.pop("selection_unit", None)
    if earlier.get("selection_inputs") or earlier.get("selection_unit"):
        items, unit = earlier.get("selection_inputs", []), earlier.get("selection_unit")
    rule = saved.pop("selection_rule", None) or earlier.get("selection_rule") or state["question"]
    toolbox.selection_request = None
    if not enabled or saved.get("frame_task") or saved.get("derivation") == "script_output":
        return
    source = (state.get("attachment") or {}).get("id") or (saved.get("page") or {}).get("url")
    if unit and source and saved.get("answer_type") == "count":
        toolbox.selection_request = (source, unit)
        saved.update(selection_unit=unit, evidence_need="content", derivation="direct")
        if earlier.get("selection_source"):
            saved.update(selection_inputs=items, selection_source=earlier["selection_source"])
        else:
            tool = "analyze_spreadsheet" if unit == "row" else "read_document"
            saved["first_lookup"] = dict(action=tool, source=source, text="")
    elif items and all(question_contains(state["question"], item) for item in items):
        saved["selection_inputs"] = items
    else:
        return
    saved["selection_rule"] = rule


def inventory_update(state: dict, item) -> dict:
    """Follow the exact operation that yielded the complete inventory."""
    unit = execution_plan(state).get("selection_unit")
    if not unit or not item.evidence or item.provenance.get("provisional"):
        return {}
    inventory = item.provenance.get("inventory", {})
    if inventory.get("unit") != unit or not inventory.get("items") or "excerpt_of" in item.provenance:
        return {}
    return {"inventory": dict(selection_unit=unit, selection_inputs=inventory["items"], selection_source=item.id)}


def _supplied_program_ready(state: dict) -> bool:
    """A required program can inspect supplied data directly, once the task itself is known."""
    requirements = state.get("requirements") or {}
    required = set(requirements.get("required_sources", ()))
    if (not requirements.get("program") or not required or requirements.get("web_search")
            or requirements.get("named_sources") or (state.get("planning_metadata") or {}).get("external_facts")):
        return False
    supplied = {item["id"] for item in state.get("attachments") or ()}
    if not required <= supplied:
        return False
    # A program opening a file cannot deliver the instructions it contains to the planner.
    instructions = task_sources(state) & required
    return not instructions or instructions.isdisjoint(unresolved_sources(state))


def method_ready(state: dict) -> bool:
    """The director can automate a prepared computation once a prerequisite is established."""
    plan = execution_plan(state)
    operation = state.get("operation")
    if operation and plan.get("selection_source") in getattr(operation, "observation_ids", ()):
        return True
    if plan.get("defer_solver"):
        return False
    if state.get("outcome") == "planned" and not plan.get("first_lookup") and _supplied_program_ready(state):
        return True
    if not plan.get("method"):
        return False
    if not operation:
        return plan.get("evidence_need") == "givens" and plan.get("approach") != "clarify"
    scope = operation.provenance.get("scope")
    return (operation.evidence and not operation.provenance.get("provisional")
            and scope not in {"catalog", "receipt", "search", "computation"}
            and not (scope == "properties" and plan.get("evidence_need") == "content"))


def mandatory_computation(state: dict) -> bool:
    """Prevent a plain proposal from bypassing mandatory execution or complete classification."""
    plan = execution_plan(state)
    return bool((state.get("requirements") or {}).get("program") or plan.get("method")
                or plan.get("selection_inputs"))


def calculator_step(state, pending, *, collect, decide):
    """Recorded calculator plans need a director decision once the result exists."""
    ready = not pending and any(
        row.provenance.get("scope") == "calculation" and not row.provenance.get("provisional")
        for row in state["memory"].get_observations(evidence_only=True)
    )
    guide = OBSERVE if pending else CALCULATE
    if ready:
        guide += ("\nCheck the expression against the task and sources. Propose the answer if it is"
                  " supported. Repeat arithmetic only for a changed input or method.")
    return COMMON + guide, read_only(decide if ready else collect, observe_first=pending)


def initial_lookup(state: dict, toolbox) -> ResearchStep | None:
    """Validate an explicit plan action. Never infer a tool from the task wording."""
    from ..review import needs_observation

    plan = execution_plan(state)
    if not plan.get("first_lookup"):
        return None
    step = ResearchStep.model_validate(dict({"text": "", "source": "", "offset": 0, "video": None}, **plan["first_lookup"]))
    if step.action == "execute_python" and plan.get("derivation") == "script_output":
        if step.source and step.source == toolbox.script_id and not step.text and not state["steps"]:
            return step
    if step.action in {"execute_python", "done"}:
        return None
    if step.action == "calculate" and plan.get("calculator") and needs_observation(state):
        return None  # An early arithmetic result would lack the requested source.
    # Ignore options belonging to a different tool. An attachment reader
    # has no authority to install packages, even if a model supplied a name.
    step.package = None
    if (step.action != "read_wikipedia"
            or step.as_of and step.as_of[:4] not in state["question"]):
        # A made-up revision date silently changes the source and defeats caching.
        step.as_of = None
    if step.action != "analyze_video":
        step.video = None
    if (step.action in {"retrieve_webpage", "read_wikipedia"}
            and not step.source.startswith(("https://", "http://", "file_"))):
        return None
    if (step.action == "web_search" and plan.get("approach") in {"reason", "compute"}
            and not plan["understanding"].get("missing")):
        return None
    attachment = state.get("attachment")
    if attachment and step.source in ("", attachment.get("name")) and step.action in {
        "read_file", "inspect_file", "analyze_image", "analyze_audio", "read_document",
        "analyze_spreadsheet", "analyze_video",
    }:
        step.source = attachment["id"]
    step = step.with_question(state["question"])
    # A new plan may still point at an earlier failed acquisition under an
    # alias. Keep the error in memory and let the controller pick a new method.
    if state["steps"]:
        key, resource = operation_keys(step)
        previous = toolbox.tried.get(resource) or toolbox.tried.get(key)
        if previous and state["memory"].get(previous).failed:
            return None
    return step


def execution_plan(state: dict) -> dict:
    """Join task and specialist settings for a consumer, never mutate the accepted plan."""
    plan = dict(state.get("plan") or {})
    contract = plan.get("output_contract") or {}
    if contract.get("kind") == "count":
        plan["answer_type"] = "count"
    elif contract.get("kind"):
        form = {k: v for k, v in contract.items() if k not in {"labels", "requirements", "ordering", "format_constraints"}}
        plan["output_format"] = grounded_format(form, state.get("question", ""))
        if contract.get("ordering"):
            plan["sort_order"] = contract["ordering"]
    if need := (state.get("requirements") or {}).get("evidence_need"):
        plan["evidence_need"] = need
    for extra in (state.get("execution") or {}, state.get("inventory") or {}):
        plan.update({key: value for key, value in extra.items() if key != "revision"})
    target = state.get("program_assignment")
    if state.get("assignment_method") and target and target.scope != "question":
        plan["method"] = state["assignment_method"]
    plan = with_format_quotes(plan, state)
    if contract.get("unit_request") in plan.get("format_quotes", ()):
        plan["output_format"] = grounded_format(contract, contract["unit_request"])
    return plan


def _recorded_settings(state, toolbox, raw, settings):
    """Translate archived method requests into the same execution settings used today."""
    previous = state.get("execution") or {}
    old = RecordedResponse.model_validate(raw)
    _ground_source(old, state["question"])
    settings.update(old.model_dump(exclude_none=True, exclude={"understanding", "subgoals", "actions",
                                                              "difficulty", "answer_type", "output_format",
                                                              "sort_order", "page", "first_lookup"}))
    settings["count_label"] = previous.get("count_label", old.count_label)
    if old.answer_type == "as_requested":
        settings["count_label"] = None
    if old.first_lookup:
        settings["first_lookup"] = old.first_lookup.model_dump(exclude_none=True)
    if old.page:
        settings["page"] = old.page.model_dump()
    if previous.get("page"):
        settings["page"] = previous["page"]
    if old.understanding.terms and any(not item.meaning for item in old.understanding.terms):
        settings["approach"] = "clarify"
    if previous.get("frame_task"):
        settings["frame_task"] = previous["frame_task"]
    if not toolbox.allow_code or "video" in getattr(toolbox, "disabled_features", ()):
        settings.pop("frame_task", None)
    if settings.get("frame_task") and settings.get("answer_type") == "count":
        settings["frame_task"]["answer_type"] = "count"
    return old


def _discover_method(state, toolbox, settings, old):
    """Optional discovery belongs to the director. Ordinary tasks need no extra planning call."""
    if not toolbox.allow_code or settings.get("frame_task") or settings.get("selection_unit") or toolbox.script_id:
        return
    kind = (settings.get("output_format") or {}).get("kind")
    simple = not settings.get("selection_inputs") and kind not in {"list", "word", "yes_no"}
    formal = settings.get("derivation") == "formal_solver"
    if simple and (settings.get("derivation") == "arithmetic"
                   or not formal and (settings.get("first_lookup") or {}).get("action") == "calculate"):
        settings.update(derivation="direct", calculator=True)
        return
    if not simple and settings.get("derivation") == "arithmetic":
        settings["derivation"] = "direct"
    check_input = (old and "derivation" in old.model_fields_set and state.get("attachment")
                   and settings.get("evidence_need") != "properties" and state.get("plan_revision", 1) == 1)
    method = (state.get("execution") or {}).get("method")
    prose = settings.get("answer_type") != "count" and (
        (settings.get("output_format") or {}).get("kind", "text") == "text")
    if formal or check_input:
        choice = toolbox.models.structured("capability_planner", DISCOVERY,
                                           {"question": state["question"]}, ProofMethod if prose else Method)
        if simple and choice.arithmetic_only and not choice.ranked_search and not choice.solver_command:
            settings.update(derivation="direct", calculator=True)
            return
        if formal or choice.requires_solver:
            method = _resolve_tools(choice, state["question"], toolbox.models)
    if method:
        method = _decision_method(method, prose, state["question"])
        if "comparison" in getattr(toolbox, "disabled_features", ()):
            method["ranked_search"] = False
        if expected := settings.pop("expected", None):
            method["expected"] = expected
        settings.update(method=method, derivation="formal_solver")


def configure_task(state: dict, toolbox) -> dict:
    """Bind run-local specialists after plan acceptance. Return just execution settings."""
    question = state["question"]
    raw = (state.get("planning_metadata") or {}).get("recording")
    requirements = state.get("requirements") or {}
    settings = execution_plan(dict(state, execution={}, inventory={}))
    plan = state["plan"]
    for field in ("understanding", "subgoals", "output_contract", "format_quotes", "format_constraints"):
        settings.pop(field, None)
    old = _recorded_settings(state, toolbox, raw, settings) if raw else None
    if not old:
        # Keep a canonical requested URL for source provenance and version checks.
        urls = [ref for ref in requirements.get("required_sources", []) if ref.startswith(("http://", "https://"))]
        if len(urls) == 1:
            cutoff = re.search(r"\b(?:as of|through|by|on)\s+(\d{4}-\d\d-\d\d)\b", question, re.I)
            settings["page"] = dict(source_phrase=urls[0], required=True, url=urls[0],
                                    as_of=cutoff[1] if cutoff else None)
        if settings.get("answer_type") == "count":
            unit = re.search(r"\b(?:how many|count(?: the)?|number of)\s+(page|slide|row|line)s?\b", question, re.I)
            if unit and len(state.get("attachments") or []) <= 1:
                settings["selection_unit"] = unit[1].casefold()
        # The Code director also uses approach for its initial handoff. A
        # required program cannot skip an unread task or external dependency.
        has_inputs = bool(state.get("attachments") and requirements.get("required_sources"))
        start_program = requirements.get("program") and (not has_inputs or _supplied_program_ready(state))
        settings["approach"] = "compute" if start_program else "research"
    toolbox.page = PageEvidence.model_validate(settings["page"]) if settings.get("page") else None
    toolbox.script_id = None
    attachment = state.get("attachment") or {}
    request = settings.pop("request", None)
    if not old and requests_supplied_script(question):
        request = question
    if (toolbox.allow_code and request and question_contains(question, request)
            and attachment.get("name", "").lower().endswith(".py")
            and len(state.get("attachments") or []) <= 1
            and not re.search(r"\b(?:not|never|avoid|don't|without)\s+(?:run|execut)", question, re.I)):
        toolbox.script_id = attachment["id"]
        settings.update(derivation="script_output", evidence_need="content",
                        first_lookup=dict(action="execute_python", source=attachment["id"]))
    elif settings.get("derivation") == "script_output":
        settings.update(derivation="direct")
        settings.pop("first_lookup", None)
    _plan_selection(settings, state, toolbox, "classification" not in getattr(toolbox, "disabled_features", ()))
    _discover_method(state, toolbox, settings, old)
    toolbox.frame_task = settings.get("frame_task")
    toolbox.method = settings.get("method")
    toolbox.research_plan = dict(objective=plan["understanding"]["goal"], subgoals=plan.get("subgoals") or [])
    if settings.get("page"):
        toolbox.research_plan["page"] = settings["page"]
    givens = [g for g in plan["understanding"]["givens"] if question_contains(question, g)]
    if givens:
        toolbox.research_plan["givens"] = givens
    return {"execution": dict(settings, revision=state.get("plan_revision", 1))}


def missing_inspection_target(result, state: dict) -> bool:
    """Distinguish a research goal from a request to read an existing input."""
    if (not isinstance(result, ContextRequired) or state.get("plan") or state.get("pending_context")
            or state.get("attachments") or state.get("attachment") or task_sources(state)):
        return False
    return not any(ref.startswith(("file_", "https://", "http://")) or re.fullmatch(r"e\d+", ref)
                   for ref in result.sources)


class InspectionUnavailable(ValueError):
    """No untried, permitted inspection can satisfy the planner's request."""


def planning_inspection(state: dict, toolbox, *, allow_model_readers=True) -> ResearchStep:
    """Choose one authorized inspection for the pending request, with no plan dependency."""
    pending = state["pending_context"]
    supplied = state.get("attachments") or ([state["attachment"]] if state.get("attachment") else [])
    designated = task_sources(state)
    # A missing-context request can omit sources. Prefer the actual assignment.
    references = list(dict.fromkeys(pending["sources"]))
    if not references:
        files = [item["id"] for item in supplied]
        pages = [source for source in designated if source not in files]
        references = ([source for source in files if source in designated]
                      + sorted(pages, key=state["question"].find)
                      + [source for source in files if source not in designated])
    elif len(designated) == 1:
        # A stale hint may still have one unambiguous caller-designated task.
        # Never expand a failed explicit lookup to unrelated attachments.
        references.extend(designated.difference(references))
    query = pending["missing"]
    permitted = toolbox.capabilities.available()
    ambiguous = None
    reader_blocked = False
    for ref in references:
        files = [item for item in supplied if ref in {item["id"], item.get("name")}]
        if len({item["id"] for item in files}) > 1:
            ambiguous = ref
            continue
        if files:
            file = files[0]
            ref = file["id"]
        elif ref.startswith("file_"):
            try:
                artifact = toolbox.store.get(ref)
            except (ValueError, PermissionError):
                continue
            if artifact.operation == "workflow_result":
                continue
            file = artifact.summary()
        elif re.fullmatch(r"e\d+", ref):
            try:
                item = state["memory"].get_observation(ref)
            except ValueError:
                continue
            if not item.evidence:
                continue
            file = {}
        elif ref.startswith(("https://", "http://")):
            file = {"name": ref.partition("?")[0].partition("#")[0]}
        else:
            continue
        mime = file.get("mime", "")
        name = file.get("name", "").casefold()
        if not file:
            readers = ("get_evidence",)
        elif name.endswith((".xlsx", ".csv", ".tsv")):
            readers = ("analyze_spreadsheet", "read_file") if not name.endswith(".xlsx") else ("analyze_spreadsheet",)
        elif (name.endswith((".pdf", ".docx", ".pptx")) or mime == "application/pdf"
              or (ref in designated
                  and (mime.startswith("text/") or name.endswith((".txt", ".md"))))):
            readers = ("read_document",)
        elif mime.startswith("image/") or name.endswith((".png", ".jpg", ".jpeg", ".webp")):
            readers = ("analyze_image",)
        elif mime.startswith("audio/") or name.endswith((".mp3", ".wav")):
            readers = ("analyze_audio",)
        elif mime.startswith("video/") or name.endswith((".mp4", ".webm")):
            readers = ("analyze_video",)
        elif ref.startswith(("https://", "http://")):
            readers = ("retrieve_webpage",)
        else:
            readers = ("read_file", "read_document")
        for reader in readers:
            if reader not in permitted:
                continue
            text = "" if reader in {"get_evidence", "read_file", "analyze_spreadsheet"} else query
            if reader == "read_document":
                step = PlanningDocumentRead(source=ref)
            else:
                step = ResearchStep(action=reader, text=text, source=ref, offset=0, video=None)
            key, resource = operation_keys(step)
            if any(alias in toolbox.tried for alias in (key, resource, (key, None))):
                continue
            # PlanningDocumentRead and direct task pages extract text locally.
            needs_model = reader in {"analyze_image", "analyze_audio", "analyze_video"} or (
                reader == "retrieve_webpage" and ref not in designated)
            if needs_model and not allow_model_readers:
                reader_blocked = True
                continue
            return step
    if reader_blocked:
        raise InspectionUnavailable("Insufficient budget for the requested model-assisted reader.")
    if ambiguous:
        raise InspectionUnavailable(f"Ambiguous input reference for planning: {ambiguous}")
    raise InspectionUnavailable(f"No further authorized source inspection can resolve: {query}")
