"""Question-scoped answer checks shared by the LLM and Code agents."""

import re
from decimal import Decimal
from typing import Literal
from unicodedata import category

from pydantic import BaseModel, Field

from ..memory.authority import instruction_text
from .contracts import extract_answer, question_contains
from .format_constraints import apply_constraints, constraint_values, grounded_constraints


class OutputFormat(BaseModel):
    """A presentation contract, never a guess about the value or its source."""

    kind: Literal["literal", "text", "word", "yes_no", "integer", "decimal", "list"] = Field(description=(
        "Use text for a name or phrase of unknown length. Reserve word for an explicit one-word constraint. "
        "Use yes_no for a single yes/no verdict without a requested explanation. "
        "Use literal to preserve meaningful punctuation, notation or exact spelling."
    ))
    decimal_places: int | None = Field(default=None, ge=0, le=30)
    unit: str | None = Field(default=None, max_length=24, description=(
        "Full unit of one answer, including any grouping multiplier. A rounding increment alone "
        "does not change the unit. Express the computed value in this unit before formatting."
    ))
    unit_symbol: str | None = Field(default=None, max_length=12, description=(
        "Alternative symbol for the same unit and scale, if known. Never a conversion."
    ))
    unit_request: str | None = Field(default=None, description=(
        "Exact words explicitly requiring a printed unit label or symbol beside the number. "
        "Include the display instruction. Use null for a measurement scale, precision or source notation alone."
    ))
    # Structured Outputs rejects control characters in enum values.
    separator: Literal[", ", ",", "; ", " | ", "newline"] | None = None
    item_count: int | None = Field(default=None, ge=1)


def _display_request(question: str, quote: str, units: set[str]) -> bool:
    """Distinguish a display instruction from a scale or a price in the source."""
    if not units or not question_contains(question, quote):
        return False
    # A model may quote only the positive fragment in "do not include …".
    before = " ".join(question.split()).partition(" ".join(quote.split()))[0]
    if re.search(r"(?:\b(?:not|never|avoid|without)|n['’]t)\s+$", before, re.I):
        return False
    phrase = quote.casefold()
    if re.search(r"\b(?:no|not|without|omit|exclude|remove|drop|suppress|avoid|never)\b|n['’]t\b", phrase):
        return False
    # Asking for a value in a particular unit does not request its label.
    # A symbol in a source amount is also insufficient by itself.
    marker = re.search(r"\b(?:sign|symbol|label|unit)s?\b", phrase)
    symbol = any(any(category(c) == "Sc" or c in "%°‰" for c in unit)
                 and re.search(r"(?<!\d)" + re.escape(unit) + r"(?!\d)", quote)
                 for unit in units)
    if not marker and not symbol:
        return False
    return bool(re.search(
        r"\b(?:include|including|show|display|print|write|use|using|with|keep|retain|contain|"
        r"prefix|suffix|append|prepend|precede|followed|ending|starting|leading|trailing)\b",
        phrase,
    ))


def grounded_format(spec: dict, question: str) -> dict:
    """Derive unit display from a quoted instruction, including when replaying an older plan.

    Both verbatim attribution and an explicit display request are required.
    """
    result = dict(spec)
    result.pop("include_unit", None)
    quote = (result.pop("unit_request", None) or "").strip()
    units = {(spec.get(k) or "").strip() for k in ("unit", "unit_symbol")} - {""}
    if spec.get("kind") in {"integer", "decimal", "text"} and _display_request(question, quote, units):
        result.update(unit_request=quote, include_unit=True)
    return result


def _safe_unit_label(unit: str) -> bool:
    """Allow compound units without letting a proposed label consume a sign or range."""
    for index, char in enumerate(unit):
        if char.isalpha() or category(char) == "Sc" or char in " %°‰/²³":
            continue
        # A hyphen in a name or product dot in a symbol must join two letters.
        if (char in "-‐‑·⋅" and 0 < index < len(unit) - 1
                and unit[index - 1].isalpha() and unit[index + 1].isalpha()):
            continue
        return False
    return True


def _number(text: str, spec: dict) -> str:
    """Accept an entire signed decimal and one declared unit. Never convert or round."""
    units = {(spec.get(k) or "").strip() for k in ("unit", "unit_symbol")} - {""}
    if not all(_safe_unit_label(unit) for unit in units):
        raise ValueError("Check the planned unit. Leave signs and digits in the value.")
    prefix = suffix = ""
    for unit in sorted(units, key=len, reverse=True):
        if text.startswith(unit):
            prefix, text = unit, text[len(unit):].strip()
            break
        if text.endswith(unit):
            text, suffix = text[:-len(unit)].strip(), " " + unit
            break
    if spec.get("include_unit") and not (prefix or suffix):
        raise ValueError("Supply the requested unit with the number.")
    if not re.fullmatch(r"[+-]?(?:(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?|\.[0-9]+)", text):
        raise ValueError("Supply one plain number, without prose, ranges or undeclared units.")
    # Work with digits so long values cannot lose precision to float conversion.
    sign = "-" if text.startswith("-") else ""
    whole, _, digits = text.lstrip("+-").replace(",", "").partition(".")
    places = 0 if spec["kind"] == "integer" else spec.get("decimal_places")
    if places is not None:
        if digits[places:].strip("0"):
            raise ValueError("Check the requested precision and perform any rounding in the calculation.")
        digits = digits[:places].ljust(places, "0")
    value = sign + (whole.lstrip("0") or "0") + ("." + digits if digits else "")
    return prefix + value + suffix if spec.get("include_unit") else value


def _list(text: str, spec: dict, order: str | None) -> str:
    """Only parse a flat list whose delimiter was declared by the planner."""
    separator = spec.get("separator") or ", "
    if separator == "newline":
        separator = "\n"
    delimiter = separator.strip(" ")
    if any(c in text for c in '"()[]{}') or any(c in text and c != delimiter for c in ";\n\r|"):
        raise ValueError("Supply plain list items with the requested separator.")
    parts = [part.strip() for part in text.split(delimiter)]
    if not all(parts) or (spec.get("item_count") and len(parts) != spec["item_count"]):
        raise ValueError("Check for missing, empty or extra list items.")
    if order == "numeric":
        if not all(re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)", item) for item in parts):
            raise ValueError("Expected decimal values.")
        parts.sort(key=Decimal)
    elif order == "alphabetical":
        parts.sort(key=str.casefold)
    elif order:
        raise ValueError("Unsupported sort order.")
    return separator.join(parts)


def sort_list(answer: str, order: str) -> str:
    """Apply a planner-selected sort to a plain list, keeping original spellings."""
    if any(c in answer for c in '"()[]{}'):
        return answer  # Quoted and nested values need a parser chosen by the agent.
    return _list(answer, {}, order)


def integer_count(value: str | int | float) -> str | None:
    """Canonical count, or None for a fraction, negative value or ambiguous text.

    Check the digits directly so rounding or float conversion cannot change a count.
    """
    match = re.fullmatch(r"\+?([0-9]+)(?:\.0+)?", str(value).strip())
    return (match[1].lstrip("0") or "0") if match else None


def with_format_quotes(plan: dict, state: dict) -> dict:
    """Bind the host-checked display requests from designated task documents."""
    required = state.get("requirements") or {}
    return {**plan, **{key: required[key] for key in ("format_quotes", "format_constraints") if required.get(key)}}


def _format_constraints(plan: dict, question: str) -> list[dict]:
    """Only the host can supply bound rules. Planner hints live inside output_contract."""
    if "format_constraints" in plan:
        return plan["format_constraints"]
    return grounded_constraints({"question": question}, plan.get("output_contract") or {})


def has_strict_format(plan: dict, question: str) -> bool:
    """A user-grounded requirement cannot be relaxed as a planner's mistaken guess."""
    contract = presentation(plan).get("output_format") or {}
    return bool(_format_constraints(plan, question)
                or _display_spec(contract, question, plan).get("include_unit")
                or any(label and (label in question or label in plan.get("format_quotes", ()))
                       for label in contract.get("labels", ())))


def _display_spec(spec: dict, question: str, plan: dict) -> dict:
    quote = spec.get("unit_request")
    if quote and quote in plan.get("format_quotes", ()):
        return grounded_format(spec, quote)
    return grounded_format(spec, question)


def presentation(plan: dict) -> dict:
    """Resolve the current contract and preserve historical saved formats."""
    if "output_contract" not in plan:
        return plan
    contract = plan.get("output_contract") or {}
    return dict(answer_type="count" if contract.get("kind") == "count" else "as_requested",
                count_label=plan.get("count_label"), output_format=contract, sort_order=contract.get("ordering"))


def planned_answer(text: str, question: str, plan: dict) -> str:
    """Preview exactly what the reviewer and final node should see, even on failure."""
    try:
        return _render(text, question, plan)
    except ValueError:
        return text.strip()  # Keep rejected values available to the correction loop.


def _render_settings(plan: dict, question: str):
    """Resolve host-grounded constraints once for each rendering or correction."""
    presentation_settings = presentation(plan)
    spec = _display_spec(presentation_settings.get("output_format") or {}, question, plan)
    rules = constraint_values(_format_constraints(plan, question))
    if rules.keys() & {"separator", "item_count", "ordering"}:
        spec["kind"] = "list"
        spec.update({key: rules[key] for key in ("separator", "item_count") if key in rules})
        ordering = rules.get("ordering", presentation_settings.get("sort_order"))
        if ordering == "preserve":
            ordering = None  # The solver ranks by evidence. Preserve its sequence, including numeric IDs.
        presentation_settings = dict(presentation_settings, sort_order=ordering)
    return presentation_settings, spec, rules


def _delimiter(plan, spec):
    if spec.get("kind") == "list" or plan.get("sort_order"):
        separator = spec.get("separator") or ", "
        return "\n" if separator == "newline" else separator.strip(" ")
    return None


def list_delimiter(plan: dict, question: str) -> str | None:
    """Expose the actual item boundary, including any caller-mandated override."""
    settings, spec, _ = _render_settings(plan, question)
    return _delimiter(settings, spec)


def _render(text: str, question: str, plan: dict) -> str:
    """One deterministic transformation shared by both graphs and their proofs."""
    plan, spec, rules = _render_settings(plan, question)
    delimiter = _delimiter(plan, spec)
    if delimiter:
        value = format_candidate(extract_answer(text), question, plan.get("count_label"))
        if rules.keys() - {"separator", "item_count", "ordering"}:
            parts = [_render_item(item.strip(), question, {}, {}, rules) for item in value.split(delimiter)]
            value = delimiter.join(parts)
        return _list(value, spec, plan.get("sort_order"))
    return _render_item(text, question, plan, spec, rules)


def _render_item(text: str, question: str, plan: dict, spec: dict, rules: dict) -> str:
    """Apply numeric and scalar presentation first, then validate the exact identifier."""
    if "decimal_places" in rules or rules.get("percent_sign"):
        spec = dict(spec, kind="decimal", decimal_places=rules.get("decimal_places", spec.get("decimal_places")))
        if rules.get("percent_sign"):
            if not text.strip().endswith("%"):
                raise ValueError("Include the requested percent sign after the value.")
            return _number(text.strip()[:-1].strip(), dict(spec, unit=None, unit_symbol=None, include_unit=False)) + "%"
    if rules.keys() & {"length", "alphabet", "prefix", "exclude_prefix", "date"}:
        # A fixed-width identifier can have leading zeros or punctuation.
        return apply_constraints(text.strip(), rules)
    return apply_constraints(_scalar(text, question, plan, spec), rules)


def _scalar(text: str, question: str, plan: dict, spec: dict) -> str:
    kind = spec.get("kind")
    if kind == "literal":
        return text.strip()
    if kind == "yes_no":
        # Check the whole answer before any tag extraction or confidence cleanup.
        # Dropping a condition can change the truth of the verdict.
        verdict = re.fullmatch(r"(yes|no)\.?", text.strip(), re.IGNORECASE | re.ASCII)
        if not verdict:
            raise ValueError("Supply only Yes or No if supported. Resolve conditions first and keep reasons in evidence.")
        return verdict[1].capitalize()
    value = format_candidate(extract_answer(text), question, plan.get("count_label"),
                             answer_type=plan.get("answer_type"))
    if plan.get("answer_type") == "count":
        if integer_count(value) is None:
            raise ValueError("A count requires one nonnegative integer. Check the calculation without rounding.")
        return value
    if kind in {"integer", "decimal"}:
        # Only strip an explicitly delimited explanation. Never pick an
        # arbitrary number from prose, conflicting values or a range.
        first, marker, explanation = value.partition("\n")
        if marker and re.fullmatch(r"(?is)\s*(?:explanation|justification|basis):\s*.+", explanation):
            value = first.strip()
        return _number(value, spec)
    if kind in {"word", "text"}:
        # A planner can declare a numeric unit but leave the answer type as text.
        # Apply the same display rule only to a whole scalar with that unit.
        # Titles, codes, ranges and descriptions keep their original spelling.
        if kind == "text" and any(
            unit and (value.startswith(unit) or value.endswith(unit))
            for unit in (spec.get("unit"), spec.get("unit_symbol"))
        ):
            try:
                return _number(value, spec)
            except ValueError:
                pass
        # A sentence stop around a plain word is not part of the word. Do not
        # trim arbitrary punctuation from identifiers, names or literal quotes.
        word = value.removesuffix(".")
        if (word[:1], word[-1:]) in {('"', '"'), ("“", "”"), ("‘", "’"), ("'", "'")}:
            word = word[1:-1].removesuffix(".")
        if kind == "word":
            if not re.fullmatch(r"[^\W_]+(?:[-'’][^\W_]+)*", word):
                raise ValueError("Supply only the requested word, without an explanation.")
            return word
        # A plain-text answer can turn out to be one word. Leave initials,
        # codes, multiword names and punctuation inside the value untouched.
        if len(word) > 1 and word.isalpha():
            return word
    return value


def output_issue(answer: str, question: str, plan: dict) -> str:
    """Validate the rendered candidate. Semantic constraints stay with the reviewer."""
    labels = (plan.get("output_contract") or {}).get("labels") or []
    if any(label and (label in question or label in plan.get("format_quotes", ()))
           and label not in answer for label in labels):
        return "Include the explicitly requested labels."
    if is_non_answer(question, answer):
        return "The candidate does not answer the question. Supply the requested value."
    try:
        if _render(answer, question, plan) != answer:
            return "The candidate does not follow the requested output format or list order."
    except ValueError as exc:
        return str(exc)
    return ""


def formatter(state: dict) -> dict:
    """Last node in both graphs. Never spend a call or transfer approval to a new value."""
    if state.get("submission_status") == "unresolved":
        return dict(answer="", verified=False, format_status=state.get("format_status", "missing"),
                    output_validation=state.get("output_validation", dict(valid=False, issue="")),
                    explanation=dict(state.get("explanation", {}), verified=False))
    plan = with_format_quotes(state.get("plan", {}), state)
    answer = planned_answer(state["answer"], state["question"], plan)
    issue = output_issue(answer, state["question"], plan)
    verified = bool(state.get("verified") and not issue and answer == state["answer"]
                    and state.get("semantic_status", "supported") == "supported")
    result = dict(answer=answer, verified=verified, format_status="invalid" if issue else "valid",
                  explanation=dict(state.get("explanation", {}), verified=verified),
                  output_validation=dict(valid=not issue, issue=issue))
    if issue and has_strict_format(plan, state["question"]):
        result.update(answer="", submission_status="unresolved")
        result["explanation"].update(stopped=issue, gaps=issue)
    return result


def format_candidate(text: str, question: str, count_label: str | None = None, *,
                     sort_order: str | None = None, answer_type: str | None = None) -> str:
    """Normalize exact labels before assessment and again after best-effort selection.

    Never pick a number out of an explanation, range, title or qualified estimate.
    """
    text = text.strip()
    echoed = re.fullmatch(r"Candidate:[ \t]*([^\n]+)\n+Question:\s*(.*)", text, re.DOTALL)
    if echoed and echoed[2] == question.strip():
        text = echoed[1].strip()
    text = re.sub(r"^(?:(?:insufficient evidence|unverified)[.: -]+)?"
                  r"(?:my )?best (?:guess|estimate|effort)(?: is|:)\s+", "", text, flags=re.I)
    text = re.sub(r"\s+(?:\((?:unverified|(?:low|medium|high) confidence|insufficient evidence)\)"
                  r"|[–—-] (?:unverified|insufficient evidence))\.?$", "", text, flags=re.I)
    if sort_order:
        try:
            return sort_list(text, sort_order)
        except ValueError:
            return text  # Preserve malformed input for the reviewer.
    count = answer_type == "count"
    if count and (number := integer_count(text)) is not None:
        return number
    if not count_label or not all(word.isalpha() for word in count_label.replace("-", " ").split()):
        return text
    label = re.escape(count_label)
    if not re.search(rf"\b{label}\b", question, re.I):
        return text
    number = r"\+?[0-9]+(?:\.0+)?" if count else r"[0-9]+"
    match = re.fullmatch(rf"({number})\s+{label}\.?", text, re.I)
    if match:
        return integer_count(match[1]) if count else match[1]
    # Accept only a verbatim restatement of the requested quantity and one integer.
    echoed = re.fullmatch(rf"([^\d.?!\n]+) is ({number})\.?", text, re.I)
    if echoed and count_label.casefold() in echoed[1].casefold() and echoed[1].casefold() in question.casefold():
        return integer_count(echoed[2]) if count else echoed[2]
    return text


_LABEL_REQUEST = re.compile(
    r"\b(?:(?P<choices>"
    r"(?:classify|categorize|label|mark|tag)\b[^.!?;\n]{0,100}?\bas(?: one of| either)?"
    r"|(?:the )?(?:allowed|permitted) (?:answers|labels|values)(?: are)?"
    r"|(?:choose|select)(?: one)?(?: from| of)?"
    r"|(?:answer|output|use|return) (?:one of|either))"
    r"|(?:use|enter|write|print|say|answer(?: with)?|return|output|respond with|reply with)"
    r"(?: exactly| only| the literal| the label)?)\b", re.I)
_DIRECTIVE_LEAD = re.compile(
    r"^(?:if|when|unless|for|where)\b|[,:]$|\b(?:please|otherwise|then|you(?: must| should| may| can)?)$", re.I)
_NOT_REQUESTED = re.compile(
    r"\b(?:example|for instance|such as)\b|(?:\b(?:not|never|avoid|without|instead of|rather than)"
    r"|n['’]t)(?: ever| simply| just)?\s*$", re.I)
_CHOICE_SEPARATOR = re.compile(r"[,|]|\bor\b", re.I)


def _requests_label(question: str, directions: str, candidate: str) -> bool:
    """Match complete requested labels. Only the instruction and separators must be unquoted."""
    value = re.escape(candidate.strip())
    label = re.compile(
        rf"""[\s:]*(?:["'“‘`]{value}["'”’`]|{value})"""
        r"(?=\s*(?:$|[,|]|\b(?:or|if|when|for|unless|where)\b|as (?:your |the |a )?(?:answer|label|output)\b))",
        re.I)
    for clause in re.finditer(r"[^.!?;\n]+", directions):
        for request in _LABEL_REQUEST.finditer(directions, clause.start(), clause.end()):
            lead = directions[clause.start():request.start()].strip()
            if _NOT_REQUESTED.search(lead) or (lead and not _DIRECTIVE_LEAD.search(lead)):
                continue
            if label.match(question, request.end(), clause.end()):
                return True
            # "Use the records containing A or B" directs an input lookup.
            if request[0].casefold() == "use":
                continue
            for separator in _CHOICE_SEPARATOR.finditer(directions, request.end(), clause.end()):
                if (request["choices"] or separator[0].lower() == "or") and label.match(
                        question, separator.end(), clause.end()):
                    return True
    return False


def is_non_answer(question: str, candidate: str) -> bool:
    """Reject an echoed task or an evidence status in place of a requested value."""
    if " ".join(candidate.casefold().split()) == " ".join(question.casefold().split()):
        return True
    text = " ".join(candidate.casefold().replace("_", " ").split()).strip(" .!")
    if not text:
        return True
    abstention = (
        re.fullmatch(r"(?:n/?a|unknown|undetermined|unclear|unavailable|unverified|inconclusive|"
                     r"not (?:known|found|given|available|provided|specified|stated|enough|verifiable)|"
                     r"i (?:do not|don['’]t) know)", text)
        or re.match(r"(?:(?:there is|i have|we have) )?(?:insufficient|not enough|no(?: reliable| sufficient)?) "
                    r"(?:evidence|information|data|context|support)\b", text)
        or re.match(r"(?:the )?(?:(?:available|provided|given) )?(?:evidence|information|data) "
                    r"(?:is|are) insufficient\b", text)
        or re.match(r"(?:(?:i|i am|i['’]m|we|it|the answer|this) )?(?:cannot|can['’]t|could not|unable to|"
                    r"couldn['’]t|not possible to) (?:be )?(?:reliably )?"
                    r"(?:determin|verif|establish|confirm|answer|access|find|identify|tell|infer|say)\w*\b", text)
    )
    if not abstention:
        return False
    directions = instruction_text(question)
    if re.search(r"\b(?:is there|do (?:we|you) have) (?:enough|sufficient) (?:information|evidence|data)"
                 r"|\b(?:can|could) (?:it|this|that) be (?:determined|verified|inferred)\b", directions, re.I):
        return False
    return len(text) > 120 or not _requests_label(question, directions, candidate)
