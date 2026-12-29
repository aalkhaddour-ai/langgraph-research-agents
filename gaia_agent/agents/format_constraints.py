"""Compile explicit answer instructions to a closed set of presentation checks."""

import re
from datetime import date
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field


class FormatRequest(BaseModel):
    """Planner hint. The host checks both the quotation and the requested value."""

    model_config = ConfigDict(extra="forbid")
    quote: str = Field(min_length=1, max_length=320, description="Exact instruction, including the output request.")


class LengthRequest(FormatRequest):
    kind: Literal["length"]
    value: int = Field(ge=1, le=10000)


class AlphabetRequest(FormatRequest):
    kind: Literal["alphabet"]
    value: Literal["hex", "digits", "letters", "alphanumeric"]


class CaseRequest(FormatRequest):
    kind: Literal["case"]
    value: Literal["uppercase", "lowercase"]


class PrefixRequest(FormatRequest):
    kind: Literal["prefix", "exclude_prefix"]
    value: str = Field(min_length=1, max_length=24)


class DateRequest(FormatRequest):
    kind: Literal["date"]
    value: Literal["YYYY-MM-DD", "YYYY/MM/DD", "DD/MM/YYYY", "MM/DD/YYYY",
                   "DD-MM-YYYY", "MM-DD-YYYY", "DD.MM.YYYY", "YYYYMMDD"]


FormatConstraint = LengthRequest | AlphabetRequest | CaseRequest | PrefixRequest | DateRequest

_NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve".split()
_AMOUNT = r"(?:[1-9][0-9]{0,3}|" + "|".join(_NUMBERS[1:]) + ")"
_REQUEST = re.compile(
    r"\b(?:return|give|provide|supply|report|respond|reply|write|print|output|submit|format|display|"
    r"answer|list|express|present|render|type|enter|state|show|use|include|prefix|round)\b", re.I)
_OUTPUT = re.compile(r"\b(?:your |the |final )?(?:answer|response|output|result)\b", re.I)
_QUESTION = re.compile(r"^(?:what is|what's|what are|which is|which are)\b", re.I)
_SKIP = re.compile(
    r"\b(?:do not|don't|never|avoid|optional(?:ly)?|example|such as|you may|may (?:be|also|use|give|"
    r"include|return|supply|provide|choose|contain)|could also|if desired|"
    r"input format|source format|you can|need not|how (?:do|can|should) I)\b", re.I)
_BOUND = re.compile(
    rf"\b(?:at (?:least|most)|up to|minimum|maximum|(?:more|less|fewer|longer|shorter) than|between)\b"
    rf"|\b{_AMOUNT}(?:\s*[-–—]\s*| (?:to|or|through) ){_AMOUNT}\b"
    rf"|\b{_AMOUNT}\s*\+|[<>≤≥]\s*{_AMOUNT}\b", re.I)
_CASE = r"(?:upper[ -]?case|lower[ -]?case|capital(?=[ -]+letters?\b)|all caps?|in capitals)"
_LENGTH = re.compile(
    rf"\b({_AMOUNT})[ -]+(?:{_CASE}[ -]+)?(?:(hex(?:adecimal)?|alphanumeric)[ -]+)?"
    r"(characters?|digits?|letters?)\b", re.I)
_DATE = re.compile(r"\b(?:YYYY[-/]MM[-/]DD|(?:DD[-/.]MM|MM[-/]DD)[-/.]YYYY|YYYYMMDD)\b", re.I)
_PREFIX = re.compile(
    r"""\b(?:(?P<exclude>without|excluding|omit|remove|no)\s+(?:(?:the|a|an)\s+)?(?:leading |prefix )?"""
    r"""|(?:prefix(?:ed)?(?: (?:the |your )?(?:answer|output|result))?(?: with| of)?|"""
    r"""(?:begin|start)(?:s|ing)? with|(?:with|include) (?:a |the )?leading)\s+(?:a |the )?)"""
    r"""(?:["'“‘`]([^"'”’`\s]{1,24})["'”’`]|(0[xX]|[#@]|[A-Z0-9]{1,16}[-_:]|(?-i:[A-Z]{2,12})\b))""", re.I)
_ALPHABETS = {"hex": lambda value: re.fullmatch(r"[a-fA-F0-9]+", value),
              "digits": lambda value: re.fullmatch(r"[0-9]+", value),
              "letters": str.isalpha, "alphanumeric": str.isalnum}


def _number(value: str) -> int:
    return int(value) if value.isascii() and value.isdigit() else _NUMBERS.index(value.lower())


_ITEM_ORDER = re.compile(r"\b(?:(alphabetical)(?:ly| order)|(numeric)(?:ally|(?:al)? order))\b", re.I)
_ORDER_REQUEST = re.compile(r"^(?:please )?(?:order|rank|sort|arrange)\b", re.I)


def _ranking_key(instruction: str) -> re.Match | None:
    """A separate comparison key belongs to the solver, even for numeric-looking IDs."""
    key = re.search(
        r"\b(?:order of|(?:sorted|ordered|ranked|arranged|listed|order|alphabetically|numerically) "
        r"(?:by|according to)|by (?:increasing|decreasing|ascending|descending)) "
        r"|^(?:please )?(?:list|rank|order|sort|arrange|return|give)(?: the)? [\w-]+ by ", instruction, re.I)
    if not key or re.match(r"(?:(?:their|its|the|a) )?(?:(?:(?:ascending|increasing) )?(?:numeric(?:al)? )?values?|"
                           r"(?:comma|semicolon|space|pipe|newline)s?)\b", instruction[key.end():], re.I):
        return None
    return key


def _rules(text: str, ranked: bool):
    """Recognize only bounded forms. User and model strings are never executable patterns."""
    if match := _DATE.search(text):
        if match[0].upper() in get_args(DateRequest.model_fields["value"].annotation):
            yield "date", match[0].upper()
    if match := _PREFIX.search(text):
        yield "exclude_prefix" if match["exclude"] else "prefix", match[2] or match[3]
    elif match := re.search(r"""\b(?:with|include) (?:a |the )?["'`]?([#@]|0[xX]|[A-Z0-9]+[-_:])["'`]? prefix\b""", text, re.I):
        yield "prefix", match[1]
    if match := re.search(rf"\b({_CASE})\b", text, re.I):
        yield "case", "lowercase" if match[1].lower().startswith("lower") else "uppercase"
    length = _LENGTH.search(text)
    if length and not re.search(r"after (?:the )?decimal|decimal digits", text, re.I):
        yield "length", _number(length[1])
        if re.search(r"\bincluding (?:the )?prefix\b", text, re.I):
            yield "includes_prefix", True
    elif match := re.search(rf"\blength (?:of |is )?({_AMOUNT})\b", text, re.I):
        yield "length", _number(match[1])
    if re.search(r"\bhex(?:adecimal)?\b", text, re.I):
        yield "alphabet", "hex"
    elif re.search(r"\balphanumeric\b|\bletters and (?:numbers|digits)\b", text, re.I):
        yield "alphabet", "alphanumeric"
    elif (length and length[3].lower().startswith("letter")) or re.search(
            rf"\b(?:{_CASE}|only) letters\b|\bletters only\b|\balphabetic characters\b", text, re.I):
        yield "alphabet", "letters"
    elif ((length and length[3].lower().startswith("digit") and "decimal" not in text.lower())
          or re.search(r"\bonly digits\b|\bdigits only\b", text, re.I)):
        yield "alphabet", "digits"
    if match := re.search(rf"\b({_AMOUNT}) (?:decimal(?: places?|s)|digits after (?:the )?decimal)\b", text, re.I):
        places = _number(match[1])
        if places <= 30:
            yield "decimal_places", places
    if re.search(r"(?:include|with|append|followed by|print|show|use|and) (?:a |the )?(?:%|percent(?:age)? (?:sign|symbol))",
                 text, re.I) and not re.search(r"\b(?:without|omit|no)\b", text, re.I):
        yield "percent_sign", True
    if match := re.search(r"\b(comma|semicolon|pipe)[ -](?:separated|delimited)\b"
                          r"|\b(?:separated|delimited) by (?:a )?(comma|semicolon|pipe)s?\b", text, re.I):
        separator = {"comma": ", ", "semicolon": "; ", "pipe": " | "}[(match[1] or match[2]).lower()]
        compact = re.search(r"\b(?:no|without) (?:any )?spaces?\b", text, re.I)
        yield "separator", separator.strip() if compact else separator
    elif re.search(r"\bone (?:item )?per line\b", text, re.I):
        yield "separator", "newline"
    if ranked:
        yield "ordering", "preserve"
    elif match := _ITEM_ORDER.search(text):
        yield "ordering", (match[1] or match[2]).lower()
    if match := re.search(rf"\b(?:list(?: of)?|return|supply|provide|give|output|exactly|only) "
                          rf"(?:exactly |the )?({_AMOUNT}) (?:items|entries|values|codes|names|identifiers|IDs|results)\b",
                          text, re.I):
        yield "item_count", _number(match[1])


def _directives(material: str, quotes: list[str], is_list: bool):
    """Inspect local answer requests. Ignore suggestions, input descriptions and examples."""
    material = re.sub(r"https?://\S+", " ", material)
    standalone_sort = is_list and not _REQUEST.search(material)
    for clause in re.split(r"[.!?;](?:\s+|$)|\n+|,\s*(?:but |then )", material, flags=re.I):
        clause = " ".join(clause.split())
        ranking_prefix = ""
        # A leading condition may mention a different format than the result.
        # Read the actual interrogative or imperative after an introductory phrase.
        for offset in re.finditer(r",\s+", clause):
            request_part = clause[offset.end():]
            if _QUESTION.match(request_part) or (
                    _REQUEST.match(request_part) and not _REQUEST.search(clause[:offset.start()])
                    and not _QUESTION.match(clause)):
                # "By descending cost, return the IDs" specifies the comparison
                # before the output request. Keep the key out of item constraints.
                prefix = clause[:offset.start()]
                if (is_list and re.match(r"^(?:in|by|ranked|sorted|ordered|arranged)\b", prefix, re.I)
                        and not _SKIP.search(prefix) and _ranking_key(prefix)):
                    ranking_prefix = clause[:offset.end()]
                clause = request_part
                break
        # A later prohibition or suggestion cannot cancel an earlier instruction.
        if excluded := _SKIP.search(clause):
            clause = clause[:excluded.start()].rstrip(" ,")
        if not clause or _BOUND.search(clause):
            continue
        hinted = any(quote and quote.rstrip(".?!") in clause for quote in quotes)
        question = _QUESTION.match(clause)
        request = _ORDER_REQUEST.match(clause) if standalone_sort else _REQUEST.search(clause)
        if request and not question:
            lead = clause[:request.start()]
            if lead and not _OUTPUT.search(clause) and not re.search(r"\b(?:please|and|then|you|must|should) $", lead, re.I):
                continue
            clause = clause[request.start():]
            if re.match(r"^use\b", clause, re.I) and re.search(
                    r"\b(?:input|file|column|source|provided|given|to (?:find|look|compute|read|identify))\b", clause, re.I):
                continue
        elif not question and not (
                hinted and re.search(r"\b(?:must|should|requested|required|send|respond|want|need)\b", clause, re.I)):
            continue
        # A description of the source's ordering cannot override the output.
        # Keep "order of the ..." intact until the comparison key is known.
        output = re.split(r"\b(?:from|based on|given|where|whose|that (?:are|have)|for example)\b",
                          clause, flags=re.I)[0].strip()
        key = _ranking_key(output) if is_list or _ITEM_ORDER.search(output) else None
        if key:
            # Width, alphabet and other properties of a key do not constrain the labels.
            _, comma, suffix = output[key.end():].partition(",")
            clause = output[:key.end()] + comma + suffix
        if re.search(r"\b(?:(?:sum|total|product|average|number|count|meaning|example|name) of|how many)\b",
                     clause, re.I) and not _OUTPUT.search(clause):
            continue
        # The format of an operand, filter or example does not constrain the output.
        clause = re.split(r"\bof (?:the|a|an)\b", clause if key else output, flags=re.I)[0].strip()
        quote = ranking_prefix + (output if key else clause)
        if len(quote) <= 320:
            yield clause, quote, bool(key or ranking_prefix)


def grounded_constraints(sources: dict[str, str], contract: dict) -> list[dict]:
    """Bind the host's supported rules to caller text, even when the planner omitted them."""
    hints = contract.get("format_constraints") or []
    quotes = [hint["quote"] for hint in hints] + (contract.get("requirements") or [])
    constraints = []
    seen = set()
    for source, material in sources.items():
        for clause, quote, ranked in _directives(material, quotes, contract.get("kind") == "list"):
            for kind, value in _rules(clause, ranked):
                if (kind, value) not in seen:
                    seen.add((kind, value))
                    constraints.append(dict(kind=kind, value=value, source=source, quote=quote))
    return constraints


def grounded_hints(sources: dict[str, str], contract: dict) -> list[dict]:
    """Keep only values whose exact instruction comes from an authorized source."""
    grounded = grounded_constraints(sources, contract)
    accepted = []
    for hint in contract.get("format_constraints", ()):
        quote = " ".join(hint["quote"].split()).rstrip(".?!")
        if quote and any(rule["kind"] == hint["kind"] and rule["value"] == hint["value"]
                         and (quote in rule["quote"] or
                              (rule["quote"] in quote and quote in " ".join(sources[rule["source"]].split())))
                         for rule in grounded):
            accepted.append(hint)
    return accepted


def constraint_values(rules: list[dict]) -> dict:
    """Reject incompatible instructions rather than choosing an arbitrary interpretation."""
    values = {}
    for rule in rules:
        kind, value = rule["kind"], rule["value"]
        if kind in values and values[kind] != value:
            raise ValueError(f"Resolve conflicting {kind} requirements in the task.")
        values[kind] = value
    return values


def _check_date(value: str, pattern: str) -> None:
    numbers = re.findall(r"[0-9]+", value)
    if pattern == "YYYYMMDD":
        numbers = [value[:4], value[4:6], value[6:]]
    parts = re.findall(r"YYYY|MM|DD", pattern)
    try:
        if re.sub("[0-9]", "X", value) != re.sub("[YMD]", "X", pattern):
            raise ValueError
        fields = dict(zip(parts, map(int, numbers), strict=True))
        date(fields["YYYY"], fields["MM"], fields["DD"])
    except (ValueError, KeyError) as error:
        raise ValueError(f"Supply a valid calendar date in {pattern} format.") from error


def apply_constraints(value: str, rules: dict) -> str:
    """Check a single value or list item. Never invent characters or complete partial identifiers."""
    if prefix := rules.get("prefix"):
        if not value.startswith(prefix):
            raise ValueError(f"Include the requested prefix {prefix!r}.")
    if (excluded := rules.get("exclude_prefix")) and value.startswith(excluded):
        raise ValueError(f"Omit the prefix {excluded!r}.")
    payload = value[len(prefix or ""):]
    measured = value if rules.get("includes_prefix") else payload
    if (length := rules.get("length")) and len(measured) != length:
        raise ValueError(f"Supply exactly {length} characters as requested.")
    if (alphabet := rules.get("alphabet")) and not _ALPHABETS[alphabet](payload):
        raise ValueError(f"Use only the requested character set ({alphabet}).")
    if pattern := rules.get("date"):
        _check_date(payload, pattern)
    if (case := rules.get("case")) and payload.isascii():
        payload = payload.upper() if case == "uppercase" else payload.lower()
    elif case and payload != (payload.upper() if case == "uppercase" else payload.lower()):
        raise ValueError(f"Use {case} as requested.")
    return (prefix or "") + payload
