"""Stable obligations derived from the request and designated task instructions."""

import re
from collections.abc import Iterable
from typing import NotRequired, TypedDict

from ...memory.authority import excluded_urls, instruction_text, read_sources, task_sources, url_excluded, url_references
from ...memory.citations import literal_texts
from ...memory.inputs import TASK_ROLES
from ...tools.contracts import source_url
from ..formatting import grounded_format
from ..format_constraints import grounded_constraints
from .contracts import RecordGroup, SourceMention, record_terms
from .record_identity import (LINK, QUOTE_STYLES, identifies_work, literal_phrase, matching_groups, possessives,
                              quoted_passage, reading_titles, source_title_in, title_pattern)


class TaskRequirements(TypedDict):
    """The host preserves task requirements independently of the research method."""

    revision: int
    required_sources: list[str]
    named_sources: NotRequired[list[str]]
    source_qualifiers: NotRequired[dict[str, list[str]]]  # Explicit edition or version labels by exact title.
    described_sources: NotRequired[list[str]]  # Original clauses for works lacking literal titles.
    # Each group describes one record. Its issuing credit may be elsewhere on the same document.
    source_identifiers: NotRequired[dict[str, list[RecordGroup]]]
    web_search: str
    instruction_sources: list[str]
    format_quotes: NotRequired[list[str]]
    format_constraints: NotRequired[list[dict]]
    constraints: list[str]
    criteria: list[str]
    evidence_need: str
    proof: str
    guarantee: str
    program: bool
    arithmetic: bool
    selection: bool


def allows_answer_without_reading(requirements: dict) -> bool:
    """A guess cannot take the place of a required input, search or program."""
    return not any(requirements.get(key) for key in ("required_sources", "named_sources", "program", "web_search"))


def instruction_sources(state: dict) -> dict[str, str]:
    """Collect caller directions and exact readings of the sources they delegated.

    Instructions alongside a file are caller text. They do not automatically
    authorize the file itself, its derivatives, or any of its outbound links.
    """
    question = state["question"]
    attachments = state.get("attachments") or []
    designated = task_sources(state)
    authorized = {"question": question}
    for item in attachments:
        source = item["id"]
        if directions := item.get("instructions"):
            authorized[source] = "\n".join(filter(None, (authorized.get(source), directions)))
    for source in sorted(designated):
        authorized.setdefault(source, "")
    if not designated:
        return authorized

    for obs in state["memory"].get_observations(evidence_only=True):
        if obs.coverage.get("complete") is False:
            continue
        sources = read_sources(designated, obs.tool, obs.provenance, obs.files, obs.urls)
        for source in sorted(sources):
            authorized[source] += "\n" + obs.text
    return authorized


def _quote(text, pattern):
    for match in re.finditer(pattern, text, re.I):
        if not re.search(r"\b(?:no|without|avoid|never|not|(?:don|mustn)['’]t)\s+(?:a |any |include |provide )*$",
                         text[max(0, match.start() - 24):match.start()], re.I):
            return match.group()
    return ""


_REQUIRED = re.compile(r"\b(?:use|from|at|read|according to|consult|on|check|using|inspect|in|open|"
                       r"based on|refer to|found at|given by|required|mandatory|"
                       r"(?:title|duration|author|contents?|transcript|metadata|description) of)\b", re.I)
_CONDITION = r"(?:optional(?:ly)?|if (?:useful|helpful|needed|available))"
_LEADING_CONDITION = re.compile(
    rf"((?:^|[.!?;\n]|\b(?:but|then|instead)\b)\s*(?:please\s+)?{_CONDITION}),\s+", re.I)
_OPTIONAL = re.compile(rf"\b(?:{_CONDITION}|e\.g|example|you (?:may|can|could)|suggested|such as|"
                       r"(?:do not|don't) use)\b", re.I)
_NEGATED = re.compile(r"\b(?:do not|must not|(?:don|mustn)['’]t|never|avoid|need not|without|feel free to)\b", re.I)
_SUPPLIED = re.compile(r"\b(?:attached|attachments?|supplied|provided|excerpt|extract|passage|quoted text)\b", re.I)
# Only the syntax of the supplied address is needed for a literal operation.
# An intervening reference to a page or document still requires the source.
_ADDRESS_AS_TEXT = re.compile(
    r"\b(?:string|literal|sentence|phrase|(?:domain(?: name)?|host(?:name)?|scheme|protocol|path|segments?|"
    r"characters?|slashes|dots?|digits?|letters?)\s+(?:(?:is|are)\s+)?(?:from|of|in|within)"
    r"(?:\s+(?:(?:the|this|following|given)\s+)*(?:url|link|address|string))?)\s*[:(<]?\s*$", re.I)


def _reference_context(text: str, start: int, end: int):
    """Keep local suggestions and negations separate from later instructions."""
    # Keep offsets for a quoted locator while masking directions in a quoted example.
    masked = instruction_text(text)
    lead = LINK.sub(lambda m: "link" + m.group()[len(source_url(m.group())):], masked[:start])
    lead = _LEADING_CONDITION.sub(r"\1 ", lead)
    lead = re.split(r"[.!?;]\s+|\n|\b(?:but|then|instead)\s+|(?:,|\band\b)\s*"
                    r"(?=(?:please\s+)?(?:use|read|consult|visit|inspect|open|check|refer to)\b)",
                    lead, flags=re.I)[-1][-140:]
    following = masked[end:end + 36].lstrip(" ,(")
    return lead, following


def _required_reference(text: str, start: int, end: int, *, named=False, locator=False) -> bool:
    """An example or suggestion applies locally, never to a later instruction."""
    lead, following = _reference_context(text, start, end)
    if locator and _ADDRESS_AS_TEXT.search(lead):
        return False
    if _NEGATED.search(lead) or _OPTIONAL.search(lead) or re.match(
            r"(?:is )?(?:optional|if (?:useful|helpful|needed|available))\b", following, re.I):
        return False
    if named:
        # The planner identifies the named work, which can itself be the
        # sentence subject. Check local exclusions without a verb whitelist.
        # In a comparison only the first item may have been supplied.
        modifier = re.split(r"\b(?:and|with|against|versus|to)\b", lead, flags=re.I)[-1]
        return not _SUPPLIED.search(modifier)
    return bool(_REQUIRED.search(lead) or re.match(r"(?:is )?(?:required|mandatory)\b", following, re.I))


def _required_attachment(item, text: str, count: int) -> bool:
    if item.get("required") or item.get("role") in TASK_ROLES:
        return True
    patterns = [re.escape(name) for name in (item["id"], item.get("name")) if name]
    patterns.append(r"(?:both|all)(?: (?:of )?the)?(?: attached| supplied| provided)? (?:files|attachments)")
    if count == 1:
        patterns.append(r"(?:the )?(?:attachment|(?:attached|provided|supplied) (?:file|document|spreadsheet|video))")
    references = re.finditer(r"(?<!\w)(?:" + "|".join(patterns) + r")(?!\w)", text, re.I)
    return any(_required_reference(text, match.start(), match.end()) for match in references)


def _action_clauses(text: str):
    """Keep negations scoped to their action, including coordinated alternatives."""
    # Keep a leading condition with the action it modifies before splitting
    # independent commands. Other commas still end the previous instruction.
    text = _LEADING_CONDITION.sub(r"\1 ", text)
    boundary = r"[.!?;]\s+|\n|,?\s+(?:but|then)\s+|,\s+(?!if\b|optionally\b)"
    for clause in re.split(boundary, text, flags=re.I):
        # A later prohibition cannot cancel an earlier instruction. For example,
        # "use the program without searching" still asks for the program.
        yield _NEGATED.split(clause, maxsplit=1)[0]


def _required_search(text: str) -> str:
    """Preserve an explicit discovery instruction separately from permission to browse."""
    request = (r"\b(?:(?:use|using|perform|conduct|run|do)\s+(?:a |the )?(?:web|internet|online) search"
               r"|search (?:the (?:web|internet)|online))\b")
    for clause in _action_clauses(text):
        phrase = _quote(clause, request)
        if not phrase or _OPTIONAL.search(clause):
            continue
        if re.search(r"\b(?:feel free to|need not|do not have to|how (?:do|can|should) I)\b", clause, re.I):
            continue
        return phrase
    return ""


def _required_computation(text: str, request: str) -> bool:
    """Distinguish an instruction to compute from permission or a question about a language."""
    for clause in _action_clauses(text):
        if not _quote(clause, request):
            continue
        if re.search(r"\b(?:may|can|could|might|need not|feel free to|do not have to)\s+(?:also\s+)?"
                     r"(?:use|run|execute|write|calculate|compute|solve|implement|simulate|perform)\b|"
                     rf"\b(?:{_CONDITION}|how (?:do|can|should) I)\b",
                     clause, re.I):
            continue
        return True
    return False


def _requires_program(text: str) -> bool:
    return _required_computation(
        text, r"\b(?:(?:using|use|run|with|write)\s+(?:a\s+)?(?:python|program|script)|"
              r"(?:calculate|compute|solve|implement|simulate|write|run|perform)\b[^.!?;\n]{0,90}\bin Python)\b")


def requests_supplied_script(question: str) -> bool:
    """Require a direct instruction, including polite requests, before scheduling code."""
    return _required_computation(
        instruction_text(question),
        r"^\s*(?:(?:can|could|would) you |you (?:must|should) )?(?:please )?"
        r"(?:execute|run)\s+(?:the\s+)?(?:(?:attached|supplied|provided|python)\s+)*(?:script|program|code)\b")


_RELEASE = (r"(?:(?P<number>\d+(?:\.\d+)*)(?:st|nd|rd|th)?\s+(?P<kind>edition|version)\b"
            r"|(?P<label>edition|version|v\.?)\s*:?\s*(?P<value>\d+(?:\.\d+)*)(?!\w|\.\d))")
_BEFORE_TITLE = re.compile(r"(?<!\w)(?<!\d\.)" + _RELEASE + r"""\s+of\s+(?:the\s+)?["']?$""", re.I)
_AFTER_TITLE = re.compile(r"""["']?(?:\s*[,.:;(\[—–-]\s*|\s+)""" + _RELEASE + r"(?!\s+of\b)", re.I)


def _source_qualifiers(text: str, start: int, end: int) -> set[str]:
    """Bind explicit labels to this occurrence, never an incidental year or another work."""
    qualifiers = set()
    for match in (_BEFORE_TITLE.search(text, max(0, start - 96), start), _AFTER_TITLE.match(text, end)):
        if match:
            label = (match["kind"] or match["label"]).casefold()
            kind = "edition" if label == "edition" else "version"
            qualifiers.add(f"{kind} {match['number'] or match['value']}")
    return qualifiers


def _reading_qualifiers(source: str, material: tuple[str, ...]) -> set[str]:
    return {label for text in material for content, match in reading_titles(source, text)
            for label in _source_qualifiers(content, match.start(), match.end())}


def annotate_titles(requirements: dict, row: dict) -> dict:
    """Show the director which literal titles a reading contains, without choosing a citation."""
    if not external_observation(row, requirements.get("evidence_need")):
        return row
    material = tuple(literal_texts(row))
    titles = {}
    for source in requirements.get("named_sources", ()):
        if source in requirements.get("described_sources", ()):
            continue
        requested = set(requirements.get("source_qualifiers", {}).get(source, ()))
        if requested:
            if matched := requested.intersection(_reading_qualifiers(source, material)):
                titles[source] = sorted(matched)
        elif any(source_title_in(source, text) for text in material):
            titles[source] = []
    return dict(row, matching_titles=titles) if titles else row


def identifies_source(requirements: dict, row: dict, source: str, identity_quote: str = "") -> bool:
    """Check whether one reading identifies the requested source in full."""
    return identifies_readings(requirements, source, [(row, identity_quote)])


def identifies_readings(requirements: dict, source: str, readings: list[tuple[dict, str]]) -> bool:
    """Cover every required edition or record. Reject unrelated extra citations."""
    if not readings or not source.strip():
        return False
    requested = set(requirements.get("source_qualifiers", {}).get(source, ()))
    groups = requirements.get("source_identifiers", {}).get(source, ())
    missing_groups = set(range(len(groups)))
    # One descriptor can refer to several records. A planner must not drop an
    # explicit number by omitting it from all the proposed identifier groups.
    numbers = set(re.findall(r"\b\w*\d\w*(?:[./-]\w+)*\b", source)) if groups else set()
    covered = set()
    for row, identity_quote in readings:
        if not external_observation(row, requirements.get("evidence_need")):
            return False
        material = tuple(literal_texts(row))
        if requested:
            labels = _reading_qualifiers(source, material)
            if not requested.intersection(labels):
                return False
            covered.update(labels)
        elif groups:
            quote = quoted_passage(material, identity_quote)
            matches = matching_groups(source, groups, quote, row, material)
            if not matches:
                return False
            missing_groups.difference_update(matches)
            numbers = {number for number in numbers if not source_title_in(number, quote)}
        elif not identifies_work(requirements, source, material, identity_quote):
            return False
    return requested <= covered and not missing_groups and not numbers


def missing_record_details(requirements: dict, source: str, rows: list[dict], links: list[dict]) -> str:
    """Explain a failed binding using only known observation IDs and the caller's terms."""
    groups = requirements.get("source_identifiers", {}).get(source, ())
    missing = set(range(len(groups)))
    known = {row["id"]: row for row in rows if external_observation(row, requirements.get("evidence_need"))}
    rejected = set()
    unidentified = set()
    unanchored = set()
    for link in links:
        if link["source"] != source or link["evidence_id"] not in known:
            continue
        row = known[link["evidence_id"]]
        material = tuple(literal_texts(row))
        quote = quoted_passage(material, link.get("identity_quote", ""))
        if not quote and link.get("identity_quote", "").strip():
            unanchored.add(row["id"])
            continue
        if not groups:
            if quote and not identifies_work(requirements, source, material, quote):
                unidentified.add(row["id"])
            continue
        matches = matching_groups(source, groups, quote, row, material)
        if not matches:
            rejected.add(row["id"])
        missing.difference_update(matches)
    if unidentified:
        return ("The quote exists in " + ", ".join(sorted(unidentified)) +
                " but does not identify the required record. If the caller supplied distinguishing "
                "terms elsewhere, replan with the same task_quote and one identifier group per record. "
                "Reuse the readings. Otherwise seek a passage identifying the source. ")
    gaps = [" + ".join(record_terms(groups[i])) for i in sorted(missing)]
    guidance = ("No continuous identity_quote found in " + ", ".join(sorted(unanchored)) +
                ". Copy just one identifying heading, sentence or row. Never join excerpts. "
                "The supporting fact can appear elsewhere in the reading. " if unanchored else "")
    return (guidance + ("Unmatched citations at " + ", ".join(sorted(rejected)) + ". " if rejected else "")
            + ("Still needed: " + "; ".join(gaps) + ". " if gaps else ""))


def _unquote_clause(clause: str) -> str:
    phrase = clause.translate(QUOTE_STYLES).strip()
    if len(phrase) > 1 and phrase[0] in "\"'" and phrase[-1] == phrase[0]:
        return phrase[1:-1].strip()
    return phrase


def _title_occurrences(name: str | None, clause: str, material: str):
    """Resolve the title inside the quoted clause and yield the caller's original spelling."""
    text = material.translate(QUOTE_STYLES)
    if clause:
        phrase = _unquote_clause(clause)
        if not phrase:
            return
        spans = [match.span() for match in re.finditer(literal_phrase(phrase), text)]
        if not spans:
            return
    else:
        spans = [(0, len(text))]
    if name is None:
        # An unnamed work has one literal descriptor. Never reconstruct a
        # title from words scattered across the question or different records.
        for start, end in spans:
            description = text[start:end]
            if len(description.split()) < 2 or LINK.search(description):
                continue
            if not title_pattern(description).match(text, start):
                continue
            excluded = any(rule.search(description) for rule in (_OPTIONAL, _NEGATED, _SUPPLIED))
            required = not excluded and _required_reference(text, start, end, named=True)
            yield " ".join(material[start:end].split()), required, set()
        return
    # Keep offsets aligned with the full instruction so local qualifiers outside
    # a short quotation still apply. A URL alone cannot establish a second source.
    masked = LINK.sub(lambda m: "\0" * len(m.group()), text)
    comparable = possessives(masked)
    pattern = title_pattern(possessives(name))
    for start, end in spans:
        for match in pattern.finditer(comparable, start, end):
            # A shortened quotation must not create a false word boundary.
            if match.end() == end and not pattern.match(comparable, match.start()):
                continue
            if clause and not re.search(r"\w", text[start:match.start()] + text[match.end():end]):
                continue
            title = " ".join(material[match.start():match.end()].split())
            required = _required_reference(text, match.start(), match.end(), named=True)
            yield title, required, _source_qualifiers(comparable, match.start(), match.end())


def _repeats_locators(terms: list[str], clause: str, materials: Iterable[str]) -> bool:
    """Match complete addresses in one original clause, including case-sensitive paths and queries."""
    phrase = _unquote_clause(clause)
    if not phrase or not all(LINK.fullmatch(term) for term in terms):
        return False
    expected = {source_url(term) for term in terms}
    for material in materials:
        # Parse the full input so a truncated quote cannot turn a URL prefix into a match.
        references = list(url_references(material))
        for match in re.finditer(literal_phrase(phrase), material.translate(QUOTE_STYLES)):
            if expected <= {url for url, start, end in references if match.start() <= start and end <= match.end()}:
                return True
    return False


def _resolve_sources(candidates: Iterable[SourceMention | str], authorized, attachments):
    """Separate an excluded reading from a required citation we could not locate."""
    supplied = {possessives(str(item.get(key, ""))).casefold()
                for item in attachments for key in ("id", "name")}
    names: dict[str, set[str]] = {}
    unanchored = False
    for candidate in candidates:
        if isinstance(candidate, str):  # Historical untyped requirement.
            name, clause, records = candidate.strip(), "", ()
        else:
            if candidate.role != "required_reading":
                continue
            name, clause, records = candidate.name, candidate.task_quote, candidate.identifier_groups
            if not clause:
                unanchored = True
                continue
            # Direct locators have their own obligation and permission checks in
            # task_requirements. Only an exact, unqualified duplicate can be discarded.
            if name is not None and LINK.search(name):
                unanchored |= not _repeats_locators([name], clause, authorized.values())
                continue
            if name is None:
                groups = [record_terms(record) for record in records] or [[_unquote_clause(clause)]]
                if all(len(group) == 1 for group in groups) and _repeats_locators(
                        [group[0] for group in groups], clause, authorized.values()):
                    continue
        if name is not None and (not name or possessives(name).casefold() in supplied or LINK.search(name)):
            continue
        occurrences = [entry for material in authorized.values()
                       if all(source_title_in(term, material) for record in records for term in record_terms(record))
                       for entry in _title_occurrences(name, clause, material)]
        if not occurrences and clause:
            unanchored = True
        for title, required, qualifiers in occurrences:
            if required and possessives(title).casefold() not in supplied:
                names.setdefault(title, set()).update(qualifiers)
    return names, unanchored


def check_mentions(state: dict, mentions: list[SourceMention]) -> tuple[list[SourceMention], bool]:
    """Keep only grounded readings for a targeted repair. Never echo an invented title."""
    authorized = instruction_sources(state)
    attachments = state.get("attachments") or []
    retained = []
    unresolved = False
    for mention in mentions:
        names, invalid = _resolve_sources([mention], authorized, attachments)
        if names and mention not in retained:
            retained.append(mention)
        if invalid and len(mention.records) > 1:
            # Retain each grounded record if another one needs correction.
            for record in mention.records:
                single = mention.model_copy(update={"records": [record]})
                grounded, _ = _resolve_sources([single], authorized, attachments)
                if grounded and single not in retained:
                    retained.append(single)
        unresolved |= invalid
    return retained, unresolved


def source_repair_targets(state: dict, mentions: list[SourceMention]) -> list[dict]:
    """Point to a grounded clause and the fields to repair without echoing invented text."""
    instructions = instruction_sources(state)
    targets = []
    for mention in mentions:
        if mention.role != "required_reading" or mention.name is not None or not mention.task_quote:
            continue
        # Choose a single caller input. A word from a different attachment
        # cannot validate a qualifier missing from this description's source.
        candidates = [(clause, text) for text in instructions.values()
                      for clause, required, _ in _title_occurrences(None, mention.task_quote, text) if required]
        if not candidates:
            continue
        for record in mention.records:
            if isinstance(record, list):  # Historical flat identifiers have no field roles.
                continue
            fields = {"key": [record.key], "qualifiers": record.qualifiers}
            if record.publisher:
                fields["publisher"] = [record.publisher]
            alternatives = []
            for clause, text in candidates:
                target = dict(task_quote=clause, invalid_fields=[])
                for field, terms in fields.items():
                    supported = [term for term in terms if source_title_in(term, text)]
                    if len(supported) != len(terms):
                        target["invalid_fields"].append(field)
                    if supported:
                        target[field] = supported if field == "qualifiers" else supported[0]
                alternatives.append(target)
            # Keep the best single match, including good terms in a partially invalid list.
            target = min(alternatives, key=lambda item: (
                len(item["invalid_fields"]), "key" not in item, -len(item.get("qualifiers", ()))))
            if target["invalid_fields"] and target not in targets:
                targets.append(target)
    return targets


def keeps_required_records(targets: list[dict], validated: list[SourceMention]) -> bool:
    """Keep the caller's clause even when the planner invented the key. Bind surviving terms together."""
    def normalized(text):
        return " ".join(possessives(text).split()).casefold()

    def preserves(target, mention):
        if (mention.role != "required_reading"
                or normalized(_unquote_clause(mention.task_quote)) != normalized(target["task_quote"])):
            return False
        if not any(field in target for field in ("key", "qualifiers", "publisher")):
            # No grounded identifier survives. The original source is still mandatory.
            return True
        qualifiers = {normalized(term) for term in target.get("qualifiers", ())}
        for record in mention.records:
            if isinstance(record, list):
                continue
            if "key" in target and normalized(record.key) != normalized(target["key"]):
                continue
            if "publisher" in target and normalized(record.publisher or "") != normalized(target["publisher"]):
                continue
            # A grounded qualifier may become the corrected key. It cannot
            # migrate to a detached credit or a different record.
            if qualifiers <= {normalized(term) for term in (record.key, *record.qualifiers)}:
                return True
        return False

    return all(any(preserves(target, mention) for mention in validated) for target in targets)


def proof_instruction(text: str) -> str:
    """Require a written proof only for a request addressed to the solver.

    An imperative can start a clause or follow a preceding instruction. A
    relative clause describes an input or a property of the requested result.
    """
    action = (r"(?:prove|justify|derive|demonstrate|show (?:your work|that)|"
              r"(?:provide|submit|write|give|show|include|present|supply|return) "
              r"(?:(?:a|an|the|your|valid|formal|complete|rigorous|short|brief|"
              r"mathematical|written) )*(?:proof|justification|derivation|certificate))\b")
    for clause in re.split(r"[.!?;:\n]\s*|,\s+(?:then\s+)?|\s+(?:and|then)\s+", text, flags=re.I):
        instruction = clause.strip()
        if _OPTIONAL.search(instruction):
            continue
        if re.match(r"(?:(?:can|could|would) you |you (?:must|should) )?(?:please )?" + action,
                    instruction, re.I):
            return instruction
        if not _NEGATED.search(instruction) and re.search(
                r"\b(?:(?:proof|justification|derivation|certificate) (?:is )?required|"
                r"with (?:a |your )?(?:proof|justification|derivation))\b", instruction, re.I):
            return instruction
    return ""


def task_directions(text: str) -> str:
    """Mask quoted examples and URLs, preserving punctuation between requests."""
    return LINK.sub(lambda m: m[0][len(source_url(m[0])):], instruction_text(text))


def requests_properties(text: str) -> bool:
    """Distinguish a requested source property from a value in the material itself."""
    metadata = re.search(r"\b(?:metadata|duration|file size|file ?name|title|author|uploader|channel name|"
                         r"publication date|upload date|page count|resolution)\b", text, re.I)
    content = re.search(r"\b(?:transcript|captions?|contents?|footage|visible|appears? on screen|"
                        r"spoken|pictured|shown|hear|see in|according to the text)\b", text, re.I)
    return bool(metadata and not content)


def task_requirements(state, plan, contract_revision, recording=None, *, named_sources=()) -> TaskRequirements:
    """Preserve hard obligations from the request even when a plan omits a detail."""
    previous = state.get("requirements") or {}
    sources = instruction_sources(state)
    text = "\n".join(sources.values())
    required = list(previous.get("required_sources", []))
    attachments = state.get("attachments") or ()
    named = list(previous.get("named_sources", []))
    descriptions = list(previous.get("described_sources", []))
    identifiers = {name: list(groups) for name, groups in previous.get("source_identifiers", {}).items()}
    qualifiers = {name: set(values) for name, values in previous.get("source_qualifiers", {}).items()}
    for source in named_sources:
        grounded, _ = _resolve_sources([source], sources, attachments)
        named.extend(grounded)
        for name, labels in grounded.items():
            if labels:
                qualifiers.setdefault(name, set()).update(labels)
        if isinstance(source, SourceMention) and source.name is None:
            descriptions.extend(grounded)
            for group in source.identifier_groups:
                for name in grounded:
                    groups = identifiers.setdefault(name, [])
                    if group not in groups:
                        groups.append(group)
    required.extend(sorted(task_sources(state)))
    for attachment in attachments:
        if _required_attachment(attachment, text, len(attachments)):
            required.append(attachment["id"])
    # A recorded plan cannot promote a quoted example or an excluded address
    # into a fetch requirement. Resolve each occurrence in its own instruction.
    denied = excluded_urls(state["question"])
    for instruction in sources.values():
        for url, start, end in url_references(instruction):
            if not url_excluded(url, denied) and _required_reference(instruction, start, end, locator=True):
                required.append(url)
    text = task_directions(text)
    need = previous.get("evidence_need") or (recording.evidence_need if recording else "")
    if not need and (required or named):
        need = "properties" if requests_properties(text) else "content"
    # Calendar separators are not arithmetic operators.
    quantities = re.sub(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", "", text)
    requirements = TaskRequirements(
        revision=contract_revision, required_sources=list(dict.fromkeys(required)),
        instruction_sources=list(sources), constraints=list(plan["understanding"]["constraints"]),
        criteria=[g["success_criteria"] for g in plan["subgoals"]], evidence_need=need or "",
        proof=previous.get("proof") or proof_instruction(text),
        guarantee=previous.get("guarantee") or _quote(text, r"\b(?:guarantees?|guaranteed|always|every legal|"
                                                     r"for all|regardless of|under all)\b"),
        web_search=previous.get("web_search") or _required_search(text),
        program=bool(previous.get("program") or _requires_program(text)),
        arithmetic=bool(_quote(quantities, r"\b(?:add|subtract|multiply|divide|sum|average|calculate|total|percentage|"
                               r"ratio|difference|product of|round to|plus|minus|multiplied by|divided by)\b|"
                               r"\b(?:how many|how much|amount|balance|net)\b[^.!?;\n]*\bless\b(?!\s+than\b)|"
                               r"\d\s*[-+*/×÷]\s*\d")),
        selection=bool(plan["output_contract"].get("kind") == "count" or _quote(
            text, r"\b(?:count|how many|which of|number of|qualifying|duplicates?|include each)\b")))
    if named:
        requirements["named_sources"] = list(dict.fromkeys(named))
    if qualifiers:
        requirements["source_qualifiers"] = {name: sorted(values) for name, values in qualifiers.items()}
    if descriptions:
        requirements["described_sources"] = list(dict.fromkeys(descriptions))
    if identifiers:
        requirements["source_identifiers"] = identifiers
    # Carry only exact, authorized display instructions into rendering. Never
    # concatenate the full document with the user's question or candidate.
    contract = plan["output_contract"]
    rules = grounded_constraints(sources, contract)
    if rules:
        requirements["format_constraints"] = rules
    quotes = []
    for reference, material in sources.items():
        if reference == "question":
            continue
        if contract.get("unit_request") and grounded_format(contract, material).get("include_unit"):
            quotes.append(contract["unit_request"])
        quotes.extend(label for label in contract.get("labels", []) if label and label in material)
    if quotes:
        requirements["format_quotes"] = list(dict.fromkeys(quotes))
    return requirements


def refresh_requirements(state: dict) -> dict:
    """A later authorized reading can add checks without another planning call."""
    if not state.get("plan") or not task_sources(state):
        return {}
    current = task_requirements(state, state["plan"], state["contract_revision"])
    return {"requirements": current} if current != state.get("requirements") else {}


def opened_input_ids(proof, manifest=None) -> set[str]:
    """Only host-observed reads within the exact input scope establish file access."""
    bound = proof.get("bound_inputs") or manifest or {}
    offered = bound.get("files", proof.get("available_files", ()))
    observed = bound.get("opened_files", proof.get("opened_files", ()))
    return set(offered).intersection(observed)


def eligible_reading(provenance: dict, need: str | None) -> bool:
    """Check what the operation inspected. Metadata can establish a requested property."""
    scope = provenance.get("scope")
    return (not provenance.get("provisional") and not provenance.get("opaque")
            and scope not in {"catalog", "receipt", "search", "calculation", "computation", "workspace_output"}
            and (scope != "properties" or need == "properties"))


def external_observation(row, need):
    """A URL in a search lead or an acquisition receipt is not a reading."""
    return (any(url.startswith(("https://", "http://")) for url in row.get("urls", ()))
            and row.get("status", "success") == "success" and row.get("kind", "fact") == "fact"
            and not any(row.get(k) for k in ("failed", "error", "guidance", "inactive_reason"))
            and eligible_reading(row.get("provenance", {}), need))


def reading_sources(provenance: dict, files, urls) -> set[str]:
    """Return the input identities actually represented by a reading."""
    from ...tools.failures import source_key

    sources = set(files)
    if provenance.get("origin_id"):
        sources.add(provenance["origin_id"])
    if provenance.get("requested_page") is not False:
        sources.update(source_key(url) for url in urls)
    return sources


def unresolved_sources(state: dict, *, snapshot=None) -> list[str]:
    """Return mandatory inputs with no matching successful inspection or audited direct read."""
    from ...tools.failures import source_key

    requirements = state.get("requirements") or {}
    required = requirements.get("required_sources", [])
    named = requirements.get("named_sources", [])
    needs_search = bool(requirements.get("web_search"))
    if not required and not needs_search and not named:
        return []
    inspected = set()
    designated = task_sources(state).intersection(required)
    read_instructions = set()
    rows = (snapshot["evidence"] if snapshot is not None else
            [dict(tool=item.tool, provenance=item.provenance, files=item.files, urls=item.urls,
                  kind=getattr(item, "kind", "fact"))
             for item in state["memory"].entries if item.evidence])
    for row in rows:
        details = row.get("provenance", {})
        if any(row.get(k) for k in ("failed", "error", "guidance")):
            continue
        if details.get("scope") == "computation":
            proof = details.get("computation") or {}
            if (not details.get("provisional") and not details.get("opaque")
                    and proof.get("facts") and proof.get("audit", {}).get("approved")):
                inspected.update(opened_input_ids(proof))
            continue
        if not eligible_reading(details, requirements.get("evidence_need")):
            continue
        if details.get("discovered_by") == "web_search" and row.get("urls"):
            needs_search = False
        inspected.update(reading_sources(details, row.get("files", ()), row.get("urls", ())))
        if details.get("requested_page") is not False:
            # Search summaries, partial file reads and a program opening a file
            # do not deliver the task itself to the agent.
            read_instructions.update(read_sources(designated, row.get("tool", ""), details,
                                                  row.get("files", ()), row.get("urls", ())))
    if snapshot and snapshot.get("code") and snapshot.get("facts") and snapshot.get("audit", {}).get("approved"):
        inspected.update(opened_input_ids(snapshot, state.get("bound_inputs")))
    missing = [ref for ref in required if source_key(ref) not in inspected
               or (ref in designated and ref not in read_instructions)]
    # A reading permits a proposal. Only an independent review can judge
    # which publication a page actually represents and whether it suffices.
    if named and not any(external_observation(row, requirements.get("evidence_need")) for row in rows):
        missing.extend(named)
    if needs_search:
        missing.append("a page found through the requested web search")
    return missing


def describe_source_gaps(state: dict, missing: list[str]) -> str:
    """Distinguish a partial reading from a missing one without granting it source credit."""
    from ...tools.failures import source_key

    required = set(state["requirements"].get("required_sources", ()))
    partial = {}
    for item in state["memory"].get_observations(evidence_only=True):
        if not item.provenance.get("provisional") or item.provenance.get("opaque"):
            continue
        for key in reading_sources(item.provenance, item.files, item.urls):
            partial[key] = item

    messages = []
    unavailable = []
    for source in missing:
        reading = partial.get(source_key(source)) if source in required else None
        if reading is None:
            unavailable.append(source)
            continue
        coverage = reading.coverage
        details = [reading.id]
        if "inspected" in coverage and "sampled" in coverage:
            details.append(f"{coverage['inspected']}/{coverage['sampled']} inspected")
        if coverage.get("budget_reason") == "time":
            details.append("too little time for the next request")
        elif coverage.get("budget_reason") == "model_calls":
            details.append("model call allowance reached for this stage")
        messages.append(f"Required source inspection incomplete ({', '.join(details)}): {source}")
    if unavailable:
        messages.append("Required source could not be inspected: " + ", ".join(unavailable))
    return " ".join(messages)
