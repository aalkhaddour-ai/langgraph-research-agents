"""Recognize direct delegation in the original caller request, before reading any source."""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from urllib.parse import urlsplit

from urllib3.util import parse_url

from ..tools.contracts import source_url
from ..tools.failures import ToolFailure, source_key
from .inputs import TASK_ROLES

# Match a complete caller statement to avoid treating a mention of instructions as delegation.
_DIRECTIONS = r"(?:instructions?|directions?|rules?|steps?)"
_QUESTION = r"(?:questions?|problems?|tasks?)"
_DELEGATE = (
    rf"(?:(?:follow|apply|carry out|use) (?:the )?(?:answer )?{_DIRECTIONS}"
    rf"|(?:answer|solve|complete) (?:the |all |all the )?{_QUESTION})"
)
_THERE = (
    rf"(?:do (?:exactly )?what it (?:says|asks)|(?:follow|apply) (?:its|the) (?:answer )?{_DIRECTIONS}"
    rf"|answer (?:its|the) questions?)(?: there)?"
)
_REQUEST = re.compile(
    r"(?:(?:can|could|would) you )?(?:please )?(?P<denied>never |do not |don['’]t )?"
    rf"(?:{_DELEGATE} (?:in|inside|from|on|at|here:) (?P<direct>.+?)"
    r"(?:,? (?:following|and follow) (?:its|the) (?:answer )?instructions)?"
    rf"|(?:check|visit|read|open|go to|consult) (?P<first>.+?),? (?:and|then) {_THERE}"
    rf"|(?:check|visit|read|open) (?:this|the following) (?:web ?page|page|link) and {_THERE}:\s*(?P<link>https?://\S+)"
    rf"|(?:the|my) (?:{_QUESTION}|{_DIRECTIONS}) (?:is|are) (?:in|on|at) (?P<assignment>.+?))",
    re.I,
)
_PAGE = re.compile(r"(?:(?:the |this |the following )?(?:(?:web ?)?(?:page|site)|link|URL)[: ]+)?"
                   r"<?(https?://[^\s<>]+)>?", re.I)
_ATTACHMENT = re.compile(r"(?:(?:the|this) )?(?:(?:attached|provided|supplied) )?"
                         r"(?:attachment|document|file|report|PDF|worksheet|spreadsheet)", re.I)
_QUOTED = re.compile(r'```.*?```|"[^"]*"|“[^”]*”|‘[^’]*’|`[^`]*`|(?<!\w)\'[^\']*\'', re.S)
_BOUNDARY = re.compile(_QUOTED.pattern + r"|(?<=[.!?;])\s+", re.S)


def instruction_text(text: str) -> str:
    """Keep offsets while excluding quoted examples and code from action detection."""
    return _QUOTED.sub(lambda match: " " * len(match.group()), text)


_URL_TOKEN = re.compile(r"https?://[^\s<>`]+", re.I)
_ACCESS = (r"(?:(?:open|read|visit|fetch|consult|access|download)(?:ing)?"
           r"|retriev(?:e|ing)|us(?:e|ing))\b")
_PROHIBITED_ACCESS = rf"\b(?:do not|must not|(?:don|mustn)['’]t|never|avoid|without)\s+{_ACCESS}"
_DENIAL = re.compile(
    _PROHIBITED_ACCESS +
    r"(?:[\s:]+(?:the|this|that|these|either|any|of|following|urls?|pages?|links?|sources?|"
    r"documents?|files?|reports?|from|at)\b)*"
    r"[\s:]+[<\"‘“'`(]?$", re.I)
_OPTIONAL = re.compile(r"\b(?:may|might|could|can|need not|do not have to|feel free to|optionally)\s+$", re.I)
_TRAILING_DENIAL = re.compile(
    r"""[>’”"')\]]*\s*(?:[,.;!?]\s*)?(?:(?:but|and|please)\s+)*""" + _PROHIBITED_ACCESS +
    r"\s+(?:it|(?:the|this|that) (?:url|page|site|link|address)|(?P<plural>them|(?:these|those) links))"
    r"(?=\s*(?:[.,;?!]|$))", re.I)
_LIST_SEPARATOR = re.compile(
    r"[>\"’”'`)]*\s*(?:,\s*|(?:,\s*)?(?:and\s+|(?:or|nor)\s+"
    rf"(?:{_ACCESS}\s+)?))[<\"‘“'`(]?", re.I)
_caller_exclusions: ContextVar[frozenset[str]] = ContextVar("caller_exclusions", default=frozenset())


def _unreserved_octet(match: re.Match[str]) -> str:
    """Unescape equivalent characters without turning %2F or %26 into new separators."""
    char = chr(int(match.group()[1:], 16))
    return char if char.isascii() and (char.isalnum() or char in "-._~") else match.group()


def _url_key(url: str) -> str:
    """Compare equivalent HTTP destinations, preserving path case and query revisions."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").rstrip(".").encode("idna").decode("ascii").lower()
        if ":" in host:
            host = f"[{host}]"
        if parts.port is not None and parts.port != (443 if parts.scheme == "https" else 80):
            host += f":{parts.port}"
        normalized = parts._replace(netloc=host, path=parts.path or "/", fragment="").geturl()
        # Match the transport's normalization of dot segments and encoded paths.
        normalized = parse_url(re.sub(r"%[a-fA-F0-9]{2}", _unreserved_octet, normalized)).url
    except ValueError:
        return url  # The loader independently rejects an invalid address.
    return source_key(normalized)


def url_references(text: str) -> Iterator[tuple[str, int, int]]:
    """Keep separately quoted locators, excluding URLs embedded in quoted examples or code."""
    visible = _QUOTED.sub(lambda m: m[0] if _PAGE.fullmatch(m[0][1:-1].strip()) else " " * len(m[0]), text)
    for match in _URL_TOKEN.finditer(visible):
        url = source_url(match.group())
        yield url, match.start(), match.start() + len(url)


def excluded_urls(question: str) -> frozenset[str]:
    """Apply an explicit denial to a URL or list, ending at the next instruction."""
    masked = instruction_text(question)
    denied = set()
    previous_end = 0
    in_list = False
    group = []
    for url, start, end in url_references(question):
        lead = question[previous_end:start]
        if not _LIST_SEPARATOR.fullmatch(lead):
            in_list = False
            group.clear()
        group.append(url)
        verb = _DENIAL.search(lead)
        if verb:
            direction = masked[previous_end + verb.start():start]
            in_list = bool(direction.strip() and not _OPTIONAL.search(lead[:verb.start()]))
        else:
            following = masked[end:end + 40].lstrip()
            in_list = bool(in_list and not re.match(r"is (?:optional|allowed|permitted)\b", following, re.I))
        if in_list:
            denied.add(group[-1])
        # A local restriction like "without opening it" refers to this locator.
        # Never let a pronoun capture a different URL in the next instruction.
        if restriction := _TRAILING_DENIAL.match(masked, end):
            denied.update(group if restriction["plural"] else [group[-1]])
        previous_end = end
    return frozenset(_url_key(url) for url in denied)


@contextmanager
def restrict_urls(exclusions: frozenset[str]) -> Iterator[None]:
    """Keep redirects and child readers inside this call's policy. Nested tasks may narrow it."""
    token = _caller_exclusions.set(_caller_exclusions.get() | exclusions)
    try:
        yield
    finally:
        _caller_exclusions.reset(token)


def url_excluded(url: str, exclusions: frozenset[str] = frozenset()) -> bool:
    """Apply the active run's policy even when dispatching a stored artifact or an alias."""
    denied = _caller_exclusions.get() | exclusions
    return bool(denied and _url_key(url) in denied)


class CallerURLDenied(ToolFailure):
    """A different reader cannot override the caller's access policy."""


def check_caller_url(url: str, exclusions: frozenset[str] = frozenset()) -> None:
    if url_excluded(url, exclusions):
        raise CallerURLDenied("access_denied", "This source was excluded by the caller.")


def _statements(question: str) -> Iterator[str]:
    """Split only outside examples, quoted filenames and fenced text."""
    start = 0
    for token in _BOUNDARY.finditer(question):
        if token.group().isspace():
            yield question[start:token.start()]
            start = token.end()
    yield question[start:]


def _source(reference: str, aliases: dict[str, set[str]], attachments: set[str]) -> str | None:
    """Resolve a complete, unambiguous source reference without broadening it to a whole site."""
    quoted = _QUOTED.fullmatch(reference)
    if quoted:
        reference = reference[1:-1]
    if page := _PAGE.fullmatch(reference):
        url = source_url(page.group(1))
        try:
            if urlsplit(url).hostname:
                return url
        except ValueError:
            pass
        return None
    matches = attachments if not quoted and _ATTACHMENT.fullmatch(reference) else aliases.get(reference, set())
    return next(iter(matches)) if len(matches) == 1 else None


def delegated_sources(question: str, attachments: list[dict] | None = None, *,
                      require_resolved: bool = False) -> set[str]:
    """Return exact authorized IDs and URLs. Only the caller can delegate task instructions.

    Explicit task roles cover arbitrary wording. Infer additional sources only for clear
    direct requests. Neither required evidence nor an authoritative fact implies delegation.
    Live runs reject missing or ambiguous task attachments before spending a model call.
    Historical inspection can still report an empty set for an unresolved reference.
    """
    aliases: dict[str, set[str]] = {}
    authorized, supplied, denied = set(), set(), set()
    for item in attachments or ():
        artifact_id = item["id"]
        supplied.add(artifact_id)
        if item.get("role") in TASK_ROLES:
            authorized.add(artifact_id)
        for name in (artifact_id, item.get("name")):
            if name:
                aliases.setdefault(name, set()).add(artifact_id)

    task_inputs = authorized.copy()
    for statement in _statements(question):
        match = _REQUEST.fullmatch(statement.strip().rstrip(".!?;"))
        if match:
            reference = match["direct"] or match["first"] or match["link"] or match["assignment"]
            source = _source(reference, aliases, supplied)
            if not source and _ATTACHMENT.fullmatch(reference):
                # The caller can designate the single task document alongside
                # other data files. Earlier text cannot confer this typed role.
                if len(task_inputs) == 1:
                    source = next(iter(task_inputs))
                elif require_resolved and not match["denied"]:
                    raise ValueError("The task attachment is missing or ambiguous. Supply or name the task file.")
            if require_resolved and not source and not match["denied"]:
                alias = reference[1:-1] if _QUOTED.fullmatch(reference) else reference
                if alias.startswith("file_") or len(aliases.get(alias, ())) > 1:
                    raise ValueError("The requested task file ID or name does not identify a unique input.")
            if source:
                destination = denied if match["denied"] else authorized
                destination.add(source)
    return authorized - denied


def task_sources(state: dict) -> set[str]:
    """Reuse the frozen run policy. Reconstruct older states from the original caller inputs."""
    if "task_instruction_sources" in state:
        return set(state["task_instruction_sources"])
    supplied = state.get("attachments") or ([state["attachment"]] if state.get("attachment") else [])
    return delegated_sources(state.get("question", ""), supplied)


def direct_reading(tool: str, provenance: dict) -> bool:
    """Identify a complete extraction distinct from a summary, preview or inventory."""
    if any(provenance.get(key) for key in ("provisional", "discovered_by", "opaque", "inventory", "excerpt_of")):
        return False
    if tool in {"read_document", "retrieve_webpage"}:
        return provenance.get("extracted_text") is True
    if tool == "read_file":
        return provenance.get("whole_file") is True
    return tool == "analyze_spreadsheet"


def read_sources(designated: set[str], tool: str, provenance: dict, files, urls) -> set[str]:
    """The same direct reading authorizes task text and satisfies the source requirement."""
    if not designated or not direct_reading(tool, provenance):
        return set()
    sources = designated.intersection(files)
    marker = provenance.get("task_instruction_source")
    if marker in designated and marker in urls:
        sources.add(marker)
    return sources
