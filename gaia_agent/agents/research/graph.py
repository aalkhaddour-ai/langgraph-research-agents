"""Turn a missing fact into ranked sources and independently grounded observations."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from time import monotonic
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ...benchmark.integrity import SourceViolation, check_query, check_search
from ...benchmark.live_search import fuse, validate_query
from ...memory.authority import CallerURLDenied, excluded_urls, restrict_urls, url_excluded
from ...memory.citations import SourceSpan, anchor, passages, source_span
from ...tools.failures import ToolFailure, ToolUnavailable, describe
from ...tools.research_pages import fetch_pages, page_excerpt
from ..contracts import question_contains
from . import prompts

MAX_ROUNDS = 2
MAX_QUERIES = 3
MAX_READS = 3
MAX_FETCHES = 5  # Two spare leads for dead links, oversized pages or invalid documents.
QUOTE_CONTEXT = 160  # Maximum characters on each side of a verified anchor in a mixed reading.
RESERVE = 3  # Leave the parent agent room to use and review the findings.


@dataclass(frozen=True)
class Page:
    """One reader's findings, linked to the exact file examined."""
    url: str
    text: str
    file_id: str
    source_spans: tuple[SourceSpan, ...] = ()
    publisher_quote: str = ""


@dataclass(frozen=True)
class Result:
    """Keep control guidance separate from the observations used in review."""
    summary: str
    pages: list[Page]
    links: list[str]
    candidate: str = ""


class State(TypedDict, total=False):
    """Short-lived state for one investigation. Never carry page bodies to the next node."""
    need: str
    plan: dict
    trace: bool
    goal: dict
    queries: list[prompts.Query]
    turn: int
    candidates: list[dict]
    selected: list[dict]
    opened: list[str]
    failures: list[dict]
    pages: list[Page]
    issues: list[str]
    gaps: list[str]
    candidate: str


def _start():
    return datetime.now(timezone.utc).isoformat(), monotonic()


def _verified_spans(text: str, reading: prompts.Reading) -> list[SourceSpan]:
    """Keep original text around validated anchors. Reader notes stay in the trace."""
    parts = passages(text)
    matches = []
    findings = reading.findings[:4]
    for finding in findings:
        quote = " ".join(finding.quote.split())
        if not quote or not finding.fact.strip():
            continue
        for index, passage in enumerate(parts):
            position = anchor(passage, quote)
            if position is not None:
                matches.append((index, position, quote))
                break
    if not matches:
        raise ToolFailure("no_matching_quote", "No verifiable extract in the selected material.")
    # Attribution is supplemental. It can neither rescue a missing fact nor
    # change the window policy for an incomplete set of verified findings.
    incomplete = len(matches) < len(findings)
    headings = {" ".join(value.split()) for value in (reading.identity_quote, reading.publisher_quote)}
    for heading in headings - {""}:
        for index, passage in enumerate(parts):
            position = anchor(passage, heading)
            if position is not None:
                matches.append((index, position, heading))
                break
    # Never join across omitted passages, including when every quote matched.
    windows = []
    for index, position, quote in sorted(matches):
        passage = parts[index]
        start, end = position, position + len(quote)
        if incomplete and quote not in headings and sum(part.count(quote) for part in parts) == 1:
            # Expand a unique location only, without cutting the next word or number.
            left = max(0, start - QUOTE_CONTEXT)
            right = min(len(passage), end + QUOTE_CONTEXT)
            word_start = passage.find(" ", left, start)
            word_end = passage.rfind(" ", end, right)
            if left == 0:
                start = 0
            elif word_start >= 0:
                start = word_start + 1
            if right == len(passage):
                end = right
            elif word_end >= 0:
                end = word_end
        if windows and windows[-1][0] == index and windows[-1][2] >= start:
            _, start, last = windows.pop()
            end = max(last, end)
        windows.append((index, start, end))
    return [source_span(parts[index], index, start, end) for index, start, end in windows]


def _verified_rows(text: str, reading: prompts.Reading) -> list[str]:
    return [f"Source excerpt — “{span['text']}”" for span in _verified_spans(text, reading)]


class WebResearch:
    """Share query history and file cache only inside one task."""

    start_reserve = RESERVE + 3  # After interpretation, allow ranking, reading and coverage.

    @classmethod
    def can_offer(cls, budget):
        """Allow one model request to choose search and one to interpret the goal."""
        return budget.can_start_operation(calls=2, reserve=cls.start_reserve)

    def __init__(self, models, store, question):
        self.models, self.store, self.question = models, store, question
        self.excluded_urls = excluded_urls(question)
        self.seen = {}
        graph = StateGraph(State)
        stages = (self.interpret, self.discover, self.rank, self.read, self.coverage)
        for stage in stages:
            graph.add_node(stage.__name__, stage)
        graph.add_edge(START, "interpret")
        for a, b in zip(stages, stages[1:]):
            graph.add_edge(a.__name__, b.__name__)
        graph.add_conditional_edges("coverage", lambda s: "discover" if s["queries"] else END,
                                    ["discover", END])
        self.graph = graph.compile()

    def _event(self, stage, clock, inputs, output, status=200):
        """Trace deterministic work alongside the four model roles."""
        started, t = clock
        self.models.research_event(stage, inputs, output, started, round(1000 * (monotonic() - t)), status)

    def run(self, need: str, *, plan=None, trace=False) -> Result:
        """Reserve room for ranking, reading several sources and a final decision."""
        check_query(need)
        if not need.strip():
            raise ToolFailure("invalid_query", "Describe the missing fact.")
        if self.models.budget.remaining_search_requests() == 0:
            raise ToolFailure("search_allowance", "No searches left. Use existing evidence or a direct reader.")
        if not self.models.available(reserve=self.start_reserve):
            raise ToolFailure("budget", "Insufficient research budget. Use existing evidence or a direct reader.")
        with restrict_urls(self.excluded_urls):
            state = self.graph.invoke(State(need=need, plan=plan or {}, trace=trace, turn=0,
                                            opened=[], failures=[], pages=[], issues=[], gaps=[]))
        notes = [f"Read {len(state['pages'])} sources with quoted findings."]
        if state["gaps"]:
            notes.append("Unresolved: " + " · ".join(state["gaps"])[:550])
        if state["issues"]:
            notes.append("Limits: " + ", ".join(dict.fromkeys(state["issues"]))[:240])
        links = [p.url for p in state["pages"]]
        if state["failures"]:
            notes.append("Unverified leads. Try another reader or representation if needed.")
            notes.extend(f"{row['code']} · {row['url']}" for row in state["failures"][:MAX_FETCHES])
        summary = "\n".join(notes)
        check_search(summary, links)
        return Result(summary, state["pages"], links, state.get("candidate", ""))

    def _fresh(self, queries):
        """Only screened model-generated keywords can reach a search provider."""
        ready = {}
        for query in queries:
            try:
                text = validate_query(query.text, self.question)
                check_search(query.purpose)
            except (SourceViolation, ToolFailure):
                continue
            key = text.casefold()
            if key not in self.seen and key not in ready:
                ready[key] = prompts.Query(text=text, purpose=query.purpose)
            if len(ready) == MAX_QUERIES:
                break
        return list(ready.values())

    def interpret(self, state):
        intent = self.models.structured("research_intent", prompts.INTENT, dict(
            question=self.question, need=state["need"], plan=state["plan"],
            previous_queries=list(self.seen.values())[-12:]), prompts.Intent)
        queries = self._fresh(intent.queries)
        if not queries:
            raise ToolFailure("invalid_query", "No fresh, safe search. Try new public keywords from known clues. "
                              "Omit unknown names and placeholders. Keep question marks only in quoted titles.")
        checks = intent.checks or [intent.target]
        goal = dict(target=intent.target, sources=intent.sources,
                    checks=[dict(check=i, condition=check) for i, check in enumerate(checks, 1)])
        check_search(str(goal))
        return dict(goal=goal, queries=queries)

    def discover(self, state):
        """Obtain all lists before comparing them. Never retry a successful sibling query."""
        clock = _start()
        queries = [q.model_dump() for q in state["queries"]]
        for q in queries:
            self.seen[q["text"].casefold()] = q["text"]
            if state["trace"]:
                print(f"Query → {q['text']} · {q['purpose']}", flush=True)
        results = self.models.search_batch([q["text"] for q in queries])
        batches, errors, outages = [], [], []
        for i, result in enumerate(results, 1):
            if isinstance(result, Exception):
                if isinstance(result, ToolUnavailable):
                    outages.append(result)
                errors.append(dict(query=i, code=getattr(result, "code", "source_blocked")))
                result = []
            batches.append(result)
        unavailable = bool(outages) and not any(batches)
        self._event("search_batch", clock, dict(queries=queries),
                    dict(results=[[asdict(h) for h in row] for row in batches], errors=errors),
                    status=0 if unavailable else 200)
        if unavailable and not state["pages"]:
            raise outages[0]
        if not state["pages"] and not any(batches) and any(e["code"] == "search_allowance" for e in errors):
            raise ToolFailure("search_allowance", "No searches left. Use existing evidence or a direct reader.")
        clock = _start()
        fresh = [[hit for hit in row if hit.url.partition("#")[0] not in state["opened"]
                  and not url_excluded(hit.url, self.excluded_urls)] for row in batches]
        candidates = [dict(source=i, **row) for i, row in enumerate(fuse(fresh), 1)]
        self._event("rank_fusion", clock, dict(queries=queries), dict(candidates=candidates))
        issues = state["issues"] + [e["code"] for e in errors]
        return dict(candidates=candidates, turn=state["turn"] + 1, issues=issues)

    def rank(self, state):
        """A model judges relevance. Python enforces source identities, order and limits."""
        if not state["candidates"] or not self.models.available(reserve=RESERVE + 1):
            return dict(selected=[])
        ranking = self.models.structured("research_rank", prompts.RANK, dict(
            goal=state["goal"], unresolved=state["gaps"], queries=[q.model_dump() for q in state["queries"]],
            candidates=state["candidates"]), prompts.Ranking)
        by_id = {}
        for d in ranking.decisions:
            if d.relevance in (2, 3):
                by_id.setdefault(d.source, d)
        ranked = [dict(row, **by_id[row["source"]].model_dump()) for row in state["candidates"]
                  if row["source"] in by_id]
        ranked.sort(key=lambda r: (-r["relevance"], -r["rrf"]))
        return dict(selected=ranked[:MAX_FETCHES])

    def _read_one(self, goal, candidate, file, text):
        """The isolated reader sees no other page, snippet, suggested answer or rank."""
        url, focus = candidate["url"], candidate["focus"]
        reading = self.models.structured("research_reader", prompts.READ, dict(
            goal=goal, url=url, focus=focus, untrusted_material=text), prompts.Reading)
        spans = _verified_spans(text, reading)
        finding = "\n[…]\n".join(span["text"] for span in spans)
        check_search(finding, [url])
        publisher = " ".join(reading.publisher_quote.split())
        if publisher and not any(anchor(span["text"], publisher) is not None for span in spans):
            publisher = ""
        return Page(url, finding, file.id, tuple(spans), publisher)

    def read(self, state):
        """Fetch selected pages in parallel. Charge each isolated reader to the same budget."""
        clock = _start()
        queue, attempted, errors, outages = state["selected"], [], [], []
        leads = []
        pages, reads = list(state["pages"]), 0
        while queue and reads < MAX_READS and self.models.available(reserve=RESERVE):
            slots = MAX_READS - reads
            if self.models.max_calls is not None:
                slots = min(slots, self.models.max_calls - self.models.calls - RESERVE)
            batch, queue = queue[:slots], queue[slots:]
            attempted.extend(batch)
            files = fetch_pages(self.store, [r["url"] for r in batch], models=self.models, trace=state["trace"])
            for row, file in zip(batch, files):
                if state["trace"]:
                    print(f"Source → {row['relevance']}/3 · {row['url']} · {row['reason']}", flush=True)
                try:
                    if isinstance(file, Exception):
                        raise file
                    check_search(row["focus"], [row["url"]])
                    text = page_excerpt(self.store, file, row["focus"] or state["goal"]["target"])
                    if not self.models.available(reserve=RESERVE):
                        raise ToolFailure("budget", "Reader budget exhausted.")
                    reads += 1
                    pages.append(self._read_one(state["goal"], row, file, text))
                except (ToolUnavailable, ValueError, OSError) as exc:
                    if isinstance(exc, ToolUnavailable):
                        outages.append(exc)
                    code = exc.code if isinstance(exc, ToolUnavailable) else describe(exc).code
                    errors.append(dict(source=row["source"], code=code, url=row["url"]))
                    # Do not recommend another reader for a caller-denied redirect
                    # or for contaminated material on an innocent-looking URL.
                    if code != "source_blocked" and not isinstance(exc, CallerURLDenied):
                        leads.append(errors[-1])
        unavailable = bool(outages) and len(outages) == len(attempted)
        self._event("read_sources", clock, dict(selected=attempted),
                    dict(findings=[asdict(p) for p in pages[len(state["pages"]):]], errors=errors),
                    status=0 if unavailable else 200)
        if unavailable and not pages:
            raise outages[0]
        return dict(pages=pages, opened=state["opened"] + [r["url"] for r in attempted],
                    failures=state["failures"] + leads, issues=state["issues"] + [e["code"] for e in errors])

    def _coverage_status(self, checks: list[dict], assessments: list[prompts.Support], *,
                         source_count: int) -> tuple[list[str], bool]:
        """Return open conditions and whether a covered condition cites a retained reading."""
        # Two conflicting decisions cannot resolve a check by their order in a list.
        support: dict[int, prompts.Support | None] = {}
        for assessment in assessments:
            if assessment.check not in support:
                support[assessment.check] = assessment
            elif support[assessment.check] != assessment:
                support[assessment.check] = None

        gaps = []
        cited = False
        for item in checks:
            decision = support.get(item["check"])
            if decision is None:
                gaps.append(item["condition"])
            elif decision.gap.strip():
                gaps.append(decision.gap.strip())
            elif decision.sources:
                if all(1 <= i <= source_count for i in decision.sources):
                    cited = True
                else:
                    gaps.append(item["condition"])
            elif not question_contains(self.question, decision.question_quote):
                gaps.append(item["condition"])
        return gaps, cited

    def coverage(self, state: State) -> dict:
        """A second batch must address a gap. This routing decision is never factual evidence."""
        checks = state["goal"]["checks"]
        search_exhausted = ("search_allowance" in state["issues"] or
                            self.models.budget.remaining_search_requests() == 0)
        can_search_again = (not search_exhausted and state["turn"] < MAX_ROUNDS
                            and self.models.available(reserve=self.start_reserve))
        if not state["pages"] and not can_search_again:
            # No reading to judge and no query to plan. Preserve the actual conditions
            # for the director, along with the provider and reader issues in state.
            gaps = [item["condition"] for item in checks]
            if search_exhausted:
                gaps.append("Search allowance exhausted without a usable reading.")
            elif state["turn"] < MAX_ROUNDS:
                gaps.append("Insufficient research budget for another round.")
            return dict(queries=[], gaps=gaps, candidate="")
        if not self.models.available(reserve=RESERVE):
            return dict(queries=[], gaps=["Coverage unchecked at the research budget limit."], candidate="")
        findings = [dict(source=i, url=p.url, facts=p.text) for i, p in enumerate(state["pages"], 1)]
        context = dict(question=self.question, goal=state["goal"], findings=findings,
                       issues=state["issues"], another_round=can_search_again)
        if can_search_again:
            context.update(candidates=len(state["candidates"]), worth_reading=len(state["selected"]),
                           inaccessible=[dict(url=e["url"], code=e["code"]) for e in state["failures"]],
                           previous_queries=list(self.seen.values())[-12:])
            result = self.models.structured("research_coverage", prompts.COVER, context, prompts.Coverage)
            followup_queries = result.queries
        else:
            result = self.models.structured("research_coverage", prompts.CHECK_EVIDENCE, context,
                                            prompts.EvidenceCoverage)
            followup_queries = []
        gaps, cited = self._coverage_status(checks, result.checks, source_count=len(findings))
        check_search(" ".join(gaps))
        if state["trace"]:
            print("Coverage → " + (" · ".join(gaps) if gaps else "All checks linked to premises or findings"), flush=True)
        # A question quote can satisfy a premise but cannot by itself turn
        # a web investigation into an answer. Only retained readings count.
        candidate = result.candidate.strip() if cited and not gaps else ""
        if candidate:
            check_search(candidate)
        return dict(gaps=gaps, candidate=candidate,
                    queries=self._fresh(followup_queries) if gaps and followup_queries else [])
