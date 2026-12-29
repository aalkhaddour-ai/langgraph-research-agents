"""Fresh model requests for investigations and isolated searches."""

import base64
import json
import re
from random import random
from time import monotonic, sleep

from openai import APIConnectionError, APIError, APITimeoutError, OpenAI

from .budget import BudgetExhausted, BudgetProfile, RunBudget
from .search_service import SearchService
from .benchmark.integrity import SourceViolation, check_search
from .benchmark.search import SEARCH_SOURCES, checked_citations
from .config import reasoning_options, resolve_model_name, response_limits
from .memory.context import review_input
from .memory.tokens import token_count
from .tools.contracts import (FrameBatch, FrameSequence, IdentityCatalog, VisualClass, VisualClasses, VisualGuide,
                              description_schema, identity_schema)
from .tools.failures import ToolUnavailable
from .tools.rate_limits import api_cooldown
from .tools.retrieval import MAX_ATTEMPTS, MAX_WAIT, current_attempt, model_quota_code, reserve_retry
from .prompts import readers as prompts
from .tracing.llm_io import _public
from .tracing.roles import require_current_role
from .tracing.expenses import transcription


def _reader_input(query: str, text: str, images: list, *, labels=(), **context) -> list:
    """Keep the question, untrusted material and ordered images in one user message."""
    check_search(text)  # Cached pages and extracted documents may predate source checks.
    material = json.dumps(dict(query=query, untrusted_material=text, **context),
                          ensure_ascii=False, separators=(",", ":"))
    blocks = [{"type": "input_text", "text": material}]
    for index, (mime, data) in enumerate(images):
        if labels:
            blocks.append({"type": "input_text", "text": labels[index]})
        encoded = base64.b64encode(data).decode("ascii")
        blocks.append({"type": "input_image", "image_url": f"data:{mime};base64,{encoded}"})
    return [{"role": "user", "content": blocks}]


def image_count(payload) -> int:
    """Count pictures in the reader request without retaining any pixels."""
    blocks = payload[0]["content"] if isinstance(payload, list) else ()
    return sum(block["type"] == "input_image" for block in blocks)


class InvalidModelDecision(ValueError):
    """The completed turn supplied no unambiguous decision under the active schema."""


class IncompleteModelResponse(BudgetExhausted):
    """A structured turn ended before a complete decision was received."""


def _final_message(messages):
    """Commentary is trace data. Only a single terminal assistant decision can drive the graph."""
    if not messages:
        raise ValueError
    last = messages[-1]
    if (last.get("role") != "assistant" or last.get("status", "completed") != "completed"
            or last.get("phase") not in (None, "final_answer")):
        raise ValueError
    # Some models omit phase. Never guess which of several possible decisions to execute.
    if any(message.get("phase") != "commentary" for message in messages[:-1]):
        raise ValueError
    return last


def _result(body, schema):
    """Validate the final message only. Refusals and interrupted turns cannot supply actions."""
    invalid = ValueError
    try:
        reason = (body.get("incomplete_details") or {}).get("reason")
        messages = [item for item in body.get("output") or [] if item["type"] == "message"]
        refused = any(block["type"] == "refusal" for item in messages for block in item.get("content") or [])
        if not refused and not body.get("error") and reason in (None, "max_output_tokens"):
            if body.get("status") == "incomplete" and (schema or reason == "max_output_tokens"):
                return None
            if body.get("status") == "completed":
                if schema is not None:
                    invalid = InvalidModelDecision
                final = _final_message(messages)
                texts = [block["text"] for block in final["content"] if block["type"] == "output_text"]
                if schema is None:
                    # Keep search tool records for citation checks. The trace retains every message.
                    output = [item for item in body["output"] if item["type"] != "message" or item is final]
                    return "".join(texts).strip() or "NOT_FOUND", output
                if len(texts) == 1:
                    return schema.model_validate_json(texts[0])
    except (ValueError, KeyError, TypeError, AttributeError):
        # Schema validation errors can echo the original model output.
        pass
    raise invalid("The model declined the request or returned invalid output.")


def _usage(role, limit, body):
    """Count every attempt. Cached inputs and reasoning are subsets of the totals."""
    usage = body.get("usage") or {}
    return dict(
        role=role, max_output_tokens=limit, status=_public(body.get("status", "error")),
        incomplete_reason=_public((body.get("incomplete_details") or {}).get("reason")),
        input_tokens=usage.get("input_tokens", 0), output_tokens=usage.get("output_tokens", 0),
        cached_tokens=(usage.get("input_tokens_details") or {}).get("cached_tokens", 0),
        reasoning_tokens=(usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0),
        summaries=[],
    )


def model_errors(usage):
    """Keep the request role and HTTP outcome even when inference ends before a prediction."""
    return [dict(role=row["role"], status=row["http_status"]) for row in usage if "http_status" in row]


class Models:
    """Share credentials and limits, never a conversation, between specialist calls."""

    def __init__(self, client: OpenAI, default: str, overrides: dict, native: bool,
                 max_calls: int | None, timeout: float | None, *, budget=None):
        self.client = client
        self.default = default
        self.overrides = overrides
        self.role_options: dict[str, dict] = {}
        self.reasoning = reasoning_options(native)
        self.budget = budget or RunBudget(BudgetProfile(max_calls=max_calls, timeout=timeout),
                                          clock=lambda: monotonic())
        self.retries: list[str] = []  # Role names only. Never retain partial output.
        self.tool_retries: list[dict] = []  # Timing and error codes only, separate from model retries.
        self.usage: list[dict] = []  # Diagnostics only. Never added to another prompt.
        self.search_events: list[dict] = []
        self.search_question = ""
        self._citation_titles = {}
        self.search_provider: str | None = None

        self.search_service = SearchService(self)

    @property
    def max_calls(self):
        return self.budget.max_calls

    @max_calls.setter
    def max_calls(self, value):
        self.budget.max_calls = value

    @property
    def calls(self):
        return self.budget.calls

    @property
    def calls_by_role(self):
        return self.budget.calls_by_role

    @property
    def final_used(self):
        return self.budget.final_used

    @property
    def deadline(self):
        return self.budget.deadline

    @deadline.setter
    def deadline(self, value):
        self.budget.deadline = value

    @property
    def reserve_seconds(self):
        return self.budget.reserve_seconds

    def time_left(self) -> bool:
        """Local work still observes the shared deadline, independent of call count."""
        self.budget.check_cancelled()
        return self.budget.remaining_time_seconds() != 0

    def research_event(self, name, inputs, output, started_at, duration_ms, status):
        """Optional observer for non-model research stages. Off outside traced trials."""

    def search_batch(self, queries):
        return self.search_service.search_batch(queries)

    def available(self, reserve: int | None = None) -> bool:
        return self.budget.can_start_operation(reserve=reserve, final=reserve == 0)

    def _client(self, final=False, *, role="other", retry=False):
        """One SDK attempt per ledger entry. SDK retries stay disabled."""
        timeout = self.budget.charge_model_request(role, final=final, retry=retry)
        return self.client.with_options(max_retries=0, timeout=timeout)

    def structured(self, role, instructions, context, schema, *, final=False):
        """Serialize graph state separately from multimodal reader inputs."""
        fields = context if isinstance(context, dict) else {}
        key = "observations" if "observations" in fields else "evidence"
        allocation = getattr(fields.get(key), "allocation", None)
        # A code writer needs the exact field layout that Python receives. Only
        # readers of completed evidence can use a denser table representation.
        if final or role == "answer_evaluator":
            context = review_input(context)
        payload = json.dumps(context, ensure_ascii=False, separators=(",", ":"))
        if allocation is not None:
            model = resolve_model_name(role, self.overrides, self.default)
            delivered = context[key]
            allocation = dict(allocation, sent=token_count(delivered, model),
                              shared=sum("same_text_as" in row for row in delivered))
        return self._parse(role, instructions, payload, schema, final=final, graph_turn=True,
                           evidence_context=allocation)

    def wait_on_overload(self, role, headers, attempt, remaining_wait, *, final=False, code="http_503"):
        """Respect the provider delay and protect the following required stages."""
        delay = api_cooldown(headers)
        if delay is None:
            delay = 2 ** (attempt - 1) + random()
        if (attempt >= MAX_ATTEMPTS or delay > remaining_wait
                or not self.budget.can_start_operation(seconds=delay, final=final, retry=True)
                or not reserve_retry(delay)):
            raise ToolUnavailable(role, code, max(attempt, current_attempt())) from None
        self.usage[-1]["retry_wait_seconds"] = delay
        sleep(delay)
        if not self.budget.can_start_operation(final=final, retry=True):
            raise ToolUnavailable(role, code, attempt) from None
        return remaining_wait - delay

    def _parse(self, role, instructions, payload, schema=None, *, final=False, graph_turn=False,
               evidence_context=None, **tools):
        """Share one attempt ceiling across HTTP failures and output truncation."""
        require_current_role(role)
        settings = self.role_options.get(role, {})
        model = resolve_model_name(role, self.overrides, self.default)
        effort = settings.get("reasoning_effort", self.reasoning.get("effort", "none"))
        reasoning = reasoning_options(effort != "none", effort, model=model)
        options = dict(model=model, instructions=instructions, input=payload, store=False)
        if reasoning:
            options["reasoning"] = reasoning
        if "verbosity" in settings:
            options["text"] = {"verbosity": settings["verbosity"]}
        images = image_count(payload)
        limit, retry_limit = response_limits(settings, final=final, images=bool(images))
        remaining_wait = MAX_WAIT
        for attempt in range(1, MAX_ATTEMPTS + 1):
            # Each attempt respects the deadline, call limit and reserved final decision.
            # Keep the original question and schema. Never feed partial output back.
            client = self._client(final, role=role, retry=attempt > 1)
            responses = client.responses.with_raw_response
            if attempt > 1:
                self.retries.append(role)
            options["max_output_tokens"] = limit
            self.usage.append(dict(_usage(role, limit, {}), model_role=role, model=_public(model),
                                   reasoning_effort=effort, verbosity=settings.get("verbosity")))
            if evidence_context is not None:
                self.usage[-1]["evidence_context"] = evidence_context
            if images:
                self.usage[-1].update(images=images)
            try:
                response = (responses.parse(**options, text_format=schema) if schema else
                            responses.create(**options, **tools))
            except APIError as exc:
                self.usage[-1]["http_status"] = getattr(exc, "status_code", None)
                if (isinstance(exc, APITimeoutError) and client.timeout < self.budget.profile.request_timeout
                        and self.budget.remaining_time_seconds(final=final) == 0):
                    self.usage[-1]["local_deadline"] = True
                    raise BudgetExhausted("The model request reached the local stage deadline.") from None
                status = self.usage[-1]["http_status"]
                transient = isinstance(exc, APIConnectionError) or status in (408, 429, 500, 502, 503, 504)
                if quota := model_quota_code(exc):
                    raise ToolUnavailable(role, quota, max(attempt, current_attempt())) from None
                if graph_turn and transient:
                    headers = getattr(getattr(exc, "response", None), "headers", {})
                    remaining_wait = self.wait_on_overload(role, headers, attempt, remaining_wait, final=final,
                                                           code=f"http_{status}" if status else "network_error")
                    continue
                raise
            # The SDK's eager parser can reject partial JSON before we see why it stopped.
            try:
                body = response.http_response.json()
            except ValueError:
                body = None
            if not isinstance(body, dict):
                raise ValueError("The model returned an invalid response envelope.")
            self.usage[-1].update(_usage(role, limit, body))
            result = _result(body, schema)
            if result is not None:
                if effort != "none":
                    self.usage[-1]["summaries"] = [
                        note["text"] for item in body["output"] if item.get("type") == "reasoning"
                        for note in _public(item)["summary"] if isinstance(note["text"], str) and note["text"]
                    ]
                return result
            # A final retry belongs to the same selection and consumes a real call.
            # Never repeat a full decision or override an explicit token cap.
            if limit == retry_limit or attempt == MAX_ATTEMPTS:
                break
            if final:
                if not self.budget.can_start_operation(final=True, retry=True):
                    break
            elif not self.available():
                break
            if not reserve_retry():
                raise ToolUnavailable(role, "output_limit", current_attempt())
            limit = retry_limit
        if images:
            # A failed reader is distinct from exhausting the investigation.
            # Never score a guess derived from a partial inventory.
            code = ("vision_output_limit" if self.usage[-1]["incomplete_reason"] == "max_output_tokens"
                    else "vision_incomplete")
            raise ToolUnavailable(role, code, attempt)
        if schema is None:
            raise ValueError("The reader or search exhausted its output allowance.")
        raise IncompleteModelResponse("The structured response exceeded its output allowance.")

    def ask(self, role: str, query: str, text: str, images: list) -> str:
        """A reader receives one focused question plus its material, with tools disabled."""
        payload = _reader_input(query, text, images)
        text, _ = self._parse(role, prompts.READER, payload)
        return text

    def frame_guide(self, query, excerpt: str) -> list[dict]:
        """Ground the comparison vocabulary in exact mentions before viewing the clip."""
        check_search(excerpt)
        guide = self.structured("frame_guide", prompts.FRAME_GUIDE,
                                dict(query=query, untrusted_material=excerpt), VisualGuide)
        check_search(guide.model_dump_json())
        return [c.model_dump() for c in guide.candidates
                if c.mention.strip() and c.mention.casefold() in excerpt.casefold()]

    def read_frames(self, query: str, images: list, *, sequence: FrameSequence, guide=()) -> FrameBatch:
        """Only target positions may produce rows. Neighbors establish continuity."""
        labels = sequence.labels(f"Position {i + 1}" for i in range(len(sequence.targets)))
        material = f"Positions 1 through {len(sequence.targets)}."
        if guide:
            material += " Candidate features to check: " + json.dumps(guide, ensure_ascii=False)
        payload = _reader_input(query, material, images, labels=labels)
        batch = self._parse("analyze_video", prompts.FRAME_BATCH, payload, FrameBatch)
        check_search(batch.model_dump_json())
        return batch

    def describe_frames(self, query: str, images: list, *, sequence: FrameSequence, context="") -> dict[str, str]:
        """Bind each description to a required local slot, with no control over sampling."""
        schema = description_schema(len(sequence.targets))
        payload = _reader_input(query, context, images, labels=sequence.labels(schema.model_fields))
        reply = self._parse("analyze_video", prompts.VIDEO_READER, payload, schema)
        check_search(reply.model_dump_json())
        return reply.model_dump()

    def identify_frames(self, query, catalog) -> VisualClasses:
        """Align the collected descriptions without requesting additional views."""
        payload = _reader_input(query, json.dumps(catalog, ensure_ascii=False), [])
        refs = catalog["descriptors"]
        result = self._parse("analyze_video", prompts.FRAME_IDENTITIES, payload, IdentityCatalog, graph_turn=True)
        check_search(result.model_dump_json())
        groups = result.unique()
        buckets = {g.label: [] for g in groups}
        if not self.available(reserve=4):
            raise BudgetExhausted
        # The schema
        # rules out invented names, missing descriptors and references by list index.
        context = dict(query=query, groups=[g.model_dump() for g in groups],
                       descriptors={f"d{i}": text for i, text in refs.items()})
        choices = self.structured("frame_alignment", prompts.FRAME_ALIGNMENT, context,
                                  identity_schema(refs, buckets)).model_dump()
        for i in refs:
            buckets[choices[f"d{i}"]].append(i)
        return VisualClasses(groups=[VisualClass(refs=buckets[g.label], **g.model_dump())
                                     for g in groups])

    def troubleshoot(self, tool: str, code: str) -> tuple[str, list[str]]:
        """Research supported remedies using a public tool name and safe failure category."""
        topics = {
            "analyze_video": "yt-dlp FFmpeg public video streams",
            "analyze_audio": "FFmpeg audio transcription",
            "inspect_metadata": "yt-dlp ffprobe metadata",
            "execute_python": "Python offline Docker pip packages",
            "read_captions": "yt-dlp public subtitles and closed captions",
            "read_document": "pypdf UTF-8 text", "analyze_spreadsheet": "openpyxl",
        }
        topic = topics.get(tool, tool.replace("_", " "))
        return self.search(f"{topic} {code.replace('_', ' ')} official documentation",
                           technical=True)

    def search(self, query: str, *, technical=False) -> tuple[str, list[str]]:
        return self.search_service.search(query, technical=technical)

    def _hosted_search(self, query: str, technical: bool, event: dict) -> tuple[str, list[str]]:
        """Run OpenAI search independently. Preserve URLs for follow-up downloads."""
        # A positive site: selector asks for a real publisher restriction. Keep
        # checking every returned source regardless of the provider's filters.
        search_tool = {"type": "web_search"}
        domains = re.findall(r"(?i)(?:^|\s)site:((?:[a-z0-9-]+\.)+[a-z]{2,})(?=[/\s]|$)", query)
        if domains:
            search_tool["filters"] = {"allowed_domains": list(dict.fromkeys(domains))[:8]}
        text, output = self._parse(
            "web_search", prompts.DIAGNOSE if technical else prompts.SEARCH, query,
            tools=[search_tool], tool_choice="required", max_tool_calls=4,
            include=[SEARCH_SOURCES],
        )
        # Screen the entire turn first. Even a failed action can reference a
        # blocked source, in which case the query must not reach a backup.
        cited, consulted = checked_citations(text, output)
        actions = [item for item in output if item.get("type") == "web_search_call"]
        completed = [item for item in actions if item.get("status") == "completed"]
        if len(completed) < len(actions):
            # An attempted URL can belong to a failed open_page. Keep only
            # independent leads from completed actions, never the mixed summary.
            event.update(completed_actions=len(completed), incomplete_actions=len(actions) - len(completed))
            _, leads = checked_citations("", completed)
            return ("Partial search. Open a returned source directly." if leads
                    else "Search incomplete. Try a direct source."), leads[:10]
        self._citation_titles = {
            note["url"]: note["title"] for item in output if item.get("type") == "message"
            for part in item["content"] for note in part.get("annotations") or []
            if note.get("type") == "url_citation" and note.get("title")
        }
        # Never treat a link the search engine visited as a citation for a claim.
        if not cited:
            text = "No explicit citations. Any listed links were only consulted.\n" + text
        # Bound uncited leads while keeping every explicit citation.
        return text, cited or consulted[:10]

    def transcriber(self):
        """Include the selected speech model in the transcript's cache key."""
        model = self.overrides.get("transcription", "gpt-4o-mini-transcribe")

        def transcribe(data, filename):
            return transcription(self._client(role="transcription"), model, (filename, data))

        transcribe.model_name = model
        return transcribe
