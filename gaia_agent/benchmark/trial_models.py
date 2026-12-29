"""Model adapters for matched trials. Both backends get the same task and tools.

The local servers have no Internet access requirements. We use private Unix
sockets, no saved conversation, prompt cache disabled and explicit slot erasure.
Trial isolation comes from the worker's private evidence store. The Responses
API receives store=False and we meter any provider-reported cached tokens.
"""

import fcntl
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path

import httpx
from openai.lib._pydantic import to_strict_json_schema

from ..models import BudgetExhausted, Models, image_count
from ..search_service import SearchService
from ..tools.failures import ToolFailure
from ..tracing import expenses
from .live_search import search

GPT = "gpt-5.4-mini"
GPT_MODELS = (GPT, "gpt-5.4-nano", "gpt-5.6-luna", "gpt-5.6-terra")
QWEN = "Qwen3-4B-Q4_K_M"
QWEN_VISION = "Qwen3-VL-2B"


def _contract(schema):
    """Supply the local model with the structure that hosted APIs already expose.

    llama.cpp enforces a grammar but does not show it to the model. The brief
    outline makes that format visible. Pydantic validates all returned data.
    """
    raw = to_strict_json_schema(schema)

    def brief(field):
        if "$ref" in field:
            return brief(raw["$defs"][field["$ref"].split("/")[-1]])
        if "const" in field:
            return str(field["const"])
        if "enum" in field:
            return "|".join(map(str, field["enum"]))
        if "anyOf" in field:
            return " or ".join(map(brief, field["anyOf"]))
        if "properties" in field:
            return "{" + ", ".join(key + ": " + brief(v) for key, v in field["properties"].items()) + "}"
        if "items" in field:
            return "[" + brief(field["items"]) + "]"
        return field.get("type", "value")

    return raw, brief(raw)


def _chat_content(payload):
    """Translate Responses reader blocks for the Qwen servers."""
    if isinstance(payload, str):
        return payload
    blocks = payload[0]["content"]
    if len(blocks) == 1 and blocks[0]["type"] == "input_text":
        return blocks[0]["text"]
    return [dict(type="text", text=b["text"]) if b["type"] == "input_text" else
            dict(type="image_url", image_url={"url": b["image_url"]}) for b in blocks]


class Trial:
    """One isolated task. No credential is sent to any local tool."""

    def __init__(self, root: Path, question: str, slot: int, client=None, *, brave_key=None, tavily_key=None, fallback=False):
        self.root, self.question, self.slot, self.client = root, question, slot, client
        self.brave_key = brave_key
        self.tavily_key = tavily_key
        self.fallback = fallback
        self.search_events = []
        self.searches = self.transcriptions = 0
        self.cleared = True
        self.models = None
        self.receipts = []
        self.images = 0

    def with_options(self, **options):
        """Keep the original Models budget and timeout logic for both transports."""
        return self.client.with_options(**options) if self.client else None

    @contextmanager
    def server(self, vision=False):
        """Reserve one slot. Erase it even on a timeout or malformed response."""
        name = "vision" if vision else "text"
        slot = 0 if vision else self.slot
        base = self.root / "runtime"
        with (base / f"{name}-{slot}.lock").open("a") as mutex:
            fcntl.flock(mutex, fcntl.LOCK_EX)
            transport = httpx.HTTPTransport(uds=str(base / (name + ".sock")))
            with httpx.Client(transport=transport, base_url="http://localhost", timeout=150) as http:
                try:
                    yield http, slot
                finally:
                    try:
                        response = http.post(f"/slots/{slot}?action=erase", json={})
                        response.raise_for_status()
                        if response.json()["id_slot"] != slot:
                            raise RuntimeError("Wrong slot erased.")
                    except Exception:
                        self.cleared = False
                        raise

    def meter(self, response):
        """Record actual provider usage per HTTP attempt, even on partial outputs."""
        try:
            response.read()
            data = response.json()
        except ValueError:
            data = {}
        official = response.request.url.host == expenses.OPENAI_HOST
        try:
            receipt = expenses.response_receipt(data, status=response.status_code, official=official)
            usage = data.get("usage") or {}
            reasoning = (usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
        except (AttributeError, TypeError):
            receipt = expenses.receipt("", {}, status=response.status_code, official=official)
            reasoning, data = None, {}
        receipt["reasoning_tokens"] = reasoning if type(reasoning) is int and reasoning >= 0 else None
        if self.models and self.models.usage and (allocation := self.models.usage[-1].get("evidence_context")):
            receipt["evidence_context"] = allocation
        if self.images:
            # Models records the requested limit before sending each attempt.
            # Include every response, even if the SDK later rejects its JSON.
            receipt.update(images=self.images, max_output_tokens=self.models.usage[-1]["max_output_tokens"],
                           truncated=(data.get("incomplete_details") or {}).get("reason") == "max_output_tokens")
        self.receipts.append(receipt)

    def record_local(self, usage, *, thinking, reply, limit, truncated, evidence_context=None):
        """Completion totals include thinking. Never store or print reasoning text."""
        details = usage.get("completion_tokens_details") or {}
        reasoning = details.get("reasoning_tokens")
        if not thinking:
            reasoning = 0
        row = dict(provider="local", model=QWEN_VISION if self.images else QWEN,
                   input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"],
                   cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                   reasoning_tokens=reasoning, thinking_used=bool(reply.get("reasoning_content")),
                   estimated_usd=0.0, status=200)
        if self.images:
            row.update(images=self.images, max_output_tokens=limit, truncated=truncated)
        if evidence_context is not None:
            row["evidence_context"] = evidence_context
        self.receipts.append(row)
        expenses.append(row)


class TrialSearchService(SearchService):
    """Use only the trial's authorized index credentials across every model transport."""

    def __init__(self, models):
        super().__init__(models, fallback=models.client.fallback, matched=True)
        self.trial = models.client

    def _options(self):
        return dict(question=self.trial.question, brave_key=self.trial.brave_key,
                    tavily_key=self.trial.tavily_key, events=self.trial.search_events, fallback=self.fallback)

    def _search(self, query, *, technical=False):
        self.trial.searches += 1
        return search(query, technical=technical, **self._options())

    def _batch(self, queries):
        from .live_search import search_batch

        self.trial.searches += len(queries)
        return search_batch(queries, models=self.models, **self._options())


class TrialModels(Models):
    """Use an injected trial transport with the run's physical-request budget."""

    def __init__(self, client, *args, **kwargs):
        super().__init__(client, *args, **kwargs)
        self.search_events = client.search_events
        self.search_service = TrialSearchService(self)
        client.models = self

    def transcriber(self):
        def transcribe(data, filename):
            self._client(role="transcription")
            self.client.transcriptions += 1
            base = self.client.root / "speech"
            try:
                result = subprocess.run([base / "venv/bin/python", "-I", "-B", base / "transcribe.py"],
                                        input=data, capture_output=True, timeout=100, check=True,
                                        env={"LANG": "C.UTF-8", "PATH": "/usr/bin:/bin"})
                return result.stdout.decode()
            except (OSError, ValueError, subprocess.SubprocessError):
                raise ToolFailure("audio_failed", "Local speech transcription unavailable.") from None
        transcribe.model_name = "whisper-base.en"
        return transcribe

    def _parse(self, role, instructions, payload, schema=None, *, final=False, **tools):
        """Use the same task instructions and validated schema for both backends."""
        trial = self.client
        if schema and trial.client is None:
            if role == "frame_alignment":
                # Dynamic class names belong in user data, never in the instructions.
                raw = to_strict_json_schema(schema)
                outline = "Object with one exact group name per descriptor key."
            else:
                raw, outline = _contract(schema)
            instructions += "\nReturn compact JSON. Use null for unused nullable fields. Schema " + outline
        # A trial has one synchronous request in flight. Classify requests by
        # pixels present, including document pages, storyboards and retries.
        trial.images = image_count(payload)
        if trial.client is not None:
            return super()._parse(role, instructions, payload, schema, final=final, **tools)
        if self.default != QWEN:
            raise RuntimeError("GPT trials require an OpenAI client.")
        if self.role_options or self.overrides:
            raise ValueError("Local matched trials require fixed text, vision and transcription models.")
        content = _chat_content(payload)
        vision = bool(trial.images)
        thinking = not vision and self.reasoning["effort"] != "none"
        body = dict(messages=[dict(role="system", content=instructions), dict(role="user", content=content)],
                    temperature=0, seed=42, cache_prompt=False,
                    chat_template_kwargs={"enable_thinking": thinking})
        if schema:
            body["response_format"] = dict(type="json_schema", json_schema=dict(name=schema.__name__, schema=raw))
        for limit in ((8192,) if final else (4096, 8192)):
            self._client(final, role=role)
            with trial.server(vision) as (http, slot):
                result = http.post("/v1/chat/completions", json=dict(body, id_slot=slot, max_tokens=limit))
                if result.status_code != 200:
                    raise ToolFailure("model_error", f"Local inference failed ({result.status_code}).")
                data = result.json()
                choice = data["choices"][0]
                reply = choice["message"]
                trial.record_local(data["usage"], thinking=thinking, reply=reply, limit=limit,
                                   truncated=choice["finish_reason"] == "length",
                                   evidence_context=tools.get("evidence_context"))
                self.usage.append(dict(role=role, **trial.receipts[-1]))
            if choice["finish_reason"] == "length":
                self.retries.append(role)
                continue
            text = reply.get("content") or ""
            try:
                return schema.model_validate_json(text) if schema else (text.strip() or "NOT_FOUND", [])
            except ValueError:
                raise BudgetExhausted("Invalid local structured output.") from None
        raise BudgetExhausted("Local output limit.")
