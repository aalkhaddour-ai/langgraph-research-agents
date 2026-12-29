"""Inspect the notebook's OpenAI Responses exchanges without changing the model inputs."""

import json
import re
import sys
from html import escape

import httpx
from openai import DefaultHttpxClient

from .roles import request_role

# Only display the fields used for inference. Headers and account metadata stay out.
REQUEST_FIELDS = {
    "model", "instructions", "input", "tools", "tool_choice", "parallel_tool_calls",
    "max_tool_calls", "max_output_tokens", "reasoning", "text", "store", "stream",
    "temperature", "top_p", "include", "truncation", "previous_response_id",
}
RESPONSE_FIELDS = REQUEST_FIELDS | {
    "id", "object", "status", "created_at", "completed_at", "output",
    "usage", "incomplete_details", "service_tier", "background", "top_logprobs",
}
PRIVATE_FIELDS = {
    "encrypted_content", "image_url", "file_data", "audio", "metadata", "headers",
    "api_key", "authorization", "password", "token", "access_token", "cookie",
}


def _public(value):
    """Copy JSON for display. Keep only the public summary of a reasoning item."""
    if isinstance(value, list):
        return [_public(item) for item in value]
    if isinstance(value, str):
        return re.sub(r"(?i)\b(?:sk-|hf_|Bearer +)[A-Za-z0-9._-]+", "[redacted]", value)
    if not isinstance(value, dict):
        return value

    if value.get("type") == "reasoning":
        return {
            "type": "reasoning",
            "summary": [
                {"type": "summary_text", "text": _public(item.get("text", ""))}
                for item in value.get("summary") or []
                if isinstance(item, dict) and item.get("type") == "summary_text"
            ],
        }
    if value.get("type") == "reasoning_text":
        return {"type": "reasoning_text", "text": "[omitted]"}
    return {
        key: "[omitted]" if key.lower() in PRIVATE_FIELDS else _public(item)
        for key, item in value.items()
    }


def _details(label: str, text: str) -> None:
    """Keep long pages available in the notebook without filling the whole screen."""
    if "ipykernel" not in sys.modules:
        print(text, flush=True)
        return
    from IPython.display import display

    # Page text is untrusted. Render even HTML-like snippets as plain characters.
    expanded = " open" if len(text) <= 5000 else ""
    html = (
        f"<details{expanded}><summary>{escape(label)}</summary>"
        f'<pre style="white-space:pre-wrap">{escape(text)}</pre></details>'
    )
    display({"text/plain": text, "text/html": html}, raw=True)


def _show(side: str, number: int, view: dict) -> None:
    """Keep multiline prompts and replies readable above the complete public JSON."""
    print(f"\n━━ LLM {side} {number} ━━")
    if side == "request" and view.get("instructions"):
        print("Instructions →", view["instructions"])
    for item in view.get("input" if side == "request" else "output") or []:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
            continue
        content = item.get("content")
        if isinstance(content, str):
            print(item["role"].capitalize(), "→", content)
        else:
            for block in content or []:
                if isinstance(block, dict) and block.get("type") in ("input_text", "output_text"):
                    text = block.get("text", "")
                    if block["type"] == "input_text" and len(text) > 5000:
                        _details(f"User → Full input ({len(text):,} characters)", text)
                    else:
                        print(item["role"].capitalize(), "→", text)

    # A separate, collapsible output keeps long JSON readable in Jupyter and VS Code.
    formatted = json.dumps(view, indent=2, ensure_ascii=False)
    _details(f"{side.capitalize()} {number} JSON", formatted)


class LLMLog:
    """One log per notebook run. Each HTTP attempt gets a separate numbered entry."""

    def __init__(self, enabled: bool = True):
        self.calls: list[dict] = []
        self.usage: list[dict] = []  # Token counts and optional public summaries.
        self.search_events: list[dict] = []  # Provider, HTTP status, outcome and accepted link count.
        self.investigation: dict | None = None  # LLM or Code run state, independent of HTTP logging.
        self.hooks = {"request": [self._request], "response": [self._response]} if enabled else {}

    def http_client(self) -> DefaultHttpxClient:
        """Attach hooks only to this run's synchronous OpenAI client."""
        return DefaultHttpxClient(event_hooks=self.hooks)

    def show_usage(self, *, summaries: bool = False) -> None:
        """Inspect LLM and Code agent calls without replaying prompts or making requests."""
        for event in self.search_events:
            print(f"Search → {event['provider']} · HTTP {event['status'] or 'unknown'} · "
                  f"{event['outcome']} · {event['kept']} links")
        if not self.usage:
            print("No Responses usage recorded.")
            return
        print(" #  Role                  Input   Cached   Output    Limit   Reasoning   Status")
        for i, row in enumerate(self.usage, 1):
            status = row["incomplete_reason"] or row["status"]
            if "http_status" in row:
                status = f"HTTP {row['http_status']}" if row["http_status"] else "no HTTP response"
            if row.get("retry_wait_seconds"):
                status += f" · retry after {row['retry_wait_seconds']:.2f}s"
            if row.get("images"):
                status += f" · {row['model']} · {row['images']} images"
            role = request_role(row)
            print(f"{i:2}  {role:<19} {row['input_tokens']:>7,} {row['cached_tokens']:>8,}"
                  f" {row['output_tokens']:>8,} {row['max_output_tokens']:>8,}"
                  f" {row['reasoning_tokens']:>11,}   {status}")
            if summaries and row["summaries"]:
                _details(f"Public summary · {i} · {role}", "\n\n".join(row["summaries"]))

    def _record(self, side: str, body: dict, fields: set[str]) -> None:
        """Keep a readable copy so you can inspect a turn without calling the model again."""
        if not isinstance(body, dict):
            print(f"LLM {side} body unavailable.")
            return
        view = _public({k: v for k, v in body.items() if k in fields})
        self.calls[-1][side] = view
        _show(side, len(self.calls), view)

    def _request(self, request: httpx.Request) -> None:
        """Capture the serialized prompt and tool history just before sending."""
        if request.method != "POST" or not request.url.path.endswith("/responses"):
            return  # Skip multipart audio, file uploads and unrelated requests.
        self.calls.append({})
        try:
            body = json.loads(request.content)
        except (ValueError, httpx.RequestNotRead):
            print("LLM request body unavailable.")
            return
        self._record("request", body, REQUEST_FIELDS)

    def _response(self, response: httpx.Response) -> None:
        """Read a non-streaming response once. HTTPX caches it for the SDK parser."""
        request = response.request
        if request.method != "POST" or not request.url.path.endswith("/responses"):
            return
        if not response.is_success or "application/json" not in response.headers.get("content-type", ""):
            # Raw API errors can echo credentials or other sensitive request details.
            self._record("response", {"status": f"HTTP {response.status_code}"}, RESPONSE_FIELDS)
            return
        response.read()
        try:
            body = response.json()
        except ValueError:
            print("LLM response body unavailable.")
            return
        self._record("response", body, RESPONSE_FIELDS)
