"""Private, opt-in trial diagnostics. No network calls, telemetry client or benchmark labels.

One disposable GPT worker runs at a time in this process. Hook the serialized
Responses exchanges and actual tool boundaries without changing model inputs.
Only the parent writes the redacted trace, separately from the prediction.
"""

import json
import re
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from unittest.mock import patch

from gaia_agent.tracing.llm_io import PRIVATE_FIELDS, REQUEST_FIELDS, _public
from gaia_agent.tracing.roles import request_role

_OMIT = PRIVATE_FIELDS | {"secret", "secret_key", "public_key", "reasoning_content", "private_key",
                          "reasoning_text", "input_audio", "file_bytes", "credentials", "refresh_token"}
_DATA = re.compile(r"(?i)data:[^\s,\"']{0,180},[^\s\"']+")
_SECRETS = re.compile(r"(?i)\b(?:pk-lf-|sk-|hf_|Bearer +|Basic +)[A-Za-z0-9._+/=-]{8,}")
_SIGNED = re.compile(r"""(?i)(https?://[^\s"'?<>]+)\?(?=[^\s"'<>]*(?:sig(?:nature)?|key|token|credential|auth|policy|expires)=)[^\s"'<>]+""")
_PRIVATE_KEY = re.compile(r"-----BEGIN [^-]*PRIVATE KEY-----.*?-----END [^-]*PRIVATE KEY-----", re.S)
_RESPONSE = {"model", "status", "usage", "output", "incomplete_details"}


def sanitize(value, clean=lambda s: s):
    """Remove opaque data, credentials and private reasoning, including in JSON strings."""
    def scrub(item):
        if isinstance(item, dict):
            return {scrub(k): scrub(v) for k, v in item.items() if k.lower() not in _OMIT}
        if isinstance(item, (list, tuple)):
            return [scrub(v) for v in item]
        if not isinstance(item, str):
            return item if isinstance(item, (int, float, bool, type(None))) else "[omitted]"
        if item.lstrip().startswith(("{", "[")):
            try:
                inner = json.loads(item)
            except ValueError:
                pass
            else:
                return json.dumps(scrub(_public(inner)), ensure_ascii=False, separators=(",", ":"))
        text = _DATA.sub("[media omitted]", _PRIVATE_KEY.sub("[redacted]", clean(item)))
        text = _SIGNED.sub(r"\1?[redacted]", text)
        return _SECRETS.sub("[redacted]", text)
    return scrub(_public(value))


def save_trace(root: Path, label: str, index: int, events: list):
    """Write privately and atomically so a live report never sees half a trace."""
    folder = root / "traces" / label
    if folder.parent.is_symlink() or folder.is_symlink():
        raise ValueError("Refusing a linked trace directory.")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=folder, encoding="utf-8", delete=False) as stream:
        json.dump(events, stream, ensure_ascii=False, separators=(",", ":"))
    Path(stream.name).replace(folder / f"{index:02}.json")


class TrialTrace:
    """One chronological event list. Nested reader requests follow their parent tool."""

    def __init__(self, trial):
        self.trial = trial
        self.events = []
        self.pending = None

    def _start(self, kind, name, inputs):
        event = dict(kind=kind, name=name, input=inputs, started_at=datetime.now(timezone.utc).isoformat(),
                     duration_ms=0, output={}, status=0, usage={})
        self.events.append(event)
        return event, monotonic()

    @staticmethod
    def _stop(start, status, output):
        event, then = start
        event.update(status=status, output=output, duration_ms=round((monotonic() - then) * 1000))

    def _disconnect(self):
        if self.pending:
            self._stop(self.pending, 0, {"status": "No HTTP response"})
            self.pending = None

    def request(self, request):
        """Read only Responses JSON, never HTTP headers, file uploads or other endpoints."""
        if request.method != "POST" or not request.url.path.endswith("/responses"):
            return
        self._disconnect()
        try:
            body = json.loads(request.content)
            inputs = {k: v for k, v in body.items() if k in REQUEST_FIELDS}
        except (ValueError, RuntimeError, AttributeError):
            inputs = {}
        usage = self.trial.models.usage
        role = request_role(usage[-1]) if usage else "model"
        self.pending = self._start("llm", role, inputs)

    def response(self, response):
        """Run after Trial.meter. The body is cached and usage is already priced."""
        if not self.pending or not response.request.url.path.endswith("/responses"):
            return
        out = {"status": f"HTTP {response.status_code}"}
        if response.is_success:
            try:
                body = response.json()
                out = {k: v for k, v in body.items() if k in _RESPONSE}
                out["output"] = [part for part in body.get("output") or [] if isinstance(part, dict)
                                 and part.get("type") in ("message", "reasoning")]
            except (ValueError, TypeError, AttributeError):
                out = {"status": "Invalid response"}
        self.pending[0]["usage"] = dict(self.trial.receipts[-1])
        self._stop(self.pending, response.status_code, out)
        self.pending = None

    @contextmanager
    def _tool(self, name, inputs):
        start = self._start("tool", name, inputs)
        output = {}
        try:
            yield output
        except Exception as exc:
            self._stop(start, 400, {"error": type(exc).__name__})
            raise
        else:
            self._stop(start, 400 if output.get("error") or output.get("failed") or output.get("status") == "revision_required" else 200, output)

    def bind(self, stack, transport):
        """Observe only this worker's synchronous model client and tool boundaries."""
        from gaia_agent.agents.code.controller import CodeAgentController
        from gaia_agent.benchmark.trial_models import TrialModels
        from gaia_agent.tools.toolbox import Toolbox

        transport.event_hooks["request"].append(self.request)
        transport.event_hooks["response"].append(self.response)
        run, execute, report = Toolbox.run, CodeAgentController.python_runner, TrialModels.research_event

        def tool(box, action, memory):
            inputs = action.model_dump(exclude_none=True)
            with self._tool(action.action, inputs.get("step", inputs)) as output:
                item = run(box, action, memory)
                output.update(id=item.id, text=item.text, files=list(item.files), urls=list(item.urls),
                              failed=item.failed, error=item.error, event_id=item.event_id,
                              observation_ids=list(item.observation_ids))
                return item

        def program(controller, state):
            with self._tool("execute_python", state["program"].model_dump()) as output:
                result = execute(controller, state)
                output.update(controller.executions[-1])
                return result

        def research_event(model, name, inputs, output, started_at, duration_ms, status):
            """Snapshot the finished stage before a later round updates its candidate list."""
            if model.client is self.trial:
                self.events.append(dict(kind="tool", name=f"research.{name}", input=deepcopy(inputs),
                                        output=deepcopy(output), started_at=started_at,
                                        duration_ms=duration_ms, status=status, usage={}))
            return report(model, name, inputs, output, started_at, duration_ms, status)

        stack.enter_context(patch.object(Toolbox, "run", tool))
        stack.enter_context(patch.object(CodeAgentController, "python_runner", program))
        stack.enter_context(patch.object(TrialModels, "research_event", research_event))

    def export(self, clean):
        """Defer redaction until inference has finished so it cannot consume the task budget."""
        self._disconnect()
        # Research stages report on completion. Emit each enclosing tool before
        # its model calls so the dashboard and the Langfuse span tree agree.
        ordered = sorted(self.events, key=lambda e: (datetime.fromisoformat(e["started_at"]), -e["duration_ms"]))
        return sanitize(ordered, clean)
