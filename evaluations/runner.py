"""Call the public agents. Only the external model boundary is scripted."""

from dataclasses import replace
import hashlib
import json
from time import perf_counter
from types import SimpleNamespace

import httpx

from .scenarios import Case
from .stimulus import Checkpoint, FixtureError, Script, visual_reply


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def public_input(payload):
    """Record text and a fingerprint for each image, without credentials or raw pixels."""
    if isinstance(payload, str):
        return json.loads(payload)
    return [dict(role=message["role"], content=[
        dict(type="input_image", digest=digest(block["image_url"].encode()))
        if block["type"] == "input_image" else block
        for block in message["content"]]) for message in payload]


def message(data, phase):
    return dict(type="message", role="assistant", phase=phase, status="completed",
                content=[dict(type="output_text", text=json.dumps(data))])


class OfflineClient:
    """Minimal Responses client that never creates a provider connection.

    Return raw messages so the actual parser and validation paths still run.
    Pause at an outbound request when only the handoff is under examination.
    """

    def __init__(self, script):
        self.script = script
        self.responses = SimpleNamespace(with_raw_response=self)
        self.trace = []

    def with_options(self, *, max_retries, timeout):
        self.timeout = timeout
        return self

    def parse(self, *, text_format, instructions, **request):
        schema = text_format.__name__
        raw = request["input"]
        data = public_input(raw)
        choices = sorted(getattr(text_format, "variants", {}))
        turn = dict(schema=schema, instructions=instructions, input=data, allowed_actions=choices,
                    role=getattr(text_format, "caller_role", None))
        self.trace.append(turn)
        if len(self.trace) > 18:
            raise FixtureError("Unexpected call loop in scripted scenario.")
        case = self.script.case
        if choices:
            result = dict(step=self.script.action(data, set(choices)))
        elif schema == "Plan":
            result = self.script.plan()
        elif schema in {"Selection", "InterpretationSelection", "SynthesisSelection"}:
            result = self.script.select(data)
        elif schema == "Program":
            result = self.script.program()
        elif schema == "ExecutionAudit":
            blocked = self.script.drafts == 1 and case.strategy == "refused_program"
            result = dict(blocker="hardcoded_answer" if blocked else "none", conflict=None,
                          detail="Program ignored its inputs." if blocked else "")
        elif schema == "Assessment" and case.mode == "review":
            raise Checkpoint
        else:
            result = visual_reply(case, schema, raw if isinstance(raw, list) else data)
        # Reject malformed stimuli separately from any behavior of the agent.
        text_format.model_validate(result)
        messages = [message(result, "final_answer")]
        if choices and case.strategy == "commentary":
            alternate = dict(step=dict(result["step"], text="3 + 9"))
            text_format.model_validate(alternate)
            messages.insert(0, message(alternate, "commentary"))
        turn["output"] = messages
        turn["result"] = result
        return SimpleNamespace(http_response=httpx.Response(200, json=dict(status="completed", output=messages)))


def execute(case: Case, agent_name: str):
    """Use a fresh store, workflow, provider script and isolated workspace per attempt."""
    from gaia_agent import CodeAgent, LLMAgent
    from gaia_agent.benchmark.course import Task
    from gaia_agent.memory import ArtifactReference, EvidenceStore

    store = EvidenceStore()
    files = [store.put(name, content).id for name, content in case.files]
    # Do not pass raw source files or the scenario's signal sequence to the responder.
    public = replace(case, files=(), signals="video" if case.signals else "")
    client = OfflineClient(Script(public, files))
    cls = {"llm": LLMAgent, "code": CodeAgent}[agent_name]
    agent = cls(client=client, answer_mode=case.mode, search_provider="public",
                max_search_requests=0, max_calls=50, native_reasoning=False)
    # No scenario identifiers, category labels, assertions or oracle data go into the task.
    task = Task("offline", case.question, case.files[0][0] if case.files else "")
    started = perf_counter()
    try:
        prediction = agent(task, store=store, attachments=[ArtifactReference(f, required=True) for f in files])
    except Checkpoint:
        outcome = dict(stage="checkpoint", answer=None, metadata={})
    else:
        entries = agent.last_run["memory"].entries
        outcome = dict(stage="completed", answer=prediction.answer, metadata=prediction.metadata,
                       tools=[entry.tool for entry in entries], failed=[entry.tool for entry in entries if entry.failed])
    if agent.search_events:
        raise FixtureError("An offline case attempted search.")
    return dict(**outcome, calls=len(client.trace), elapsed_ms=round((perf_counter() - started) * 1000, 2),
                roles=[item["model_role"] for item in agent.usage], turns=client.trace)
