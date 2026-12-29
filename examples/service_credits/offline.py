"""Scripted model turns for two fictional incidents-and-credits walkthroughs.

The SDK sends every request to an in-process handler. Only model replies are
scripted. LangGraph, the file reader, Python execution and replay run normally.
These examples teach routing and inspection. They do not measure model quality.
"""

import json

import httpx
from openai import OpenAI


def _client(*turns):
    """Match each request to the next prepared response. Never fall back to a live model."""
    replies = iter(turns)

    def respond(request):
        body = json.loads(request.content)
        actual = body.get("text", {}).get("format", {}).get("name")
        expected, reply = next(replies, (None, None))
        if not expected or actual != expected:
            raise ValueError(f"Unexpected model request {actual!r}, expected {expected!r}.")
        if callable(reply):
            reply = reply(json.loads(body["input"]))
        content = [dict(type="output_text", text=json.dumps(reply), annotations=[])]
        message = dict(type="message", role="assistant", id="msg_demo", content=content)
        return httpx.Response(200, json=dict(
            object="response", id="resp_demo", status="completed", model="demo", output=[message],
        ))

    return OpenAI(api_key="offline-demo", base_url="https://example.invalid/v1",
                  http_client=httpx.Client(transport=httpx.MockTransport(respond), trust_env=False))


def _plan(goal, criterion):
    """Simulate a current planner response without prescribing a tool."""
    understanding = dict(goal=goal, givens=[], constraints=["Apply the supplied agreement"], open_questions=[])
    target = dict(id="credit", target=goal, depends_on=[], success_criteria=criterion)
    plan = dict(understanding=understanding, output_contract=dict(kind="text"), subgoals=[target])
    return dict(outcome=dict(kind="plan_ready", plan=plan, reason="", correction=None))


def _approval(state):
    """Illustrate an approving evaluator. The notebooks check the outcome separately."""
    ids = [row["id"] for row in state["evidence"]]
    return dict(sufficient=True, supporting_evidence=ids, confidence="high",
                derived_answer=state["candidate"], support="Applied the agreement's response rules.",
                concerns=[], gaps="", contradictions="")


def incident_client(file_id):
    """Read the actual agreement. The proposed interpretation is prewritten."""
    plan = _plan("Check the response deadline and the billing month.",
                 "Compare the first human reply with the deadline and cite the billing rule.")
    read = dict(step=dict(action="read_file", source=file_id, offset=0))
    proposal = "March earns a credit. The first human reply took 19 minutes, over 15 (clauses 1–3)."
    finish = dict(step=dict(action="finish", text=proposal))
    return _client(("Plan", plan), ("Lookup", read), ("Action", finish), ("Assessment", _approval))


def audit_client(source):
    """Supply the program as a code writer reply. The result comes from the CSV in Docker."""
    goal = "Audit each incident, then apply the monthly cap."
    plan = _plan(goal, "Check all rows including duplicates and show both totals.")
    program = dict(objective=goal, packages=[], code=source)

    def propose(state):
        # The demonstration accepts the reported result of the audited program.
        return dict(step=dict(action="evaluate", text=state["last_operation"]["result"]))

    return _client(("Plan", plan), ("Program", program),
                   ("ExecutionAudit", dict(blocker="none", detail="")),
                   ("Research", propose), ("Assessment", _approval))
