"""Trace only synthetic workers and the real SDK pointed at an in-memory transport."""

import json
import subprocess
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from openai import OpenAI
from pydantic import SecretStr

from gaia_agent.agents.answer_selection import Selection
from gaia_agent.benchmark.trial_models import GPT, Trial, TrialModels
from gaia_agent.memory import EvidenceStore
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.contracts import ResearchStep
from gaia_agent.tools.toolbox import Toolbox
from scripts.langfuse_trials import spans
from scripts.run_trials import launch
from scripts.trial_trace import TrialTrace, sanitize, save_trace


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))

    def test_controller_reader_and_nested_tool_keep_their_public_history(self):
        """The log sees the actual schema, checked tool input and response without media."""
        trial = Trial(self.home, "Find an entry", 0)
        seen = []

        def respond(request):
            seen.append(json.loads(request.content))
            messages = [
                dict(type="reasoning", summary=[dict(type="summary_text", text="Public check")],
                     encrypted_content="private", content=[dict(type="reasoning_text", text="hidden")]),
                dict(type="message", role="assistant", content=[
                    dict(type="output_text", text='{"answer":"42"}' if len(seen) == 1 else "value")]),
            ]
            return httpx.Response(200, json=dict(
                object="response", id="private-id", status="completed", model=GPT, output=messages,
                usage={"input_tokens": 15, "output_tokens": 4}, metadata={"private": "do not log"},
            ))

        http = httpx.Client(transport=httpx.MockTransport(respond), event_hooks={"response": [trial.meter]})
        trial.client = self.enterContext(OpenAI(api_key="private-header", http_client=http))
        model = TrialModels(trial, GPT, {}, True, 10, 30)
        trace = TrialTrace(trial)
        store = EvidenceStore(self.home / "store")
        file = store.put("input.txt", "a sample")
        tools = Toolbox(store, model, allow_code=False)
        step = ResearchStep(action="read_document", source=file.id, text="Value?", offset=0, video=None)
        with ExitStack() as stack:
            trace.bind(stack, http)
            self.assertEqual(model.structured("director", "Select", {"example": 1}, Selection).answer, "42")
            result = tools.run(step, WorkingMemory())
            self.assertEqual(result.text, "value")
            model.ask("analyze_image", "Value?", "", [("image/png", b"private-image")])
        events = trace.export(lambda text: text)
        self.assertEqual([e["name"] for e in events], ["director", "read_document", "read_document", "analyze_image"])
        self.assertEqual([e["kind"] for e in events], ["llm", "tool", "llm", "llm"])
        self.assertEqual(events[0]["input"]["text"], seen[0]["text"])
        self.assertEqual(events[0]["usage"]["input_tokens"], 15)
        self.assertEqual(events[1]["output"]["id"], result.id)
        self.assertTrue(all(e["status"] == 200 and e["duration_ms"] >= 0 for e in events))
        self.assertIn("image_url", str(seen[-1]))
        self.assertIn("Public check", str(events))
        for hidden in ["private", "image_url", "data:image", "hidden", "do not log", "encrypted_content"]:
            self.assertNotIn(hidden, str(events))

    def test_current_graph_excerpts_match_registered_nodes(self):
        from scripts.walkthrough import excerpts, graphs
        source = dict(excerpts())
        for name, graph in graphs().items():
            if graph["origin"] != "compiled":
                continue
            for node in graph["nodes"]:
                if not node.startswith("__"):
                    key = name.split("-")[0] + "." + node
                    self.assertTrue(source.get(key) or source.get(node), (name, node))

    def test_python_runner_traced_through_registered_method(self):
        from types import SimpleNamespace
        from gaia_agent.agents.code.controller import CodeAgentController

        def execute(controller, state):
            controller.executions.append({"step": 1, "result": {"answer": "4"}})
            return {"outcome": "audit"}

        trace = TrialTrace(Trial(self.home, "Find the total", 0))
        controller = SimpleNamespace(executions=[])
        program = SimpleNamespace(model_dump=lambda: {"code": "fixture"})
        with patch.object(CodeAgentController, "python_runner", execute), ExitStack() as stack:
            trace.bind(stack, stack.enter_context(httpx.Client()))
            result = CodeAgentController.python_runner(controller, {"program": program})
        self.assertEqual(result["outcome"], "audit")
        event, = trace.export(lambda text: text)
        self.assertEqual(event["name"], "execute_python")
        self.assertEqual(event["output"]["result"]["answer"], "4")

    def test_rejection_and_disconnection_do_not_reveal_responses(self):
        trial = Trial(self.home, "Q", 0)
        TrialModels(trial, GPT, {}, False, 10, 30).usage.append({"role": "planner"})
        trace = TrialTrace(trial)
        request = httpx.Request("POST", "https://api.openai.com/v1/responses", json={"input": "fixture"})
        trace.request(request)
        rejection = httpx.Response(400, request=request, json={"error": "private", "output": ["secret"]})
        trial.meter(rejection)
        trace.response(rejection)
        trace.request(request)
        events = trace.export(lambda text: text)
        self.assertEqual([e["status"] for e in events], [400, 0])
        self.assertEqual([e["name"] for e in events], ["planner", "planner"])
        self.assertNotIn("private", str(events))
        self.assertNotIn("secret", str(events))

    def test_intermediate_and_final_decisions_share_a_legacy_request_name_only(self):
        trial = Trial(self.home, "Choose", 0)
        models = TrialModels(trial, GPT, {}, False, 10, 30)
        trace = TrialTrace(trial)
        request = httpx.Request("POST", "https://api.openai.com/v1/responses", json={"input": "fixture"})
        for role in ("director", "final_decision"):
            models.usage.append({"role": "assistant", "model_role": role})
            trace.request(request)
        self.assertEqual([event["name"] for event in trace.export(str)], ["director", "final_decision"])

    def test_completed_research_stages_enclose_readers_and_redact_findings(self):
        trial = Trial(self.home, "Find an entry", 0)
        models = TrialModels(trial, GPT, {}, False, 10, 30)
        trace = TrialTrace(trial)
        start = "2026-03-16T13:02:54Z"
        selected = [{"url": "https://example.test/a?token=hidden", "rank": 2}]
        trace.events.append(dict(kind="tool", name="web_search", input={"text": "find an entry"},
                                 output={}, started_at=start, duration_ms=700, status=200))
        with ExitStack() as stack:
            trace.bind(stack, stack.enter_context(httpx.Client()))
            models.research_event("search_batch", {"api_key": "hidden"}, {"hits": selected}, start, 100, 200)
            # The reader returns before its enclosing research stage reports completion.
            trace.events.append(dict(kind="llm", name="research_reader", input={}, output={}, status=200,
                                     started_at="2026-03-16T13:02:54.300Z", duration_ms=200))
            models.research_event("read_sources", {"selected": selected}, {"error": {"code": "unavailable"}},
                                  "2026-03-16T13:02:54.200Z", 400, 503)
            selected.clear()
        events = trace.export(lambda text: text)
        self.assertEqual([e["name"] for e in events], [
            "web_search", "research.search_batch", "research.read_sources", "research_reader",
        ])
        self.assertNotIn("hidden", str(events))
        self.assertEqual(events[1]["output"]["hits"][0]["rank"], 2)
        self.assertEqual(events[2]["status"], 503)
        self.assertEqual(events[2]["duration_ms"], 400)
        root, search, batch, read, generation = spans(
            {"name": "sample", "commit": "abc"}, "example/gpt-llm-off/00", {"question": trial.question},
            {"model": GPT, "agent": "llm", "mode": "off", "error": ""}, events)
        self.assertEqual(search["parentSpanId"], root["spanId"])
        self.assertEqual(batch["parentSpanId"], search["spanId"])
        self.assertEqual(read["parentSpanId"], search["spanId"])
        self.assertEqual(generation["parentSpanId"], read["spanId"])

    def test_nested_text_and_keys_are_redacted(self):
        obj = {"headers": {"test": "hidden"}, "input": json.dumps({"password": "hidden", "api_key": "hidden"}),
               "text": "data:audio/mpeg;base64,hidden custom-token",
               "url": "https://example.org/a?X-Amz-Signature=hidden&other=hidden"}
        public = sanitize(obj, lambda text: text.replace("custom-token", "[redacted]"))
        self.assertNotIn("hidden", str(public))
        self.assertNotIn("custom-token", str(public))
        self.assertIn("https://example.org/a", str(public))

    def test_launcher_writes_a_private_sidecar_outside_the_prediction(self):
        trace = [{"kind": "tool", "name": "read_document"}]
        row = dict(error="", trace_io=trace, slots_erased=True, calls=1, seconds=0.1)
        with patch("scripts.run_trials.subprocess.run", return_value=subprocess.CompletedProcess(
                [], 0, stdout=json.dumps(row))) as child, patch("builtins.print"):
            launch(self.home, "gpt", 12, 1, SecretStr("fake"), trace_io=True, answer_mode="review")
        self.assertIn("--trace-io", child.call_args.args[0])
        self.assertEqual(child.call_args.args[0][-2:], ["--answer-mode", "review"])
        path = self.home / "traces/gpt-llm-on/12.json"
        self.assertEqual(json.loads(path.read_text()), trace)
        self.assertEqual(path.stat().st_mode & 0o077, 0)
        attempt = json.loads((self.home / "attempts/gpt-llm-on/12.json").read_text())
        self.assertTrue(attempt["cache_cleared"])
        self.assertNotIn("trace_io", attempt)

    def test_trace_directory_must_be_local(self):
        (self.home / "traces").symlink_to(self.home, target_is_directory=True)
        with self.assertRaises(ValueError):
            save_trace(self.home, "gpt-llm-on", 1, [])


if __name__ == "__main__":
    unittest.main()
