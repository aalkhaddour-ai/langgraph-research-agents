"""Offline checks for exporting public observations to a mock Langfuse project."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from scripts import langfuse_trials as lf


class GenerationMetadataTests(unittest.TestCase):
    def generation(self, usage):
        event = dict(kind="llm", name="director", started_at="2026-03-01T10:00:00Z",
                     duration_ms=70, status=200, input={}, output={}, usage=usage)
        row = dict(model="gpt-5.4-mini", agent="llm", mode="on", error="")
        _, child = lf.spans(dict(name="model-roles", commit="abc"), "sample/gpt-llm-on/01",
                            {"question": "Compare"}, row, [event])
        return {a["key"]: a["value"].get("stringValue") for a in child["attributes"]}

    def test_receipt_identifies_generation_and_configured_model_stays_on_trace(self):
        from gaia_agent.tracing.expenses import receipt

        usage = receipt("gpt-5.6-terra-2026-03-01", dict(input_tokens=3000, output_tokens=600))
        attrs = self.generation(usage)
        self.assertEqual(attrs["langfuse.trace.metadata.model"], "gpt-5.4-mini")
        self.assertEqual(attrs["langfuse.observation.model.name"], "gpt-5.6-terra")
        self.assertEqual(json.loads(attrs["langfuse.observation.cost_details"]), {"total": .0132})

    def test_legacy_and_invalid_receipts_retain_the_trial_label_and_hide_unsupported_values(self):
        for usage in ({}, None, {"model": "unpriced"}, {"model": "hidden-label"},
                      {"model": ["hidden-label"]}, {"provider": "custom", "model": "gpt-5.6-terra"},
                      {"input_tokens": "hidden-", "output_tokens": "label", "estimated_usd": "hidden-cost"}):
            with self.subTest(usage=usage):
                attrs = self.generation(usage)
                self.assertEqual(attrs["langfuse.observation.model.name"], "gpt-5.4-mini")
                self.assertNotIn("hidden-", str(attrs))


class LangfuseTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.folder = self.root / "example"
        self.key = "example/gpt-llm-on/00"
        self.meta = dict(name="test-123", models={"example": "test-model"}, commit="123",
                         started_at="2026-01-02T03:04:05Z")
        self.task = dict(task_id="test", question="What was observed?")
        self.row = dict(index=0, task_id="test", answer="42", model="test-model", agent="llm",
                        calls=1, max_calls=50, calls_by_role={"reader": 1},
                        mode="on", cache_cleared=True, error="", reference="hidden-label")
        self.events = [
            dict(kind="tool", name="read", started_at=self.meta["started_at"], duration_ms=1200,
                 input={"file": "f1"}, output={"text": "Result"}, status=200),
            dict(kind="llm", name="reader", started_at="2026-01-02T03:04:05.100Z", duration_ms=900,
                 input={"input": "Question", "headers": {"authorization": "hidden-key"}},
                 output={"output": [{"type": "reasoning", "encrypted_content": "hidden-reasoning",
                                     "summary": [{"type": "summary_text", "text": "Public summary"}]}]},
                 usage=dict(input_tokens=42, output_tokens=6, estimated_usd=0.01), status=200),
            dict(kind="tool", name="compute", started_at="2026-01-02T03:04:07Z", duration_ms=30,
                 input={"command": "run"}, output={"error": "failed"}, status=400),
        ]
        for path, obj in (
            (self.root / "experiment.json", self.meta),
            (self.folder / "inputs/questions.json", [self.task]),
            (self.folder / "attempts/gpt-llm-on/00.json", self.row),
            (self.folder / "traces/gpt-llm-on/00.json", self.events),
            (self.root / "matches.json", {self.key: False}),
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(obj))

    def mock(self, handler):
        return self.enterContext(httpx.Client(base_url="https://example.test/",
                                               transport=httpx.MockTransport(handler)))

    def test_scoped_project_and_safe_destination(self):
        settings = dict(LANGFUSE_PUBLIC_KEY="demo", LANGFUSE_SECRET_KEY="test")
        for host in ("http://example.test", "https://user@example.test", "https://a.test?key=foo"):
            with self.assertRaises(SystemExit):
                lf.client_for(dict(settings, LANGFUSE_HOST=host))
        with lf.client_for(dict(settings, LANGFUSE_BASE_URL="https://example.test/api/public")) as client:
            self.assertFalse(client.follow_redirects)
            self.assertEqual(str(client.base_url), "https://example.test/")
        with self.assertRaises(SystemExit):
            lf.project_id(self.mock(lambda r: httpx.Response(200, json={"data": []})))

    def test_one_export_with_nested_generations_and_delayed_scoring(self):
        requests = []
        def record(req):
            requests.append((req.url.path, json.loads(req.content)))
            return httpx.Response(200, json={})

        client = self.mock(record)
        with patch("builtins.print"):
            lf.export(client, "project", self.root)
            lf.export(client, "project", self.root, with_scores=True)
            lf.export(client, "project", self.root, with_scores=True)
        self.assertEqual([r[0] for r in requests], ["/api/public/otel/v1/traces", "/api/public/scores"])
        self.assertNotIn("hidden-", str(requests))
        self.assertIn("Public summary", str(requests))
        root, tool, model, failed = requests[0][1]["resourceSpans"][0]["scopeSpans"][0]["spans"]
        report = next(a["value"]["stringValue"] for a in root["attributes"]
                      if a["key"] == "langfuse.observation.output")
        self.assertEqual(json.loads(report)["calls_by_role"], {"reader": 1})
        self.assertEqual(json.loads(report)["max_calls"], 50)
        self.assertEqual(model["parentSpanId"], tool["spanId"])
        self.assertEqual(failed["parentSpanId"], root["spanId"])
        self.assertEqual(failed["status"]["code"], 2)
        attrs = {a["key"]: a["value"].get("stringValue") for a in model["attributes"]}
        self.assertEqual(json.loads(attrs["langfuse.observation.usage_details"])["total"], 48)
        self.assertEqual(attrs["langfuse.session.id"], self.meta["name"])
        self.assertEqual(requests[1][1][0]["value"], 0)
        self.assertEqual(requests[1][1][0]["traceId"], root["traceId"])
        self.assertEqual(root["traceId"], lf.identifier(self.meta["name"] + "/" + self.key))

    @patch.object(lf, "sleep")
    def test_retry_uses_the_same_span_ids_and_leaves_partial_export_pending(self, sleep):
        sent = []
        def busy(req):
            sent.append(req.content)
            if len(sent) == 1:
                return httpx.Response(429, headers={"Retry-After": "9"})
            return httpx.Response(200, json={"partialSuccess": {"rejectedSpans": 1}})
        with self.assertRaises(SystemExit):
            lf.export(self.mock(busy), "project", self.root)
        self.assertEqual(sent[0], sent[1])
        sleep.assert_called_once_with(9)
        self.assertFalse((self.root / "langfuse.json").exists())

    def test_remote_verification_reads_cursor_and_all_spans(self):
        trace = lf.identifier(self.meta["name"] + "/" + self.key)
        rows = [dict(id=lf.identifier(f"{trace}/{i}", 16), traceId=trace, type=kind, public=False,
                     input={"x": 1}, output={"y": 2}) for i, kind in enumerate(("AGENT", "TOOL", "GENERATION", "TOOL"))]
        def page(req):
            q = req.url.params
            if req.url.path.endswith("/v3/scores"):
                return httpx.Response(200, json=dict(data=[dict(id=q["id"], value=False,
                                                                subject=dict(id=trace))], meta={}))
            if "isRootObservation" in q:
                return httpx.Response(200, json=dict(data=rows[:1], meta={}))
            if "cursor" not in q:
                return httpx.Response(200, json=dict(data=[], meta=dict(cursor="next")))
            return httpx.Response(200, json=dict(data=rows, meta={}))
        lf.save(self.root / "langfuse.json", {self.key: "https://example.test/traces/" + trace})
        lf.save(self.root / "langfuse-scores.json", {self.key: False})
        with patch("builtins.print"):
            lf.verify(self.mock(page), self.root)
            rows.pop()
            with self.assertRaises(SystemExit):
                lf.verify(self.mock(page), self.root)

    def test_partial_score_acceptance_is_not_complete_or_retried(self):
        tracking = self.root / "langfuse-scores.json"
        def partial(req):
            self.assertEqual(len(json.loads(req.content)), 2)
            return httpx.Response(207, json={"accepted": 1, "rejected": 1})
        with self.assertRaises(SystemExit):
            lf.send_scores(self.mock(partial), tracking, {"a":"a", "b":"b", "c":"c"}, {},
                           {"a":True, "b":False, "c":None})
        self.assertFalse(tracking.exists())

    def test_rejects_mismatched_task_or_linked_trace_before_sending(self):
        client = self.mock(lambda r: self.fail("Unexpected upload"))
        path = self.folder / "attempts/gpt-llm-on/00.json"
        path.write_text(json.dumps(dict(self.row, task_id="another")))
        with self.assertRaises(ValueError):
            lf.export(client, "project", self.root)
        path.write_text(json.dumps(self.row))
        path = self.folder / "traces/gpt-llm-on/00.json"
        path.rename(self.root / "external.json")
        path.symlink_to(self.root / "external.json")
        with self.assertRaises(ValueError):
            lf.export(client, "project", self.root)
