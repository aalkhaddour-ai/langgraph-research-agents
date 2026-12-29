"""Use only synthetic snapshots. Building a report must never trigger a trial."""

import base64
import csv
import gzip
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.trace_report import _link, build, collect


class TraceReportTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.models = dict(luna="model-a", mini="model-b")
        self.write("experiment.json", dict(name="Synthetic", commit="a" * 40, models=self.models,
                                          cohort="Example", started_at="2026-03-16T13:02:54Z"))
        self.tasks = [dict(task_id="test", question="Question </script><script>alert(1)</script>?")]
        for key in self.models:
            self.write(f"{key}/inputs/questions.json", self.tasks)
        self.raw = dict(index=0, task_id="test", backend="gpt", agent="llm", mode="off",
                        answer="-3", error="", verified=True, model="model-a", input_tokens=12,
                        output_tokens=4, vision_input_tokens=20, vision_output_tokens=3,
                        cached_tokens=12, reasoning_tokens=1, reported_usd=.005, estimated_usd=.005)
        self.write("luna/attempts/gpt-llm-off/00.json", self.raw)

    def write(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    def score(self, **changes):
        row = dict(self.raw, answer="'-3", reference="'-3", exact_match=True,
                   priced_usd=.005, missing_usage=0)
        row.update(changes)
        with (self.root / "luna/details.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=row)
            writer.writeheader()
            writer.writerow(row)

    def test_partial_then_scored(self):
        url = "https://example.test/project/id/traces/synthetic"
        self.write("langfuse.json", {"luna/gpt-llm-off/00": url})
        question = collect(self.root)["questions"][0]
        self.assertNotIn("reference", question)
        run, *remaining = question["runs"]
        self.assertEqual(remaining, [None] * 7)
        self.assertEqual(run["link"], url)
        self.assertEqual(run["tokens"], 39)
        self.assertNotIn("match", run)
        self.score()
        question = collect(self.root)["questions"][0]
        self.assertEqual(question["reference"], "-3")
        self.assertIs(question["runs"][0]["match"], True)

    def test_private_export_and_safe_rendering(self):
        messages = [{"type": "reasoning", "content": "HIDDEN",
                     "summary": [{"type": "summary_text", "text": "public summary"}]}]
        self.write("luna/traces/gpt-llm-off/00.json", [
            {"kind": "llm", "input": {"instructions": "hello", "api_key": "SECRET",
                                       "input": "Bearer EXAMPLE1234"},
             "output": {"output": messages}, "usage": {"input_tokens": 2}},
            {"kind": "tool", "input": {"query": "example"}, "output": {"text": "hello"}},
        ])
        path = build(self.root)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        html = path.read_text(encoding="utf-8")
        self.assertNotIn("<script>alert", html)
        self.assertNotIn("innerHTML", html)
        self.assertIn("default-src 'none'", html)
        record = json.loads(re.search('id="data">([^<]+)</script>', html)[1])
        packed = record["questions"][0]["runs"][0]["packed"]
        private = gzip.decompress(base64.b64decode(packed)).decode()
        for secret in ("HIDDEN", "SECRET", "EXAMPLE1234"):
            self.assertNotIn(secret, private + html)
        self.assertIn("public summary", private)
        self.assertEqual([e["kind"] for e in json.loads(private)["events"]], ["llm", "tool"])

    def test_scored_outage_is_distinct_from_unscored_attempt(self):
        outage = dict(self.raw, error="ToolUnavailable", answer="", verified=False)
        self.write("luna/attempts/gpt-llm-off/00.json", outage)
        self.score(error="ToolUnavailable", answer="", exact_match="", reference="")
        question = collect(self.root)["questions"][0]
        self.assertNotIn("reference", question)
        self.assertIsNone(question["runs"][0]["match"])
        self.assertEqual(question["runs"][0]["cost"], .005)

    def test_dispute_is_only_a_display_annotation_on_a_scored_task(self):
        self.write("reference-disputes.json", {"test": "Assumption differs. </script>"})
        with self.assertRaisesRegex(ValueError, "scored tasks"):
            build(self.root)
        self.score()
        before = collect(self.root)["questions"][0]
        html = build(self.root).read_text()
        rendered = json.loads(re.search('id="data">([^<]+)</script>', html)[1])["questions"][0]
        self.assertEqual(rendered.pop("dispute"), "Assumption differs. </script>")
        self.assertEqual(rendered, before)
        self.assertNotIn("Assumption differs. </script>", html)

    def test_research_timeline_includes_model_steps_and_ranked_sources(self):
        events = [
            dict(kind="llm", name="research_intent", output={"status": "completed"}),
            dict(kind="tool", name="research.rank_fusion", output={"ranks": [{"query": 1, "rank": 2}]}),
            dict(kind="tool", name="research.read_sources", status=400, output={"error": {"code": "timeout"}}),
        ]
        self.write("luna/traces/gpt-llm-off/00.json", events)
        html = build(self.root).read_text()
        self.assertIn('<option value="research">Web research</option>', html)
        record = json.loads(re.search('id="data">([^<]+)</script>', html)[1])
        run = record["questions"][0]["runs"][0]
        self.assertEqual(run["issues"], {"Tool · timeout": 2})
        self.assertEqual(json.loads(gzip.decompress(base64.b64decode(run["packed"])))["events"], events)

    def test_issue_filter_indexes_the_first_affected_event(self):
        error = dict(kind="tool", output={"failed": True, "error": {"code": "duplicate"}}, status=400)
        self.write("luna/traces/gpt-llm-off/00.json", [
            {"kind": "llm", "status": 503},
            {"kind": "llm", "status": 200, "output": {"status": "completed"}},
            error, error,
            {"kind": "llm", "status": 200, "output": {"status": "incomplete"}},
        ])
        run = collect(self.root)["questions"][0]["runs"][0]
        self.assertEqual(run["issues"], {"Model · HTTP 503": 0, "Tool · duplicate": 2, "Model · incomplete": 4})

    def test_stale_data(self):
        self.score(answer="stale")
        with self.assertRaisesRegex(ValueError, "Stale score"):
            collect(self.root)
        self.score()
        self.write("mini/inputs/questions.json", [{"task_id": "different", "question": "Other?"}])
        with self.assertRaisesRegex(ValueError, "same questions"):
            collect(self.root)

    def test_link_safety(self):
        for url in ("javascript:alert(1)", "http://example.test", "https://bad@example.test",
                    "https://example.test?a=secret", "http://localhost.evil.test"):
            self.assertIsNone(_link(url))
        for url in ("http://localhost:3000", "http://[::1]:4000", "https://example.test/a"):
            self.assertEqual(_link(url), url)
