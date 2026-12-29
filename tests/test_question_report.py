"""Exercise the offline question explorer with synthetic data only."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import question_report as report


def packed(answer, reference, exact):
    row = dict(answer=answer, error="", exact_match=str(exact), model="sample", agent="llm",
               reasoning="off", architecture="direct", search_provider="public", failed_tool="",
               tool_error="", tokens="5", cached_tokens="0", input_tokens="4", output_tokens="1",
               combined_list_usd="0", partial="0", brave_success="0")
    raw = dict(answer=answer, error="", method_trace={"attempts": []}, calls=1, max_calls=2,
               seconds=1, tools={}, tool_errors={}, verified=False, search_events=[])
    return report.pack(row, raw, [], {}, reference, "synthetic")


class QuestionReportTest(unittest.TestCase):
    def test_presentation_flags_preserve_misses(self):
        for answer, reference, flag in [
            ("$1,250.00", "1250", "Same number"),
            ("red,blue", "red, blue", "Spacing"),
            ("12,50", "1250", ""),
        ]:
            with self.subTest(answer=answer):
                run = packed(answer, reference, False)
                self.assertIs(run["hit"], False)
                self.assertEqual(run["same"], flag)
                with self.assertRaisesRegex(ValueError, "Reference mismatch"):
                    packed(answer, reference, True)
        self.assertEqual(packed(" Red ", "red", True)["same"], "")

    def test_only_outages_are_excluded_from_scoring(self):
        def excluded(**changes):
            row = dict(answer="guess", error="", exact_match="", model="sample", agent="llm", reasoning="off",
                       architecture="direct", search_provider="tavily", failed_tool="", tool_error_code="",
                       tool_error="", tokens="5", cached_tokens="0", input_tokens="4", output_tokens="1",
                       combined_list_usd="0", partial="0", brave_success="0") | changes
            raw = dict(answer=row["answer"], error=row["error"], method_trace={"attempts": []}, calls=1,
                       max_calls=2, seconds=1, tools={}, tool_errors={}, verified=False, search_events=[])
            return report.pack(row, raw, [], {}, "answer", "synthetic")

        self.assertIsNone(excluded(failed_tool="web_search", tool_error_code="search_quota")["hit"])
        self.assertIsNone(excluded(answer="", error="ToolUnavailable")["hit"])
        with self.assertRaisesRegex(ValueError, "Unexpected score exclusion"):
            excluded(tool_error_code="rate_limited")

    def test_changed_trace_fails_its_seal(self):
        with TemporaryDirectory() as folder:
            path = Path(folder).resolve() / "trace.json"
            path.write_bytes(b"[]")
            seal = sha256(path.read_bytes()).hexdigest()
            self.assertEqual(report.checked_json(path, seal), [])
            path.write_bytes(b"[{}]")
            with self.assertRaisesRegex(ValueError, "Seal mismatch"):
                report.checked_json(path, seal)

    def test_timeline_keeps_usage_and_skips_model_content(self):
        events = [dict(kind="llm", name="assistant", input={"instructions": "private input"},
                       output={"text": "private output"}, usage={"input_tokens": 4, "output_tokens": 1}),
                  dict(kind="tool", name="reader", input={}, output={"text": "visible finding"})]
        timeline = report.timeline(events)
        self.assertNotIn("private", json.dumps(timeline))
        self.assertEqual([row[-1] for row in timeline], ["4 in · 1 out", "visible finding"])

    def test_embedded_text_cannot_close_the_script(self):
        text = "sample </script><script>unexpected()</script>"
        payload = dict(name=text, models={}, questions=[])
        with TemporaryDirectory() as folder, patch.object(report, "collect", return_value=payload):
            page = report.build(Path(folder)).read_text(encoding="utf-8")
        self.assertNotIn(text, page)
        self.assertIn(json.dumps(text).replace("<", r"\u003c"), page)
