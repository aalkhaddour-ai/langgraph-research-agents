"""Simulate scoring, a partial run and malformed checkpoints. No live requests."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from scripts import score_trials as trial


class TrialScoringTests(unittest.TestCase):
    def test_two_short_terra_requests_are_priced_individually_even_with_a_missing_receipt(self):
        from gaia_agent.tracing.expenses import receipt
        from scripts.run_trials import measures

        model = "gpt-5.6-terra"
        request = receipt(model, dict(input_tokens=140_000, output_tokens=500))
        for missing in (False, True):
            items = [request, request] + ([receipt("", {}, status=503)] if missing else [])
            result = trial.costs(dict(backend="gpt", model=model, **measures(items)), missing)
            self.assertEqual(float(result["priced_usd"]), .572)
            self.assertEqual(float(result["uncached_usd"]), .572)
            self.assertEqual(result["estimated_usd"] is None, missing)

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.questions = [{"task_id": k, "question": f"Which {k}?", "file_name": ""} for k in ("a", "b")]
        self.inputs = self.root / "inputs/questions.json"
        self.inputs.parent.mkdir()
        self.inputs.write_text(json.dumps(self.questions))
        self.get = self.enterContext(patch.object(trial.httpx, "get"))
        self.labels = [{"task_id": "b", "Question": "Which b?", "Final answer": " =SUM(2)"},
                       {"task_id": "a", "Question": "Which a?", "Final answer": " Málaga "}]
        self.respond(self.labels)

    def respond(self, rows):
        self.get.return_value = httpx.Response(200, request=httpx.Request("GET", "https://mock.invalid"),
                                               text="\n".join(json.dumps(r) for r in rows))

    def attempt(self, index, config="qwen-llm-off", **changes):
        backend, agent, mode = config.split("-")
        path = self.root / "attempts" / config / f"{index:02}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        row = dict(index=index, task_id=self.questions[index]["task_id"], backend=backend, agent=agent,
                   mode=mode, answer="MÁLAGA ", error="", verified=True, calls=4, input_tokens=94,
                   output_tokens=45, cached_tokens=20, reasoning_tokens=0, vision_input_tokens=180,
                   vision_output_tokens=14, searches=2, transcriptions=1, estimated_usd=0, seconds=2.14,
                   cache_cleared=True, tools={"read_file": 3}, tool_errors={"timeout": 1})
        path.write_text(json.dumps(row | changes))
        return path

    def csv(self, name):
        with (self.root / name).open(encoding="utf-8", newline="") as src:
            return list(csv.DictReader(src))

    def test_private_gpt_report_scores_only_the_selected_lanes_and_joins_labels_by_id(self):
        self.questions = [dict(task_id=f"q{i}", question=f"Question {i}?") for i in range(101)]
        self.inputs.write_text(json.dumps(self.questions))
        references = self.root / "private.jsonl"
        references.write_text("\n".join(json.dumps(dict(**q, answer="Málaga"))
                                         for q in reversed(self.questions)))
        self.attempt(100, "qwen-code-on", answer="Ignored")
        for backend, agent, mode in trial.CONFIGS:
            if backend == "gpt":
                self.attempt(100, f"gpt-{agent}-{mode}", model="gpt-5.6-luna", vision_model="gpt-5.6-luna",
                             vision_cached_tokens=40, vision_reasoning_tokens=7, estimated_usd=.01,
                             reported_usd=.01, full_input_usd=.02)
        self.attempt(0, "gpt-code-on", model="gpt-5.6-luna", vision_model="gpt-5.6-luna",
                     vision_cached_tokens=0, vision_reasoning_tokens=0, estimated_usd=.01,
                     reported_usd=.01, full_input_usd=.02, answer="", error="ToolUnavailable", verified=False)
        trial.score(self.root, backend="gpt", reference_path=references)
        self.get.assert_not_called()
        details = self.csv("details.csv")
        self.assertEqual(len(details), 5)
        self.assertEqual({row["backend"] for row in details}, {"gpt"})
        self.assertEqual(details[-1]["combined_tokens"], "333")
        stats = self.csv("summary.csv")
        self.assertEqual(len(stats), 4)
        self.assertEqual([stats[-1][k] for k in ("expected", "attempts", "scored", "exact", "unavailable")],
                         ["101", "2", "1", "1", "1"])
        self.assertEqual(stats[-1]["combined_tokens"], "666")
        report = (self.root / "report.md").read_text()
        self.assertIn("5 of 404 attempts", report)
        self.assertIn("All 4 returned an answer on 1 of 101", report)
        self.assertIn("| 100 | ✓ | ✓ | ✓ | ✓ |", report)
        self.assertIn("Priced calls total $0.050000", report)
        self.assertNotIn("Qwen", report)
        self.assertNotIn(trial.course.REFERENCE_URL, report)
        self.assertNotIn(str(references), report)

    def test_private_labels_must_match_every_manifest_row_and_only_those_rows(self):
        self.attempt(0)
        a, b = [dict(task_id=q["task_id"], question=q["question"], answer="Málaga") for q in self.questions]
        references = self.root / "private.jsonl"
        for rows in ([a], [a, b, b], [a, b, dict(a, task_id="other")], [a, dict(b, question="Different")],
                     [a, dict(b, answer=" ")], [a, dict(b, answer=None)], [a, dict(b, extra="field")],
                     [a, {"task_id": []}], [a, []]):
            references.write_text("\n".join(map(json.dumps, rows)))
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                trial.score(self.root, reference_path=references)
        for folder in ("inputs", "attempts"):
            with self.assertRaisesRegex(ValueError, "outside inputs"):
                trial.score(self.root, reference_path=self.root / folder / "private.jsonl")
        self.get.assert_not_called()
        self.assertFalse((self.root / "details.csv").exists())

    def test_frozen_inputs_cannot_change_before_scoring(self):
        self.attempt(0)
        digest = hashlib.sha256(self.inputs.read_bytes()).hexdigest()
        (self.root / "input-checksums.json").write_text(json.dumps({"questions.json": digest}))
        self.inputs.write_text(json.dumps([self.questions[0], dict(self.questions[1], question="Changed")]))
        with self.assertRaises(ValueError):
            trial.score(self.root)
        self.get.assert_not_called()

    def test_partial_run_and_errors_are_scored_once_without_changing_inputs(self):
        first = self.attempt(0)
        self.attempt(1, answer="=SUM(2)", error="Failure", verified=False, cache_cleared=False)
        self.attempt(0, "gpt-code-on", answer="Different", estimated_usd=0.024, reasoning_tokens=18)
        self.attempt(0, "qwen-llm-retest", answer="Ignored")
        frozen = {path: path.read_bytes() for path in (self.inputs, first)}
        trial.score(self.root)
        self.assertEqual(self.get.call_args.args[0], trial.course.REFERENCE_URL)
        self.get.assert_called_once()
        self.assertEqual(frozen, {path: path.read_bytes() for path in frozen})
        rows = self.csv("details.csv")
        self.assertEqual([r["exact_match"] for r in rows], ["True", "False", "False"])
        self.assertEqual(rows[1]["reference"], "'=SUM(2)")
        self.assertEqual(rows[1]["answer"], "'=SUM(2)")
        summary = self.csv("summary.csv")
        self.assertEqual(len(summary), 8)
        row = summary[0]
        self.assertEqual([row[k] for k in ("exact", "attempts", "errors", "cache_cleared")], ["1", "2", "1", "1"])
        self.assertEqual([row[k] for k in ("input_tokens", "output_tokens", "vision_input_tokens")], ["188", "90", "360"])
        self.assertEqual(row["total_tokens"], "278")
        self.assertEqual(row["accuracy_pct"], "50.0")
        self.assertEqual(json.loads(row["tools"]), {"read_file": 6})
        self.assertEqual(summary[1]["attempts"], "0")
        self.assertEqual(summary[1]["accuracy_pct"], "")
        self.assertEqual(summary[-1]["estimated_usd"], "0.024")
        report = (self.root / "report.md").read_text()
        self.assertIn("3 of 16 attempts", report)
        self.assertIn("1/3", report)
        self.assertIn("0.024000", report)
        self.assertIn("| 0 | ✓ | — | — | — | — | — | — | × |", report)
        self.assertIn("| 1 | E | — | — | — | — | — | — | — |", report)

    def test_missing_cost_and_thinking_are_not_reported_as_zero(self):
        self.attempt(0, "gpt-llm-on", estimated_usd=0.062)
        self.attempt(1, "gpt-llm-on", estimated_usd=None, reasoning_tokens=None)
        trial.score(self.root)
        summary = self.csv("summary.csv")[5]
        self.assertEqual(summary["estimated_usd"], "")
        self.assertEqual(summary["priced_usd"], "0.062")
        self.assertEqual(summary["unpriced"], "1")
        self.assertEqual(summary["reasoning_tokens"], "")

    def test_outage_without_a_prediction_keeps_spend_and_skips_scoring(self):
        outage = dict(answer="", error="ToolUnavailable", verified=False,
                      failed_tool="web_search", tool_error_code="rate_limited", estimated_usd=0.012)
        self.attempt(1, "gpt-code-off", **outage)
        trial.score(self.root)
        self.get.assert_not_called()
        row = self.csv("details.csv")[0]
        self.assertEqual((row["failed_tool"], row["tool_error_code"]), ("web_search", "rate_limited"))
        self.assertEqual((row["exact_match"], row["reference"]), ("", ""))
        self.assertEqual(self.csv("summary.csv")[6]["accuracy_pct"], "")

        self.attempt(0, "gpt-code-off", estimated_usd=0.01)
        trial.score(self.root)
        stats = self.csv("summary.csv")[6]
        self.assertEqual([stats[k] for k in ("attempts", "scored", "exact", "unavailable", "errors")],
                         ["2", "1", "1", "1", "0"])
        self.assertEqual((stats["accuracy_pct"], stats["priced_usd"]), ("100.0", "0.022"))
        self.assertIn("| 1 | — | — | — | — | — | — | U | — |", (self.root / "report.md").read_text())

        self.attempt(1, "gpt-code-off", **(outage | {"answer": "guess"}))
        with self.assertRaisesRegex(ValueError, "prediction"):
            trial.score(self.root)

    def test_a_search_plan_limit_makes_an_answered_attempt_an_outage(self):
        # Older rows recorded only the HTTP status. Newer rows name the quota outcome.
        legacy = dict(provider="tavily", status=432, outcome="http_error", kept=0)
        current = dict(provider="tavily", status=433, outcome="search_quota", kept=0)
        throttled = dict(provider="tavily", status=429, outcome="rate_limited", kept=0)
        self.attempt(0, search_provider="tavily", search_events=[legacy])
        self.attempt(1, search_provider="tavily", search_events=[throttled])
        self.attempt(0, "gpt-code-off", search_provider="tavily", search_events=[current], estimated_usd=0.02)
        trial.score(self.root)
        rows = {(r["agent"], r["index"]): r for r in self.csv("details.csv")}
        self.assertEqual([(rows[k]["tool_error_code"], rows[k]["exact_match"]) for k in
                          (("llm", "0"), ("llm", "1"), ("code", "0"))],
                         [("search_quota", ""), ("", "False"), ("search_quota", "")])
        self.assertEqual((rows["llm", "0"]["answer"], rows["llm", "0"]["failed_tool"]), ("MÁLAGA ", "web_search"))
        stats = self.csv("summary.csv")
        llm, code = stats[0], stats[6]
        self.assertEqual([llm[k] for k in ("attempts", "scored", "unavailable")], ["2", "1", "1"])
        self.assertEqual([code[k] for k in ("scored", "unavailable", "priced_usd")], ["0", "1", "0.02"])

    def test_incomplete_receipts_flag_lower_bounds_while_retaining_known_tokens(self):
        self.attempt(0, error="ReadTimeout", text_calls=2, vision_calls=0)
        self.attempt(0, "gpt-llm-on", estimated_usd=None, missing_usage=1, error="InternalServerError")
        trial.score(self.root)
        summary = self.csv("summary.csv")
        self.assertEqual(summary[0]["missing_usage"], "1")
        self.assertEqual(summary[0]["estimated_usd"], "0")
        self.assertEqual(summary[0]["input_tokens"], "94")
        self.assertEqual(summary[5]["estimated_usd"], "")
        self.assertEqual(summary[5]["priced_usd"], "0.0002595")
        self.assertEqual(summary[5]["uncached_usd"], "0.000273")
        self.assertEqual(summary[5]["unpriced"], "1")
        self.assertIn("0.000260†", (self.root / "report.md").read_text())
        self.assertIn("2 calls did not return token usage", (self.root / "report.md").read_text())

    def test_paid_vision_includes_cached_usage_and_cannot_mix_with_legacy_gpt(self):
        self.attempt(0, "gpt-llm-on", vision_model=trial.GPT, vision_cached_tokens=40,
                     vision_reasoning_tokens=7, missing_usage=1, estimated_usd=None)
        trial.score(self.root)
        stats = self.csv("summary.csv")[5]
        self.assertEqual(stats["vision_model"], trial.GPT)
        self.assertEqual((stats["vision_cached_tokens"], stats["vision_reasoning_tokens"]), ("40", "7"))
        self.assertEqual(stats["estimated_usd"], "")
        self.assertEqual(stats["priced_usd"], "0.0004305")
        self.assertEqual(stats["uncached_usd"], "0.000471")
        self.assertIn("GPT → gpt-5.4-mini", (self.root / "report.md").read_text())
        self.attempt(1, "gpt-code-off")
        with self.assertRaisesRegex(ValueError, "single vision reader"):
            trial.score(self.root)
        self.get.assert_called_once()

    def test_nano_prices_text_and_vision_together_and_labels_paired_results(self):
        nano = "gpt-5.4-nano"
        for config in trial.CONFIGS:
            options = {}
            if config[0] == "gpt":
                options = dict(model=nano, vision_model=nano, vision_cached_tokens=40,
                               vision_reasoning_tokens=7, missing_usage=1, estimated_usd=None)
            self.attempt(0, "-".join(config), **options)
        trial.score(self.root)
        self.assertEqual(self.csv("details.csv")[-1]["model"], nano)
        stats = self.csv("summary.csv")[-1]
        self.assertEqual((stats["model"], stats["vision_model"]), ("GPT-5.4-nano", nano))
        # 274 input tokens (60 cached) and 59 output tokens, including vision.
        self.assertEqual((stats["priced_usd"], stats["uncached_usd"]), ("0.00011775", "0.00012855"))
        report = (self.root / "report.md").read_text()
        self.assertIn("| GPT-5.4-nano | llm | on | 1/1 |", report)
        self.assertNotIn("GPT-5.4-mini", report)

    def test_luna_uses_individual_request_prices_even_when_a_call_failed(self):
        # Two short requests exceed the long-context threshold only when combined.
        luna = "gpt-5.6-luna"
        for i in (0, 1):
            self.attempt(i, "gpt-llm-on", model=luna, vision_model=luna, input_tokens=200_000,
                         vision_input_tokens=150_000, vision_cached_tokens=40, vision_reasoning_tokens=7,
                         cache_write_tokens=1000, vision_cache_write_tokens=2000,
                         reported_usd=.07021, full_input_usd=.0700708,
                         estimated_usd=None if i else .07021, missing_usage=i)
        trial.score(self.root)
        first, second = self.csv("details.csv")
        self.assertEqual((first["estimated_usd"], second["estimated_usd"]), ("0.07021", ""))
        stats = self.csv("summary.csv")[5]
        self.assertEqual((stats["model"], stats["unpriced"]), ("GPT-5.6 Luna", "1"))
        self.assertEqual((stats["cache_write_tokens"], stats["vision_cache_write_tokens"]), ("2000", "4000"))
        self.assertEqual((stats["priced_usd"], stats["uncached_usd"]), ("0.14042", "0.1401416"))
        self.assertIn("6,000 cache write tokens", (self.root / "report.md").read_text())

    def test_luna_rejects_bad_subtotals_and_overlapping_cache_counts(self):
        luna = "gpt-5.6-luna"
        row = dict(model=luna, vision_model=luna, vision_cached_tokens=40,
                   vision_reasoning_tokens=7, reported_usd=0, full_input_usd=0)
        for changes in (dict(reported_usd=-1), dict(full_input_usd=float("nan")), dict(reported_usd=True),
                        dict(full_input_usd=None), dict(estimated_usd=.01), dict(cache_write_tokens=75),
                        dict(vision_cache_write_tokens=141)):
            self.attempt(0, "gpt-code-on", **(row | changes))
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                trial.score(self.root)
        self.get.assert_not_called()

    def test_mixed_models_or_mismatched_nano_vision_fail_before_reference_lookup(self):
        nano = "gpt-5.4-nano"
        for options in (dict(model="unknown"), dict(model=nano), dict(model=nano, vision_model=trial.GPT),
                        dict(model=trial.GPT, vision_model=nano)):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "Unexpected (GPT model|vision reader)"):
                self.attempt(0, "gpt-llm-on", **options)
                trial.score(self.root)
        self.attempt(0, "gpt-llm-on", model=nano, vision_model=nano,
                     vision_cached_tokens=0, vision_reasoning_tokens=0)
        self.attempt(1, "gpt-code-off")  # Legacy mini row without a model field.
        with self.assertRaisesRegex(ValueError, "single GPT model"):
            trial.score(self.root)
        self.get.assert_not_called()

    def test_inconsistent_rows_and_empty_directories_fail_before_reference_lookup(self):
        with self.assertRaises(ValueError):
            trial.score(self.root)
        for changes in (dict(task_id="other"), dict(mode="on"), dict(cached_tokens=95), dict(reasoning_tokens=50)):
            self.attempt(0, **changes)
            with self.assertRaises(ValueError):
                trial.score(self.root)
        self.get.assert_not_called()

    def test_paired_subset_filters_the_same_indices_for_all_configurations(self):
        for config in trial.CONFIGS:
            self.attempt(0, "-".join(config), answer="wrong" if config[0] == "gpt" else "Málaga")
            self.attempt(1, "-".join(config), error="APIConnectionError" if config == trial.CONFIGS[-1] else "")
        trial.score(self.root)
        report = (self.root / "report.md").read_text()
        self.assertIn("16 of 16 attempts", report)
        self.assertIn("Included notebook indices 0.", report)
        self.assertIn("| GPT-5.4-mini | llm | on | 0/1 |", report)
        self.assertIn("| Qwen3-4B Q4_K_M | llm | on | 1/1 |", report)
        self.assertTrue(all(r["attempts"] == "2" for r in self.csv("summary.csv")))

    def test_disagreeing_question_missing_and_duplicate_labels_are_refused(self):
        self.attempt(0)
        for rows in ([self.labels[0]], self.labels * 2, [self.labels[1] | {"Question": "Which other?"}]):
            self.respond(rows)
            with self.assertRaises(ValueError):
                trial.score(self.root)
            self.assertFalse((self.root / "summary.csv").exists())

    def test_search_provider_is_reported_and_mixed_trials_cannot_be_scored(self):
        self.attempt(0, search_provider="brave", search_events=[{"provider": "brave"}])
        trial.score(self.root)
        row = self.csv("details.csv")[0]
        self.assertEqual((row["search_provider"], row["provider_requests"]), ("brave", "1"))
        self.assertIn("exclude Brave", (self.root / "report.md").read_text())
        self.attempt(1, "gpt-code-on")  # Previous checkpoints implicitly used public endpoints.
        with self.assertRaisesRegex(ValueError, "single search provider"):
            trial.score(self.root)
        self.get.assert_called_once()

    def test_report_separates_unreviewed_predictions_from_legacy_rows(self):
        self.attempt(0, verify_answer=False)
        with self.assertRaisesRegex(ValueError, "cannot report a verified answer"):
            trial.score(self.root)
        self.attempt(0, verify_answer=False, verified=False)
        trial.score(self.root)
        self.assertEqual(self.csv("details.csv")[0]["verify_answer"], "False")
        self.assertIn("Answer verification is off", (self.root / "report.md").read_text())
        self.attempt(1)  # Legacy checkpoint from a normal run.
        with self.assertRaisesRegex(ValueError, "single answer verification"):
            trial.score(self.root)
        self.get.assert_called_once()

    def test_final_only_scoring_is_separate_from_direct_and_review(self):
        self.attempt(0, verify_answer=False, verified=False, answer_mode="final")
        trial.score(self.root)
        row = self.csv("details.csv")[0]
        self.assertEqual((row["answer_mode"], row["verify_answer"]), ("final", "False"))
        self.assertIn("tool-free decision", (self.root / "report.md").read_text())
        for changes in (dict(verify_answer=False), {}, dict(verify_answer=True, answer_mode="final")):
            self.attempt(1, verified=False, **changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                trial.score(self.root)
        self.get.assert_called_once()

    def test_auto_counts_only_fallback_requests_as_brave(self):
        events = [{"provider": "duckduckgo"}, {"provider": "bing"}, {"provider": "brave"}]
        self.attempt(0, search_provider="auto", search_events=events)
        self.attempt(1, search_provider="auto", search_events=events[:1])
        trial.score(self.root)
        rows = self.csv("details.csv")
        self.assertEqual([(r["search_provider"], r["brave_requests"]) for r in rows], [("auto", "1"), ("auto", "0")])
        totals = self.csv("summary.csv")[0]
        self.assertEqual((totals["provider_requests"], totals["brave_requests"]), ("4", "1"))
        report = (self.root / "report.md").read_text()
        self.assertIn("Brave Web Search as fallback", report)
        self.assertIn("exclude Brave", report)
        self.attempt(1, search_provider="brave", search_events=events[-1:])
        with self.assertRaisesRegex(ValueError, "single search provider"):
            trial.score(self.root)
        self.get.assert_called_once()
