"""Count actual search sends, including failures, with an offline provider."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from pydantic import SecretStr

from gaia_agent.budget import PROFILES, RunBudget
from gaia_agent.models import Models
from gaia_agent.tools import search_providers, rate_limits
from gaia_agent.tools.failures import ToolFailure, ToolUnavailable
from scripts.score_trials import search_limited


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.models = Models(None, "fixture", {}, False, 50, 300,
                             budget=RunBudget(PROFILES["low"], search_limit=2))
        self.models.search_provider = "tavily"
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(rate_limits, "SCHEDULE", root / "timing.sqlite3"))
        self.enterContext(patch("gaia_agent.tracing.expenses.LOG", root / "synthetic-expenses.jsonl"))
        self.enterContext(patch("gaia_agent.config.tavily_key", return_value=SecretStr("fixture-token")))
        self.stream = self.enterContext(patch("gaia_agent.tools.search_providers.httpx.stream"))
        self.reply = self.stream.return_value.__enter__
        self.success = httpx.Response(200, json={"results": [{"title": "Dates", "url": "https://example.org/t"}]})
        self.reply.return_value = self.success

    def test_partial_parallel_batch(self):
        results = self.models.search_batch([f"museum dates {i}" for i in range(5)])
        self.assertEqual(self.stream.call_count, 2)
        self.assertEqual(self.models.budget.remaining_search_requests(), 0)
        self.assertEqual(sum(getattr(row, "code", "") == "search_allowance" for row in results), 3)
        self.assertEqual(len(self.models.search_events), 2)

    def test_cache_hit_and_then_allowance(self):
        self.models.budget.search_limit = 1
        self.models.search("museum catalog")
        self.models.search("museum catalog")
        with self.assertRaises(ToolFailure) as blocked:
            self.models.search("museum map")
        self.assertEqual(blocked.exception.code, "search_allowance")
        self.assertEqual(self.stream.call_count, 1)
        self.assertFalse(search_limited(self.models.search_events))

    def test_outer_limit_prevents_dispatch_without_a_charge_or_a_receipt(self):
        self.models.budget.search_limit = None
        self.reply.side_effect = [self.success, ToolFailure("search_allowance", "Batch limit reached")]
        with patch.object(search_providers.expenses, "append") as receipt:
            first, = self.models.search_batch(["island ferry schedule"])
            blocked, = self.models.search_batch(["mainland schedule"])
            cached, fresh = self.models.search_batch(["island ferry schedule", "new timetable"])
        self.assertEqual(first, cached)
        self.assertEqual((blocked.code, fresh.code), ("search_allowance", "search_allowance"))
        self.assertEqual(self.stream.call_count, 2)
        self.assertEqual(receipt.call_count, 1)
        self.assertEqual(self.models.budget.searches, 1)
        self.assertEqual(self.models.budget.remaining_search_requests(), 0)
        self.assertTrue(self.models.available())

    def test_dispatched_network_failure_still_counts_without_http_status(self):
        self.reply.side_effect = httpx.ReadTimeout("Slow network")
        with patch.object(search_providers.expenses, "append") as receipt:
            with self.assertRaises(ToolFailure) as failure:
                self.models.search("new transport plan")
        self.assertEqual(failure.exception.code, "network_error")
        self.assertEqual(self.models.budget.searches, 1)
        self.assertEqual(receipt.call_count, 1)
        self.assertIsNone(receipt.call_args.args[0]["status"])

    def test_batch_cache_reuses_only_successes_and_preserves_input_order(self):
        first, repeated = self.models.search_batch(["catalog pages", "catalog pages"])
        self.assertEqual(first, repeated)
        first.clear()
        second, cached = self.models.search_batch(["catalog dates", "catalog pages"])
        self.assertEqual(self.stream.call_count, 2)
        self.assertEqual(second[0].title, "Dates")
        self.assertEqual(cached, repeated)

    def test_injected_trial_adapter_preserves_question_budget_and_quota_policy(self):
        from gaia_agent import create_agent
        from gaia_agent.benchmark.course import Task
        from gaia_agent.benchmark.trial_models import Trial, TrialModels

        trial = Trial(Path(self.enterContext(tempfile.TemporaryDirectory())), "Find the color", 0,
                      tavily_key=SecretStr("fixture-token"))
        solver = create_agent("code", trial, model_factory=TrialModels, search_provider="tavily",
                              search={"matched": True, "fallback": False}, max_search_requests=2)
        _, models, toolbox = solver._new_run(Task("id", trial.question), None, None, None)
        self.assertIs(models, trial.models)
        self.assertIs(toolbox.search_service, models.search_service)
        self.assertIs(toolbox.models.budget, models.budget)
        self.reply.side_effect = [self.success, httpx.Response(432)]
        with self.assertRaises(ToolUnavailable) as stopped:
            toolbox.search_service.search_batch(["city colors", "town records"])
        self.assertEqual(stopped.exception.code, "search_quota")
        self.assertEqual((trial.searches, models.budget.searches), (2, 2))
        self.assertEqual(models.calls, 0)
        self.assertFalse(models.search_service.fallback)

    def test_invalid_queries_not_charged(self):
        self.models.search_batch(["is this a question?"])
        self.assertEqual(self.models.budget.searches, 0)
        self.stream.assert_not_called()

    def test_retry_charged_separately(self):
        self.reply.side_effect = [httpx.Response(503), self.success]
        with patch("gaia_agent.tools.retrieval.sleep"):
            result, = self.models.search_batch(["museum dates"])
        self.assertEqual(self.models.budget.searches, 2)
        self.assertEqual(result[0].title, "Dates")

    def test_quota_stops_retries_and_future_queries(self):
        self.reply.return_value = httpx.Response(433)
        first, second = self.models.search_batch(["art fairs", "art exhibits"])
        self.assertEqual([first.code, second.code], ["search_quota", "search_quota"])
        self.assertEqual(self.stream.call_count, 1)
        self.assertTrue(search_limited(self.models.search_events))

    def test_matched_quota_stops_even_with_successful_peer(self):
        self.models.search_service.matched = True
        self.reply.side_effect = [self.success, httpx.Response(432)]
        with self.assertRaises(ToolUnavailable) as stopped:
            self.models.search_batch(["art fairs", "art exhibits"])
        self.assertEqual(stopped.exception.code, "search_quota")
        self.assertEqual(self.models.budget.searches, 2)

    def test_provider_specific_quota_codes(self):
        for provider, status, code, expected in (
                ("tavily", 432, "", "search_quota"), ("tavily", 433, "", "search_quota"),
                ("brave", 429, "QUOTA_LIMITED", "search_quota"), ("brave", 402, "", "search_quota"),
                ("brave", 429, "RATE_LIMITED", "rate_limited"), ("brave", 432, "", "http_error")):
            with self.subTest(provider=provider, status=status):
                reply = httpx.Response(status, json={"error": {"code": code}})
                self.assertEqual(search_providers._failure_code(reply, provider=provider), expected)
                self.assertEqual(search_limited([dict(provider=provider, status=status, code=code)]),
                                 expected == "search_quota")

    def test_unavailable_fallback_is_not_enabled_by_allowance(self):
        self.models.search_provider = "auto"
        self.models.search_service.fallback = False
        with patch.object(self.models, "_hosted_search", return_value=("No leads", [])):
            self.models.search("catalog listing")
        self.stream.assert_not_called()
        self.assertEqual(self.models.budget.searches, 0)
