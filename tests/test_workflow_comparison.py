"""Financial boundaries using synthetic receipts, a mock transport and local files."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from scripts.comparison_limits import (
    AllowanceReached, CASES, CEILING, CENT, Ledger, MATRIX, MAX_CHARGE, MODEL, MeteredTransport,
    StopComparison, TARGET, today,
)
from scripts.workflow_comparison import fixture_id, meter_search, prior_tavily_requests, review_metrics, score


class ComparisonGuardTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "charges.db"
        self.ledger = Ledger(self.path)
        self.attempt = MATRIX[0]
        self.ledger.start(self.attempt)
        self.ledger.prior_searches(today(), 0)
        self.body = dict(model=MODEL, input="question", max_output_tokens=4096, reasoning={"effort": "low"})
        self.receipt = dict(model=MODEL, usage=dict(input_tokens=100, output_tokens=30,
                                                    input_tokens_details=dict(cached_tokens=20)))

    def test_exact_matrix_and_caps(self):
        self.assertEqual(len(set(MATRIX)), 18)
        for field, expected in (("model_limit", 500), ("target_cents", TARGET // CENT),
                                ("maximum_cents", CEILING // CENT), ("searches", 200)):
            self.assertEqual(sum(getattr(a.case, field) for a in MATRIX), expected)
        for version, total in (("baseline", 650), ("refactor", 850)):
            self.assertEqual(sum(a.case.maximum_cents for a in MATRIX if a.revision == version), total)

    def test_same_fixtures_across_revisions(self):
        values = {case.name: fixture_id(case.name) for case in CASES}
        self.assertEqual(len(set(values.values())), 5)
        for a in MATRIX:
            self.assertEqual(fixture_id(a.case.name), values[a.case.name])

    def test_reserve_before_dispatch_and_settle_once(self):
        def send(request):
            self.assertEqual(Ledger(self.path).totals()["outstanding"], MAX_CHARGE)
            return httpx.Response(200, json=self.receipt)
        transport = MeteredTransport(self.ledger, self.attempt, len, httpx.MockTransport(send))
        with httpx.Client(transport=transport) as client:
            response = client.post("https://api.openai.com/v1/responses", json=self.body)
            self.assertEqual(response.json(), self.receipt)
        self.assertEqual(self.ledger.totals()["spent"], 80 * 750 + 20 * 75 + 30 * 4500)
        with self.assertRaises(StopComparison):
            self.ledger.settle(1, self.receipt, 200)

    def test_refuse_unknown_operations_and_oversized_schemas(self):
        meter = MeteredTransport(self.ledger, self.attempt, len, httpx.MockTransport(self.fail))
        with httpx.Client(transport=meter) as client:
            for changes in (dict(model="other"), dict(tools=[{"type": "web_search"}]),
                            dict(max_output_tokens=8193), dict(input=[dict(content=[dict(type="input_image")])]),
                            dict(text={"schema": "X" * 24_000})):
                with self.subTest(field=next(iter(changes))), self.assertRaises((AllowanceReached, StopComparison)):
                    client.post("https://api.openai.com/v1/responses", json=self.body | changes)
        self.assertEqual(self.ledger.totals()["model_requests"], 0)

    def test_missing_receipt_survives_restart(self):
        number = self.ledger.reserve(self.attempt, "openai")
        with self.assertRaises(StopComparison):
            self.ledger.settle(number, {}, 500)
        other = Ledger(self.path)
        self.assertEqual(other.totals()["outstanding"], MAX_CHARGE)
        with self.assertRaises(StopComparison):
            other.reserve(self.attempt, "openai")
        with self.assertRaises(StopComparison):
            other.start(MATRIX[1])

    def test_timeouts_freeze_spend(self):
        def fail(request):
            raise httpx.ReadTimeout("interrupted")
        transport = MeteredTransport(self.ledger, self.attempt, len, httpx.MockTransport(fail))
        with httpx.Client(transport=transport) as client, self.assertRaises(httpx.ReadTimeout):
            client.post("https://api.openai.com/v1/responses", json=self.body)
        self.assertEqual(self.ledger.totals()["missing"], 1)

    def test_hard_financial_ceiling_can_end_a_case_before_call_limit(self):
        for _ in range(9):
            idx = self.ledger.reserve(self.attempt, "openai")
            self.ledger.settle(idx, dict(model=MODEL, usage=dict(input_tokens=24000, output_tokens=8192)), 200)
        with self.assertRaises(AllowanceReached):
            self.ledger.reserve(self.attempt, "openai")
        self.assertEqual(self.ledger.totals()["spent"], MAX_CHARGE * 9)

    def test_concurrent_revisions_share_the_last_model_reservation(self):
        # Tighten the guard so only one more maximum-size request can fit.
        self.ledger.start(MATRIX[1])
        def dispatch_once(attempt):
            ledger = Ledger(self.path)
            try:
                request = ledger.reserve(attempt, "openai")
            except (AllowanceReached, StopComparison):
                return 0
            ledger.settle(request, dict(model=MODEL, usage=dict(input_tokens=24000, output_tokens=8192)), 200)
            return 1
        with patch("scripts.comparison_limits.CEILING", 2 * MAX_CHARGE - 1):
            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(sum(pool.map(dispatch_once, MATRIX[:2])), 1)
        self.assertEqual(self.ledger.totals()["spent"], MAX_CHARGE)

    def test_failed_model_receipt_retains_reservation_and_status(self):
        transport = MeteredTransport(self.ledger, self.attempt, len, httpx.MockTransport(
            lambda request: httpx.Response(503, json={"error": {}})))
        with httpx.Client(transport=transport) as client, self.assertRaises(StopComparison):
            client.post("https://api.openai.com/v1/responses", json=self.body)
        self.assertEqual(self.ledger.totals()["outstanding"], MAX_CHARGE)
        self.assertEqual(self.ledger.totals()["model_failures"], 1)

    def test_call_cap_counts_every_attempt(self):
        for _ in range(12):
            idx = self.ledger.reserve(self.attempt, "openai")
            self.ledger.settle(idx, self.receipt, 200)
        with self.assertRaises(AllowanceReached):
            self.ledger.reserve(self.attempt, "openai")

    def test_ledger_concurrent_search(self):
        self.ledger.prior_searches(today(), 198)
        attempt = MATRIX[-1]
        self.ledger.start(attempt)
        def search(_):
            try:
                self.ledger.reserve(attempt, "tavily")
                return 1
            except AllowanceReached:
                return 0
        with ThreadPoolExecutor(max_workers=5) as pool:
            self.assertEqual(sum(pool.map(search, range(5))), 2)
        self.assertEqual(self.ledger.totals()["tavily_requests"], 2)

    def test_search_does_not_reset_per_attempt_limit_at_midnight(self):
        attempt = MATRIX[-1]
        self.ledger.start(attempt)
        for _ in range(50):
            self.ledger.reserve(attempt, "tavily")
        with patch("scripts.comparison_limits.today", return_value="2099-12-31"):
            with self.assertRaises(StopComparison):
                self.ledger.reserve(attempt, "tavily")
            self.ledger.prior_searches("2099-12-31", 0)
            with self.assertRaises(AllowanceReached):
                self.ledger.reserve(attempt, "tavily")

    def test_no_web_access_for_offline_cases(self):
        with self.assertRaises(AllowanceReached):
            self.ledger.reserve(self.attempt, "tavily")

    def test_quota_interrupts_batch_even_with_partial_hits(self):
        from gaia_agent.tools import search_providers
        from gaia_agent.tools.failures import ToolUnavailable
        @contextmanager
        def unavailable(*args, **kwargs):
            yield httpx.Response(433)
        attempt = MATRIX[-1]
        self.ledger.start(attempt)
        with patch("httpx.stream", unavailable), meter_search(self.ledger, attempt):
            with self.assertRaises(ToolUnavailable):
                with search_providers.httpx.stream("POST", "https://api.tavily.com/search",
                                        json={"search_depth": "basic"}, follow_redirects=False):
                    self.fail("Quota should block this operation")
        with self.assertRaises(StopComparison):
            self.ledger.reserve(self.attempt, "openai")

    def test_prior_receipts_count_madrid_day(self):
        path = self.root / "usage.jsonl"
        path.write_text(json.dumps(dict(time_utc="2026-12-26T23:15:00+00:00", provider="tavily", searches=2)))
        self.assertEqual(prior_tavily_requests(path, "2026-12-27"), 2)
        self.assertEqual(prior_tavily_requests(path, "2026-12-26"), 0)

    def test_restarts_do_not_duplicate_spend_or_change_predictions(self):
        other = Ledger(self.path)
        with self.assertRaises(StopComparison):
            other.start(self.attempt)
        self.ledger.freeze(self.attempt, dict(status="supported", answer="x"))
        self.assertFalse(other.start(self.attempt))
        with self.assertRaises(StopComparison):
            other.freeze(self.attempt, {})
        with self.assertRaises(StopComparison):
            score(other)

    def test_review_metrics_keep_plan_revisions_and_citations_separate(self):
        run = dict(plans=[{}, {}], attempts=[dict(evidence_ids=["e1", "e2", "e3"],
                   snapshot=dict(shown=["e1", "e3"], checks={"answer": "test"}),
                   assessment=dict(sufficient=True, supporting_evidence=["e3"]))])
        metrics = review_metrics(run)
        self.assertEqual((metrics["accepted_plans"], metrics["replans"]), (2, 1))
        verdict, = metrics["assessments"]
        self.assertEqual(verdict["shown"], ["e1", "e3"])
        self.assertEqual(verdict["cited"], ["e3"])
        self.assertTrue(verdict["approved"])
        self.assertIsNone(review_metrics({})["replans"])

    def test_scoring_after_complete_matrix(self):
        for attempt in MATRIX:
            if attempt != self.attempt:
                self.ledger.start(attempt)
            self.ledger.freeze(attempt, dict(status="supported", answer="13.75", verified=True))
        report = score(self.ledger)
        self.assertEqual(len(report), 18)
        self.assertEqual(sum(r["exact"] for r in report.values()), 4)
        self.assertEqual(sum(r["wrong_approval"] for r in report.values()), 14)
        self.assertEqual(sum(r["missing_requested_search"] for r in report.values()), 4)

    def test_project_sdk_request_through_guard(self):
        from pydantic import SecretStr
        from gaia_agent import config
        def respond(request):
            return httpx.Response(200, json=dict(self.receipt, id="resp_fake", status="completed",
                                                  object="response", output=[], created_at=1))
        guard = MeteredTransport(self.ledger, self.attempt, len, httpx.MockTransport(respond))
        with patch("gaia_agent.tracing.expenses.append"), httpx.Client(transport=guard) as http:
            client = config.create_client(http_client=http, key=SecretStr("synthetic-offline"))
            result = client.responses.create(**self.body)
            self.assertEqual(result.status, "completed")
        self.assertEqual(self.ledger.totals()["model_requests"], 1)
