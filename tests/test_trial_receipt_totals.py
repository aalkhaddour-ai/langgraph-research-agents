"""Use the recorded prices of individual requests even with a legacy default model."""

import unittest
from decimal import Decimal

from gaia_agent.tracing.expenses import receipt
from scripts.run_trials import measures
from scripts.score_trials import costs


class TrialReceiptTotals(unittest.TestCase):
    def test_role_prices_and_cache_writes_survive_complete_and_partial_runs(self):
        default = "gpt-5.4-mini"
        planner = receipt(default, dict(input_tokens=4000, output_tokens=200))
        director = receipt("gpt-5.6-terra", dict(input_tokens=3000, output_tokens=600,
                                                  input_tokens_details={"cache_write_tokens": 2000}))
        for missing in (False, True):
            with self.subTest(missing=missing):
                requests = [planner, director] + ([receipt("", {}, status=503)] if missing else [])
                row = dict(model=default, vision_model=default, backend="gpt", **measures(requests))
                result = costs(row, row["missing_usage"])
                self.assertEqual(result["priced_usd"], Decimal("0.01810"))
                self.assertEqual(result["uncached_usd"], Decimal("0.01710"))
                self.assertEqual(result["estimated_usd"], None if missing else Decimal("0.01810"))

    def test_tool_fees_are_retained_even_when_another_response_has_an_unknown_tier(self):
        default = "gpt-5.4-nano"
        usage = dict(input_tokens=5000, output_tokens=400, input_tokens_details={"cached_tokens": 1000})
        search = receipt(default, usage, searches=2)
        unpriced = receipt(default, usage, tier="unpriced")
        row = dict(model=default, vision_model=default, backend="gpt", **measures([search, unpriced]))
        result = costs(row, row["missing_usage"])
        self.assertIsNone(result["estimated_usd"])
        self.assertEqual(result["priced_usd"], Decimal("0.02132"))
        self.assertEqual(result["uncached_usd"], Decimal("0.0215"))

    def test_only_legacy_rows_can_fall_back_to_aggregate_token_pricing(self):
        legacy = dict(backend="gpt", model="gpt-5.4-mini", input_tokens=4000, output_tokens=200,
                      cached_tokens=1000, estimated_usd=None)
        result = costs(legacy, missing=True)
        self.assertEqual(result["priced_usd"], Decimal("0.003225"))
        self.assertEqual(result["uncached_usd"], Decimal("0.0039"))
        for invalid in (dict(model="gpt-5.6-terra"), dict(reported_usd=.01), dict(full_input_usd=.01),
                        dict(full_input_usd=.02, reported_usd=.01, estimated_usd=.05)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                costs(legacy | invalid, missing=False)
