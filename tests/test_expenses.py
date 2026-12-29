"""Verify usage accounting with synthetic HTTP replies and a private throwaway ledger."""

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from openai import InternalServerError

from gaia_agent import config
from gaia_agent.tracing import expenses


MODEL = "gpt-5.4-mini"
SPEECH = "gpt-4o-mini-transcribe"
USAGE = dict(input_tokens=1_000_000, input_tokens_details={"cached_tokens": 250_000},
             output_tokens=200_000, output_tokens_details={"reasoning_tokens": 50_000})


class ExpenseTests(unittest.TestCase):
    """Keep every write inside the temporary directory, including SDK hook writes."""

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = root / "private" / "usage.jsonl"
        self.enterContext(patch.object(expenses, "LOG", self.path))
        self.enterContext(patch.object(expenses, "OPENAI_HOST", "meter.invalid"))
        self.enterContext(patch.dict(
            os.environ, SPACE_ID="", GAIA_SPEND_LOG="on",
            OPENAI_API_KEY="synthetic-private-key", OPENAI_BASE_URL="https://meter.invalid/v1",
        ))

    def rows(self):
        """Read only this test's receipts."""
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def test_cached_and_reasoning_tokens_are_already_in_totals(self):
        """Charge 750k regular input, 250k cached input and 200k total output."""
        row = expenses.receipt(MODEL + "-2026-01-01", USAGE)
        self.assertEqual(row["model"], MODEL)
        self.assertEqual(row["cached_tokens"], 250_000)
        self.assertEqual(row["estimated_usd"], 1.48125)

    def test_nano_snapshot_uses_its_own_input_cache_and_output_prices(self):
        row = expenses.receipt("gpt-5.4-nano-2026-03-17", USAGE)
        self.assertEqual(row["model"], "gpt-5.4-nano")
        self.assertEqual(row["estimated_usd"], .405)

    def test_luna_prices_disjoint_cache_reads_and_writes(self):
        details = dict(cached_tokens=4_000, cache_write_tokens=7_000)
        usage = dict(input_tokens=12_000, input_tokens_details=details, output_tokens=1_000)
        row = expenses.receipt("gpt-5.6-luna", usage)
        self.assertEqual(row["cache_write_tokens"], 7_000)
        self.assertEqual(row["estimated_usd"], .00323)
        details["cache_write_tokens_details"] = dict(ttl_30m_tokens=3_000, ttl_12h_tokens=4_000)
        self.assertEqual(expenses.receipt("gpt-5.6-luna", usage)["estimated_usd"], .00423)
        for invalid in (7_001, 9_000, False, "private"):
            details["cache_write_tokens"] = invalid
            self.assertIsNone(expenses.receipt("gpt-5.6-luna", usage)["estimated_usd"])

    def test_luna_long_context_starts_above_the_request_threshold(self):
        for inputs, expected in ((272_000, .0556), (272_001, .1106004)):
            usage = dict(input_tokens=inputs, output_tokens=1_000)
            self.assertEqual(expenses.receipt("gpt-5.6-luna", usage)["estimated_usd"], expected)

    def test_unknown_costs_are_counted_separately(self):
        """Unknown models, tiers and incomplete or invalid counts cannot be priced."""
        self.assertEqual(expenses.summary(self.path), dict(calls=0, unpriced=0, estimated_usd=0))
        for row in (
            expenses.receipt("synthetic-private-deployment", USAGE),
            expenses.receipt(MODEL, USAGE, tier="priority"),
            expenses.receipt(MODEL, {"input_tokens": 32}),
            expenses.receipt(MODEL, dict(USAGE, input_tokens=1)),
            expenses.receipt(SPEECH, dict(input_tokens=100, output_tokens=20)),
        ):
            self.assertIsNone(row["estimated_usd"])
            expenses.append(row)
        expenses.append(expenses.receipt(MODEL, USAGE))
        self.assertEqual(expenses.summary(self.path), dict(calls=6, unpriced=5, estimated_usd=1.48125))
        self.assertEqual(expenses.summary(), expenses.summary(self.path))
        self.assertNotIn("synthetic-private", self.path.read_text())

    def test_bad_usage_cannot_leak_text_or_produce_negative_charges(self):
        """Only nonnegative numeric counters from a response can enter the ledger."""
        for bad in ("synthetic-private-usage", {"note": "synthetic-private-body"}, False, -1):
            malformed = dict(USAGE, output_tokens=bad, input_tokens_details={"cached_tokens": bad})
            row = expenses.receipt(MODEL, malformed)
            self.assertIsNone(row["estimated_usd"])
            self.assertIsNone(row["output_tokens"])
            self.assertIsNone(row["cached_tokens"])
            expenses.append(row)
        self.assertNotIn("synthetic-private", self.path.read_text())

    def test_supplied_client_preserves_existing_hooks_and_counts_searches_once(self):
        """Use the real SDK parser, including a partial response with two search calls."""
        events = []
        output = [
            dict(type="web_search_call", id=f"ws_{i}", status="completed",
                 action=dict(type="search", query="synthetic-private-query")) for i in range(2)
        ]
        output.append(dict(type="message", role="assistant", id="msg_1", content=[
            dict(type="output_text", text="synthetic-private-answer", annotations=[]),
        ]))
        body = dict(object="response", id="resp_1", status="incomplete", output=output,
                    model=MODEL, usage=USAGE, metadata={"note": "synthetic-private-note"})

        def respond(request):
            self.assertEqual(request.url.host, "meter.invalid")
            return httpx.Response(200, stream=httpx.ByteStream(json.dumps(body).encode()),
                                  headers={"content-type": "application/json",
                                           "x-test": "synthetic-private-header"})

        http = httpx.Client(transport=httpx.MockTransport(respond), event_hooks={"response": [events.append]})
        # Reusing the same HTTP client must not duplicate receipts.
        with config.create_client(http_client=http) as client, config.create_client(http_client=http):
            response = client.responses.create(model=MODEL, input="synthetic-private-prompt")
        self.assertEqual(response.output_text, "synthetic-private-answer")
        self.assertEqual(len(events), 1)
        row, = self.rows()
        self.assertEqual(row["searches"], 2)
        self.assertEqual(row["estimated_usd"], 1.50125)
        self.assertNotIn("operation", row)
        self.assertNotIn("synthetic-private", self.path.read_text())

    def test_default_client_records_failures_and_ignores_other_routes(self):
        """Do not record user input embedded in a rejection message."""
        http = httpx.Client(transport=httpx.MockTransport(
            lambda request: httpx.Response(429, json={"error": {"message": "synthetic-private-rejection"}})))
        with patch.object(config, "DefaultHttpxClient", return_value=http), config.create_client():
            http.get("https://meter.invalid/v1/models")
            http.post("https://meter.invalid/v1/responses")
        row, = self.rows()
        self.assertEqual(row["status"], 429)
        self.assertIsNone(row["estimated_usd"])
        self.assertNotIn("synthetic-private", self.path.read_text())

    def test_only_explicit_overload_and_boolean_retry_hint_are_logged(self):
        """A generic 503, bad header or compatible provider cannot establish OpenAI overload."""
        def overloaded():
            return httpx.Response(503, headers={"x-should-retry": "false", "x-request-id": "synthetic-private-id"},
                                  json={"error": {"code": "server_is_overloaded", "message": "synthetic-private"}})

        replies = iter([
            overloaded(),
            httpx.Response(503, text="synthetic-private"),
            httpx.Response(503, headers={"x-should-retry": "synthetic-private"},
                           json={"error": {"code": "synthetic-private"}}),
            overloaded(),
        ])
        http = httpx.Client(transport=httpx.MockTransport(lambda request: next(replies)))
        with config.create_client(http_client=http):
            for host in ("meter", "meter", "meter", "custom"):
                http.post(f"https://{host}.invalid/v1/responses")
        known, *others = self.rows()
        self.assertEqual(known["operation"], "responses")
        self.assertEqual(known["error_code"], "server_is_overloaded")
        self.assertIs(known["should_retry"], False)
        for row in others:
            self.assertNotIn("error_code", row)
            self.assertNotIn("should_retry", row)
        self.assertEqual(expenses.summary()["unpriced"], 4)
        self.assertNotIn("synthetic-private", self.path.read_text())

    def test_transcription_failure_is_logged_once_and_reraised(self):
        """The SDK exception supplies the same safe diagnostics as a Responses failure."""
        http = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(
            503, headers={"x-should-retry": "true"},
            json={"error": {"code": "server_is_overloaded", "message": "synthetic-private"}})))
        with config.create_client(http_client=http) as client, self.assertRaises(InternalServerError):
            expenses.transcription(client.with_options(max_retries=0), SPEECH, ("test.wav", b"synthetic-private"))
        row, = self.rows()
        self.assertEqual((row["operation"], row["status"]), ("transcription", 503))
        self.assertEqual(row["error_code"], "server_is_overloaded")
        self.assertIs(row["should_retry"], True)
        self.assertIsNone(row["estimated_usd"])
        self.assertNotIn("synthetic-private", self.path.read_text())

    def test_sdk_retry_keeps_both_returned_responses(self):
        """A rate limit contains no usage. The following reply has a price."""
        answers = iter([
            httpx.Response(429, headers={"retry-after-ms": "1"}, json={"error": {"message": "retry"}}),
            httpx.Response(200, json=dict(id="resp_2", object="response", status="completed",
                                          output=[], model=MODEL, usage=USAGE)),
        ])
        http = httpx.Client(transport=httpx.MockTransport(lambda request: next(answers)))
        with config.create_client(http_client=http) as client:
            client.responses.create(model=MODEL, input="synthetic-private-prompt")
        self.assertEqual([r["status"] for r in self.rows()], [429, 200])
        self.assertEqual(expenses.summary(), dict(calls=2, unpriced=1, estimated_usd=1.48125))

    def test_uncertain_tool_fees_and_other_providers_are_unpriced(self):
        """A compatible model ID alone does not establish a provider's prices."""
        body = dict(model=MODEL, usage=USAGE, output=[dict(type="web_search_call", status="failed")])
        http = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body)))
        with config.create_client(http_client=http):
            http.post("https://meter.invalid/v1/responses")
            body["output"] = []
            http.post("https://synthetic-private-host.invalid/v1/responses")
        self.assertEqual([r["provider"] for r in self.rows()], ["openai", "custom"])
        self.assertEqual(expenses.summary()["unpriced"], 2)
        self.assertNotIn("synthetic-private", self.path.read_text())

    def test_partial_tail_does_not_hide_the_next_charge(self):
        self.path.parent.mkdir()
        self.path.write_text('{"provider":')
        expenses.append(expenses.receipt(MODEL, USAGE))
        self.assertEqual(expenses.summary(), dict(calls=2, unpriced=1, estimated_usd=1.48125))

    def test_transcription_is_billed_once_even_without_a_response_model_name(self):
        """Separate text and speech tokens. No file, filename or transcript enters the ledger."""
        usage = dict(type="tokens", input_tokens=1000, output_tokens=200, total_tokens=1200,
                     input_token_details=dict(audio_tokens=800, text_tokens=200))

        def respond(request):
            self.assertEqual(request.url.path, "/v1/audio/transcriptions")
            return httpx.Response(200, json=dict(text="synthetic-private-transcript", usage=usage))

        http = httpx.Client(transport=httpx.MockTransport(respond))
        with config.create_client(http_client=http) as client:
            audio = ("synthetic-private-file.wav", b"synthetic-private-audio")
            self.assertEqual(expenses.transcription(client, SPEECH, audio), "synthetic-private-transcript")
        row, = self.rows()
        self.assertEqual((row["model"], row["audio_tokens"]), (SPEECH, 800))
        self.assertEqual(row["estimated_usd"], 0.00365)
        self.assertNotIn("synthetic-private", self.path.read_text())

    def test_space_and_local_opt_out_write_nothing(self):
        """Both settings suppress creation of the ledger directory itself."""
        for setting in (dict(SPACE_ID="mock-owner/mock-space"), dict(GAIA_SPEND_LOG="off")):
            with patch.dict(os.environ, setting):
                expenses.append(expenses.receipt(MODEL, USAGE))
                self.assertFalse(self.path.parent.exists())

    @unittest.skipUnless(os.name == "posix", "POSIX file modes")
    def test_private_modes(self):
        """Only the current user should be able to read new receipts."""
        expenses.append(expenses.receipt(MODEL, USAGE))
        self.assertEqual(stat.S_IMODE(self.path.parent.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        self.path.chmod(0o644)
        expenses.append(expenses.receipt(MODEL, USAGE))
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)

    @unittest.skipUnless(hasattr(os, "O_NOFOLLOW"), "Requires no-follow support")
    def test_symlink_cannot_redirect_a_receipt(self):
        """A blocked write warns without modifying the target file or failing the call."""
        self.path.parent.mkdir()
        other = self.path.parent / "other"
        other.write_text("unchanged")
        self.path.symlink_to(other)
        with self.assertWarns(RuntimeWarning):
            expenses.append(expenses.receipt(MODEL, USAGE))
        self.assertEqual(other.read_text(), "unchanged")
