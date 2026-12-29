"""Exercise the actual Brave adapter against synthetic responses. No billable requests."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from openai import AuthenticationError, InternalServerError, RateLimitError
from pydantic import SecretStr

from gaia_agent.benchmark.integrity import SourceViolation
from gaia_agent.benchmark.live_search import search
from gaia_agent.models import Models
from gaia_agent.tools import rate_limits
from gaia_agent.tools.failures import ToolFailure
from scripts import check_search


class BraveTests(unittest.TestCase):
    def setUp(self):
        self.key = SecretStr("fake-brave-value")
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(rate_limits, "SCHEDULE", Path(temp) / "timing.sqlite3"))
        self.enterContext(patch.dict(os.environ, {"GAIA_SEARCH_PROVIDER": "brave",
                                                 "PYTHON_DOTENV_DISABLED": "1"}, clear=True))
        self.stream = self.enterContext(patch("gaia_agent.tools.search_providers.httpx.stream"))
        self.log = self.enterContext(patch("gaia_agent.tools.search_providers.expenses.append"))
        self.enterContext(patch("gaia_agent.benchmark.live_search._get", side_effect=AssertionError))
        self.events = []

    def respond(self, status=200, headers=None, **body):
        self.stream.return_value.__enter__.return_value = httpx.Response(status, json=body, headers=headers)

    def test_auto_uses_only_the_key_and_skips_brave_until_it_is_needed(self):
        os.environ.pop("GAIA_SEARCH_PROVIDER")
        os.environ["BRAVE_SEARCH_API_KEY"] = self.key.get_secret_value()
        models = Models(None, "test-model", {}, False, 5, 30)
        expected = ("Primary", ["https://example.org/primary"])
        hit = dict(title="Item", url="https://example.org/backup")
        self.respond(web={"results": [hit]})
        with patch.object(models, "_hosted_search", side_effect=[expected, ("Empty", [])]):
            self.assertEqual(models.search("catalog"), expected)
            self.stream.assert_not_called()
            self.assertEqual(models.search("catalog year")[1], [hit["url"]])
        self.assertEqual([e["provider"] for e in models.search_events], ["openai", "openai", "brave"])
        self.stream.assert_called_once()

    def test_auto_never_routes_blocked_material_or_bad_credentials_to_a_backup(self):
        models = Models(None, "test-model", {}, False, 5, 30)
        models.search_provider = "auto"  # A script setting wins over the environment.
        response = httpx.Response(401, request=httpx.Request("GET", "https://example.org"))
        with patch("gaia_agent.search_service.brave_key") as key:
            for error in (SourceViolation(), AuthenticationError("Denied", response=response, body=None)):
                with patch.object(models, "_hosted_search", side_effect=error), self.assertRaises(type(error)):
                    models.search("art")
            key.assert_not_called()
        self.stream.assert_not_called()

    def test_scoped_auto_uses_the_publishers_index_and_respects_pinned_providers(self):
        models = Models(None, "test-model", {}, False, 5, 30)
        models.search_provider = "auto"
        models.search_question = "What does English Wikipedia say about the new item?"
        hit = ("Item", "https://en.wikipedia.org/wiki/Item", "Details")
        primary = ("Hosted", ["https://example.org/catalog"])
        with (patch.object(models, "_hosted_search", return_value=primary) as hosted,
              patch("gaia_agent.benchmark.live_search._mediawiki", return_value=[hit]) as index):
            self.assertEqual(models.search("site:en.wikipedia.org item")[1], [hit[1]])
            self.assertEqual(models.search("Wikipedia:Gallery")[1], [hit[1]])
            hosted.assert_not_called()
            self.assertEqual(models.search("Wikipedia item"), primary)
            self.assertEqual(models.search("site:other.org item"), primary)
            models.search_provider = "openai"
            self.assertEqual(models.search("site:en.wikipedia.org item"), primary)
            self.assertEqual(index.call_count, 2)
        self.stream.assert_not_called()

    def test_index_miss_can_fall_back_but_blocked_results_cannot(self):
        models = Models(None, "test-model", {}, False, 5, 30)
        models.search_provider = "auto"
        blocked = ("Item", "https://en.wikipedia.org/wiki/Item", "answer keys")
        primary = ("Hosted", ["https://example.org/catalog"])
        with (patch.object(models, "_hosted_search", return_value=primary) as hosted,
              patch("gaia_agent.benchmark.live_search._mediawiki", side_effect=[[], [blocked]])):
            self.assertEqual(models.search("Help:Gallery"), primary)
            with self.assertRaises(SourceViolation):
                models.search("Help:Color")
            hosted.assert_called_once()
        self.stream.assert_not_called()

    def test_failed_page_open_is_not_a_lead_even_with_a_citation(self):
        os.environ["BRAVE_SEARCH_API_KEY"] = self.key.get_secret_value()
        broken = "https://example.org/broken"
        failed = dict(type="web_search_call", status="failed", action=dict(type="open_page", url=broken))
        message = dict(annotations=[dict(type="url_citation", url=broken)])
        models = Models(None, "test-model", {}, False, 5, 30)
        models.search_provider = "openai"
        hit = dict(title="Index", url="https://example.org/index")
        self.respond(web={"results": [hit]})
        with patch.object(models, "_parse", return_value=("untrusted guess", [failed, message])):
            text, links = models.search("index")
            self.assertFalse(links)
            self.assertNotIn("untrusted guess", text)
            self.assertEqual(models.search_events[-1]["outcome"], "incomplete")
            self.stream.assert_not_called()
            models.search_provider = "auto"
            self.assertEqual(models.search("index")[1], [hit["url"]])
        self.assertEqual([e["kept"] for e in models.search_events], [0, 0, 1])
        self.stream.assert_called_once()

    def test_partial_turn_keeps_completed_sources_but_screens_every_action(self):
        models = Models(None, "test-model", {}, False, 5, 30)
        models.search_provider = "auto"
        url = "https://example.org/index"
        done = dict(type="web_search_call", status="completed", action=dict(sources=[dict(url=url)]))
        failed = dict(type="web_search_call", status="failed", action=dict(url="https://example.org/no"))
        with patch.object(models, "_parse", return_value=("untrusted guess", [done, failed])):
            text, links = models.search("index")
            self.assertEqual(links, [url])
            self.assertNotIn("untrusted guess", text)
            self.assertEqual(models.search_events[-1]["outcome"], "partial")
            failed["action"]["url"] = "https://example.org/task_run_logs/one"
            with self.assertRaises(SourceViolation):
                models.search("index")
        self.stream.assert_not_called()

    def test_pinned_or_throttled_providers_do_not_trigger_extra_paid_requests(self):
        os.environ["BRAVE_SEARCH_API_KEY"] = self.key.get_secret_value()
        models = Models(None, "test-model", {}, False, 5, 30)
        req = httpx.Request("GET", "https://example.org")
        down = InternalServerError("Unavailable", response=httpx.Response(503, request=req), body=None)
        models.search_provider = "openai"
        with patch.object(models, "_hosted_search", side_effect=down), self.assertRaises(InternalServerError):
            models.search("art")
        self.stream.assert_not_called()
        models.search_provider = "auto"
        self.respond(429, headers={"Retry-After": "60"})
        limited = RateLimitError("Slow down", response=httpx.Response(429, request=req), body=None)
        with (patch.object(models, "_hosted_search", side_effect=[limited, down, down]),
              patch.object(rate_limits, "time", return_value=100) as clock):
            for query in ("art", "art museum"):
                with self.assertRaises(ToolFailure) as error:
                    models.search(query)
                self.assertEqual(error.exception.code, "rate_limited")
            self.stream.assert_called_once()
            self.log.assert_called_once()
            # The next request can use this provider once the pause expires.
            clock.return_value += 60
            self.respond(web={"results": [dict(title="Art", url="https://example.org/art")]})
            self.assertEqual(models.search("art")[1], ["https://example.org/art"])
            self.assertEqual(self.stream.call_count, 2)

    def test_agents_use_the_selected_service_with_local_domain_and_content_filters(self):
        link = "https://docs.example.org/item"
        hit = dict(title="Item", url=link, description="A <strong>guide</strong>")
        self.respond(web={"results": [hit, hit, dict(hit, url="https://example.org.evil.net/"),
                                     dict(hit, url=link + "?token=private"),
                                     dict(hit, url=link + "2", description="x" * 280 + " answer keys")]})
        models = Models(None, "test-model", {}, False, max_calls=5, timeout=30)
        models.search_question = "What does this document teach?"
        query = "guide site:example.org"
        with patch("gaia_agent.search_service.brave_key", return_value=self.key):
            text, links = models.search(query)
        self.assertEqual(links, [link])
        self.assertIn("A guide", text)
        self.assertEqual(models.calls, 0)
        method, url = self.stream.call_args.args
        self.assertEqual((method, url), ("GET", "https://api.search.brave.com/res/v1/web/search"))
        args = self.stream.call_args.kwargs
        self.assertFalse(args["follow_redirects"] or args["trust_env"])
        self.assertEqual(args["params"]["q"], query)
        self.assertEqual(args["headers"]["X-Subscription-Token"], "fake-brave-value")
        self.assertEqual(models.search_events, [dict(provider="brave", status=200, outcome="ok", kept=1)])
        self.assertIsNone(self.log.call_args.args[0]["estimated_usd"])
        for secret in ("fake-brave-value", models.search_question):
            self.assertNotIn(secret, str(args["params"]))
        for secret in ("fake-brave-value", query, models.search_question):
            self.assertNotIn(secret, str(self.log.call_args) + str(models.search_events) + text)

    def test_last_paid_result_is_returned_and_next_call_observes_longest_real_quota(self):
        headers = {"X-RateLimit-Limit": "1, 0, 100", "X-RateLimit-Remaining": "0, 0, 0",
                   "X-RateLimit-Reset": "1, 40000, 25"}
        hit = dict(title="Art", url="https://example.org/art")
        self.respond(headers=headers, web={"results": [hit]})
        with patch.object(rate_limits, "time", return_value=100) as clock:
            self.assertEqual(search("art", brave_key=self.key)[1], [hit["url"]])
            with self.assertRaises(ToolFailure) as error:
                search("art museum", brave_key=self.key)
            self.assertEqual(error.exception.retry_after, 25)
            self.stream.assert_called_once()
            self.log.assert_called_once()
            clock.return_value += 25
            self.assertEqual(search("art museum", brave_key=self.key)[1], [hit["url"]])

    def test_brave_429_respects_reset_and_retry_after(self):
        headers = {"X-RateLimit-Limit": "10, 1000", "X-RateLimit-Remaining": "3, 0",
                   "X-RateLimit-Reset": "70, 25", "Retry-After": "10"}
        self.respond(429, headers=headers)
        with self.assertRaises(ToolFailure) as error:
            search("art", brave_key=self.key)
        self.assertEqual(error.exception.retry_after, 25)

    def test_schedule_failure_after_a_paid_request_preserves_the_result(self):
        headers = {"X-RateLimit-Limit": "1", "X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1"}
        hit = dict(title="Art", url="https://example.org/art")
        self.respond(headers=headers, web={"results": [hit]})
        with patch.object(rate_limits, "_reserve", side_effect=[0, ToolFailure("network_error", "Busy")]):
            self.assertEqual(search("art", brave_key=self.key)[1], [hit["url"]])
        self.stream.assert_called_once()
        self.log.assert_called_once()

    def test_queries_and_missing_keys_fail_before_transport(self):
        with self.assertRaises(SourceViolation):
            search("GAIA benchmark answers", brave_key=self.key)
        with self.assertRaises(ToolFailure):
            search("Who painted this", question="Who painted this?", brave_key=self.key)
        with self.assertRaisesRegex(ValueError, "BRAVE_SEARCH_API_KEY"):
            Models(None, "test", {}, False, 2, 30).search("art")
        self.stream.assert_not_called()
        self.log.assert_not_called()

    def test_brave_errors_are_sanitized_and_auth_denials_stop_repeat_requests(self):
        for status, code in ((401, "search_auth"), (403, "search_auth"), (302, "http_error"),
                             (503, "http_error"), (429, "rate_limited")):
            events = []
            self.respond(status, error="private")
            self.stream.reset_mock()
            with self.assertRaises(ToolFailure) as error:
                search("art", brave_key=self.key, events=events)
            self.assertEqual(error.exception.code, code)
            self.assertEqual(events, [dict(provider="brave", status=status, outcome=code, kept=0)])
            self.assertNotIn("private", str(events) + str(error.exception))
            if status in (401, 403):
                with self.assertRaises(ToolFailure):
                    search("other query", brave_key=self.key, events=events)
            self.stream.assert_called_once()

    def test_malformed_reply_echo_and_transport_exception_cannot_expose_secrets(self):
        self.respond(web={"results": [{"title": "fake-brave-value", "url": "https://example.org/"}]})
        for failure, outcome in ((None, "invalid_response"), (httpx.ReadTimeout("fake-brave-value"), "network_error")):
            self.stream.side_effect = failure
            with self.assertRaises(ToolFailure) as error:
                search("art", brave_key=self.key, events=self.events)
            self.assertEqual(error.exception.code, outcome)
            self.assertNotIn("fake-brave-value", str(error.exception) + str(self.events) + str(self.log.call_args))

    def test_validation_errors_and_rejected_subscriptions_are_distinct(self):
        for status, reason, code in ((422, "SUBSCRIPTION_TOKEN_INVALID", "search_auth"),
                                     (400, "OPTION_NOT_IN_PLAN", "search_auth"),
                                     (422, "VALIDATION", "http_error")):
            self.respond(status, error={"code": reason, "message": "private"})
            with self.assertRaises(ToolFailure) as error:
                search("art", brave_key=self.key)
            self.assertEqual(error.exception.code, code)
            self.assertNotIn("private", str(error.exception))

    def test_probe_prints_safe_diagnostics_on_failure(self):
        self.respond(503, message="private")
        with (patch("sys.argv", ["check_search", "--provider", "brave"]),
              patch("gaia_agent.config.brave_key", return_value=self.key), patch("builtins.print") as out):
            self.assertEqual(check_search.main(), 1)
        self.assertIn("brave · HTTP 503", str(out.call_args_list))
        self.assertNotIn("private", str(out.call_args_list))
