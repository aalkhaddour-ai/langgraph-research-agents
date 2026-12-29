"""Use synthetic time and one temporary request schedule per test."""

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from email.utils import formatdate
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

from urllib3 import HTTPResponse

from gaia_agent.tools import rate_limits, webpage
from gaia_agent.tools.failures import ToolFailure


class RateLimitsTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.db = Path(root) / "timing.sqlite3"
        self.enterContext(patch.object(rate_limits, "SCHEDULE", self.db))
        self.clock = self.enterContext(patch.object(rate_limits, "time", return_value=100.0))
        self.enterContext(patch.object(rate_limits, "monotonic", self.clock))
        self.sleep = self.enterContext(patch.object(rate_limits, "sleep", side_effect=self.advance))

    def advance(self, seconds):
        self.clock.return_value += seconds

    def test_wikipedia_editions_and_search_share_one_limit(self):
        rate_limits.wait("https://en.wikipedia.org/w/api.php?titles=PrivateQuery", 8)
        rate_limits.wait("https://wikipedia.org.example.org/", 1)
        self.sleep.assert_not_called()
        rate_limits.wait("https://de.wikipedia.org/w/rest.php/v1/search/page", 8)
        self.assertAlmostEqual(self.clock.return_value, 106.1)
        data = self.db.read_bytes()
        for field in (b"PrivateQuery", b"wikipedia.org", b"/w/api.php"):
            self.assertNotIn(field, data)

    def test_denied_destination_and_expired_budget_consume_no_slot(self):
        url = "https://en.wikipedia.org/wiki/Example"
        with patch.object(webpage.socket, "getaddrinfo", return_value=[(None,) * 4 + (("127.0.0.1", 443),)]):
            with self.assertRaisesRegex(ValueError, "public"):
                webpage.download(url, limit=1024, timeout=8)
        with rate_limits.within(100), self.assertRaises(ToolFailure):
            rate_limits.wait(url, 8)
        self.assertFalse(self.db.exists())

    def test_concurrent_workers_cannot_take_the_same_start(self):
        def reserve(_):
            try:
                rate_limits.wait("https://api.example.org/", 1)
                return "sent"
            except ToolFailure as failure:
                return failure.code

        with (patch.dict(rate_limits.PER_MINUTE, {"api.example.org": 6}),
              ThreadPoolExecutor(max_workers=4) as pool):
            self.assertCountEqual(pool.map(reserve, range(4)), ["sent"] + ["rate_limited"] * 3)
        self.sleep.assert_not_called()

    def test_deadlines_defer_long_cooldowns_without_spending_another_request(self):
        url = "https://example.org/article"
        date = formatdate(120, usegmt=True)
        self.assertEqual(rate_limits.note(url, 503, {"Retry-After": date}), 20)
        # A concurrent worker reporting a shorter cooldown cannot undo the first.
        self.assertEqual(rate_limits.note(url, 429, {"Retry-After": "1"}), 20)
        with rate_limits.within(110), self.assertRaises(ToolFailure) as error:
            rate_limits.wait(url, 30)
        self.assertEqual(error.exception.retry_after, 20)
        self.assertTrue(error.exception.retryable)
        self.sleep.assert_not_called()
        self.assertEqual(rate_limits.wait(url, 30), 10)
        self.sleep.assert_called_once_with(20)

    def test_response_status_and_wait_hints_reach_the_tool_without_a_transport_retry(self):
        pool = MagicMock()
        with patch.object(webpage, "_connection", return_value=(pool, "/")):
            for status, code, transient, wait in (
                (403, "access_denied", False, None), (404, "not_found", False, None),
                (410, "not_found", False, None), (503, "network_error", True, 45),
                (429, "rate_limited", True, 45),
            ):
                pool.urlopen.reset_mock()
                pool.urlopen.return_value = HTTPResponse(
                    body=BytesIO(), preload_content=False, status=status, headers={"Retry-After": "45"}
                )
                with self.subTest(status=status), self.assertRaises(ToolFailure) as error:
                    webpage.download(f"https://host{status}.example.org/", limit=10, timeout=8)
                failure = error.exception
                self.assertEqual((failure.code, failure.retryable, failure.retry_after), (code, transient, wait))
                pool.urlopen.assert_called_once()
        self.sleep.assert_not_called()

    def test_no_retry_after_uses_a_bounded_default(self):
        self.assertEqual(rate_limits.note("https://example.org", 429, {"Retry-After": "invalid"}), 2)
        self.assertEqual(rate_limits.note("https://en.wikipedia.org", 503, {}), 5)
