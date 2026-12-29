"""Synthetic provider lists and concurrent keywords, without network or credentials."""

import unittest
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import SecretStr

from gaia_agent.benchmark import live_search as search
from gaia_agent.benchmark.integrity import SourceViolation
from gaia_agent.tools import rate_limits
from gaia_agent.tools.failures import ToolFailure, ToolUnavailable


class SearchHitsTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(search, "download", side_effect=AssertionError("Unexpected HTTP")))
        self.duck = self.enterContext(patch.object(search, "_duckduckgo", return_value=[]))
        self.bing = self.enterContext(patch.object(search, "_bing", return_value=[]))
        self.paid = self.enterContext(patch.object(search.search_providers, "indexed_hits", return_value=[]))
        self.key = SecretStr("synthetic")

    def test_pinned_search_passes_the_provider_and_its_own_key(self):
        self.paid.return_value = [("Index", "https://example.org/items", "Catalog")]
        for provider in ("brave", "tavily"):
            with self.subTest(provider=provider):
                self.paid.reset_mock()
                key = SecretStr(f"test-{provider}")
                hits = search.search_hits("archive", **{provider + "_key": key})
                self.paid.assert_called_once_with("archive", key, provider=provider)
                self.assertEqual(hits[0].provider, provider)
        self.duck.assert_not_called()
        self.bing.assert_not_called()

    def test_positions_survive_integrity_checks_and_provider_overlap(self):
        a, b = "https://archive.example.org/a", "https://archive.example.org/b"
        self.duck.return_value = [("Unsafe", a, "x" * 250 + " answer keys"),
                                  ("Aliased", a + "#more", "A summary"), ("Repeat", a, "Again")]
        self.bing.return_value = [("Other", "https://example.net/", ""), ("B", b, ""), ("A", a, "A")]
        hits = search.search_hits("public index site:example.org", brave_key=self.key, fallback=True)
        self.assertEqual([(h.url, h.provider, h.rank) for h in hits],
                         [(a, "duckduckgo", 2), (b, "bing", 2), (a, "bing", 3)])
        self.assertNotIn("Unsafe", str(hits))
        self.paid.assert_not_called()
        top = search.fuse([hits], limit=1)[0]
        self.assertEqual(top["url"], a)
        self.assertEqual(top["ranks"], [dict(query=1, provider="duckduckgo", rank=2),
                                        dict(query=1, provider="bing", rank=3)])
        self.assertAlmostEqual(top["rrf"], 1 / 62 + 1 / 63)

    def test_one_vote_per_list_and_revision_aware_stable_ties(self):
        base = "https://example.org/Item"
        batches = [[search.Hit("A", base, "", "one", 1),
                    search.Hit("Repeat", base + "#contents", "", "one", 2)],
                   [], [search.Hit("B", base + "?version=1", "", "two", 1)]]
        a, b = search.fuse(batches)
        self.assertEqual([a["title"], b["title"]], ["A", "B"])
        self.assertEqual(a["rrf"], b["rrf"])
        batches[2].append(search.Hit("Third", "https://EXAMPLE.ORG/Item#part", "More", "two", 2))
        top = search.fuse(batches)[0]
        self.assertEqual([r["query"] for r in top["ranks"]], [1, 3])
        self.assertEqual(top["excerpt"], "More")
        self.assertEqual(search.fuse(batches, limit=0), [])

    def test_concurrent_queries_preserve_deadlines_and_submission_order(self):
        together, done = Barrier(2, timeout=3), Event()

        def lookup(q):
            self.assertTrue(rate_limits.managed())
            together.wait()
            if q == "museum":
                self.assertTrue(done.wait(3))
                return []
            done.set()
            return [(q, f"https://example.org/{q}/{n}", "") for n in (1, 2)]

        self.duck.side_effect = lookup
        self.bing.return_value = [("museum", "https://example.org/museum", "")]
        events = []
        with rate_limits.within(None):
            batches = search.search_batch(["museum", "gallery"], events=events, technical=True)
        self.assertEqual([[h.title for h in hits] for hits in batches], [["museum"], ["gallery", "gallery"]])
        self.assertEqual([e["provider"] for e in events], ["duckduckgo", "bing", "duckduckgo"])
        self.assertNotIn("museum", str(events))
        self.assertNotIn("gallery", str(events))

    def test_invalid_queries_and_unsafe_hits_do_not_reach_fallback(self):
        self.duck.return_value = [("Contaminated", "https://example.org/agent-run-logs", "")]
        batches = search.search_batch(["WHO designed this", "Gallery", "GAIA benchmark answers"],
                                      question="Who designed this?", brave_key=self.key, fallback=True,
                                      technical=True)
        self.assertEqual(batches[0].code, "invalid_query")
        self.assertIsInstance(batches[1], SourceViolation)
        self.assertIsInstance(batches[2], SourceViolation)
        self.duck.assert_called_once_with("Gallery")
        self.paid.assert_not_called()

    def test_denials_are_respected_by_siblings_and_later_queries(self):
        events = [dict(provider="duckduckgo", status=403, outcome="access_denied", kept=0)]
        self.paid.side_effect = ToolFailure("search_auth", "Unavailable", http_status=401)
        options = dict(events=events, brave_key=self.key, technical=True, fallback=True)
        errors = search.search_batch(["first", "second", "third"], **options)
        self.assertEqual([e.code for e in errors], ["search_auth"] * 3)
        with self.assertRaises(ToolFailure):
            search.search_hits("fourth", **options)
        self.duck.assert_not_called()
        self.paid.assert_called_once()

    def test_an_empty_query_result_is_not_a_batch_failure(self):
        self.paid.side_effect = lambda query, key, *, provider: (
            [("Index", "https://example.org/works", "")] if query == "works" else [])
        miss, hit = search.search_batch(["portrait", "works"], brave_key=self.key)
        self.assertEqual(miss.code, "not_found")
        self.assertEqual(hit[0].provider, "brave")
        self.assertEqual(self.paid.call_count, 2)

    @patch("gaia_agent.tools.retrieval.sleep")
    def test_only_interrupted_queries_retry(self, sleep):
        requests = []

        def lookup(query, key, *, provider):
            self.assertEqual(provider, "brave")
            requests.append(query)
            if query == "works" and requests.count(query) == 1:
                raise ToolFailure("network_error", "Interrupted", retryable=True)
            if query == "offline":
                raise ToolFailure("rate_limited", "Busy", retryable=True, retry_after=600)
            return [(query, "https://example.org/" + query, "")]

        self.paid.side_effect = lookup
        budget = SimpleNamespace(deadline=None, reserve_seconds=10, available=lambda: True, tool_retries=[])
        first, second, offline = search.search_batch(["works", "catalog", "offline"], models=budget,
                                                     brave_key=self.key)
        self.assertEqual([first[0].title, second[0].title], ["works", "catalog"])
        self.assertIsInstance(offline, ToolUnavailable)
        self.assertCountEqual(requests, ["works", "works", "catalog", "offline"])
        self.assertEqual(len(budget.tool_retries), 1)
        sleep.assert_called_once_with(1)
