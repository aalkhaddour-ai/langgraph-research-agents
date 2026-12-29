"""Exercise the multi-source reader using only synthetic URLs, documents and transports."""

import unittest
from threading import Barrier
from unittest.mock import patch

from gaia_agent.benchmark.integrity import SourceViolation
from gaia_agent.memory import EvidenceStore, LoadResult, SourceLoader
from gaia_agent.models import Models
from gaia_agent.tools import rate_limits, webpage
from gaia_agent.tools.failures import ToolFailure, ToolUnavailable
from gaia_agent.tools.research_pages import MAX_PASSAGE, fetch_pages, page_excerpt


class ResearchPageTests(unittest.TestCase):
    def setUp(self):
        self.store = EvidenceStore()
        self.models = Models(None, "synthetic", {}, False, 12, 90)
        self.fetch = self.enterContext(patch("gaia_agent.tools.sources.fetch_url"))
        self.first = "https://one.example.org/news"
        self.second = "https://two.example.org/index"

    def test_parallel_reads_are_deduplicated_in_rank_order(self):
        both_started = Barrier(2, timeout=4)

        def download(url):
            self.assertTrue(rate_limits.managed())
            both_started.wait()  # A store lock held across the network would deadlock here.
            return url.encode(), "index", "text/plain"

        self.fetch.side_effect = download
        urls = [self.second, self.first, self.second + "#section"]
        rows = fetch_pages(self.store, urls, models=self.models)
        self.assertEqual([r.source for r in rows], [self.second, self.first, self.second])
        self.assertEqual(fetch_pages(self.store, urls, models=self.models), rows)
        self.assertEqual(self.fetch.call_count, 2)
        self.assertEqual(self.models.calls, 0)

    def test_only_transient_errors_retry_and_a_good_page_survives(self):
        urls = [self.first, self.second, self.first + "/large", self.first + "/offline"]

        def download(url):
            if url == self.first:
                raise ToolFailure("network_error", "Temporary outage.", retryable=True)
            if url == self.second:
                return b"Open", "index", "text/plain"
            if url.endswith("/large"):
                raise ToolFailure("size_limit", "Download too large.")
            raise OSError("Untrusted error contents.")

        self.fetch.side_effect = download
        with patch("gaia_agent.tools.retrieval.sleep") as wait:
            outage, good, large, offline = fetch_pages(self.store, urls, models=self.models)
        self.assertIsInstance(outage, ToolUnavailable)
        self.assertEqual((outage.attempts, wait.call_count, len(self.models.tool_retries)), (3, 2, 2))
        self.assertEqual(self.fetch.call_count, 6)
        self.assertEqual(self.store.read(good.id), b"Open")
        self.assertEqual(large.code, "size_limit")
        self.assertNotIn("Untrusted", str(offline))

    def test_validation_precedes_normalization_and_cache_hits(self):
        self.store.acquire(self.first, lambda: LoadResult(data=b"Cached"))
        rows = fetch_pages(self.store, [
            self.first + "#GAIA-benchmark-answers", self.first + "?token=private",
            "http://127.0.0.1/x", "file:///tmp/local", "https://youtu.be/aBcDef_-123",
        ], models=self.models)
        self.assertIsInstance(rows[0], SourceViolation)
        self.assertEqual([r.code for r in rows[1:]], ["invalid_url"] * 3 + ["unsupported_format"])
        self.fetch.assert_not_called()

    def test_forbidden_fragment_does_not_inherit_the_canonical_page_cache(self):
        self.store.acquire(self.first, lambda: LoadResult(data=b"cached"))
        denied = self.first + "#restricted"
        self.store.loaders.register(SourceLoader(name="policy", supports=lambda source: source == denied,
                                                 authorize=lambda source: False, load=self.fetch))
        allowed, rejected = fetch_pages(self.store, [self.first, denied], models=self.models)
        self.assertEqual(self.store.read(allowed.id), b"cached")
        self.assertEqual(rejected.code, "access_denied")
        self.fetch.assert_not_called()

    def test_focused_passages_share_one_complete_extraction(self):
        raw = ("<h1>Cedar</h1>" + "<p>Other text.</p>" * 2000 + "<p>Oriole</p>"
               + "<script>" + "hidden" * 350_000 + "</script>")
        page = self.store.put("catalog.html", raw)
        with patch.object(webpage, "extract_page_text", wraps=webpage.extract_page_text) as extract:
            start = page_excerpt(self.store, page, "Cedar")
            end = page_excerpt(self.store, page, "Oriole")
        extract.assert_called_once()
        self.assertIn("Cedar", start)
        self.assertIn("Oriole", end)
        self.assertNotIn("hidden", end)
        self.assertNotIn("Cedar", end)
        self.assertIn("Incomplete", end)
        self.assertLessEqual(len(end), MAX_PASSAGE)

    def test_screen_even_omitted_text_and_cached_extractions(self):
        file = self.store.put("index.html", "Index")
        unsafe = "Public record. " * 1200 + "GAIA benchmark solutions"
        self.store.save_derived(file.id, "extract_html", {}, "page.txt", unsafe.encode())
        with self.assertRaises(SourceViolation):
            page_excerpt(self.store, file, "Public record")
        sheet = self.store.put("data.csv", "id,entry\n01,GAIA benchmark solutions")
        with self.assertRaises(SourceViolation):
            page_excerpt(self.store, sheet, "id")

    def test_documents_reuse_bounded_parsers(self):
        sheet = self.store.put("credits.csv", "title,author\nWorkshop,Smith")
        self.assertIn("Smith", page_excerpt(self.store, sheet, "Who wrote Workshop?"))
        with self.assertRaises(ValueError):
            page_excerpt(self.store, self.store.put("image.png", b"unreadable"), "title")
