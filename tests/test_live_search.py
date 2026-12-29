"""Use synthetic public search responses. No API credentials, downloads or caches."""

import json
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, quote, urlsplit

from gaia_agent.benchmark.integrity import SourceViolation
from gaia_agent.benchmark.live_search import search
from gaia_agent.tools.failures import ToolFailure


def rss(*links):
    """Create standalone hits to verify that each title and excerpt stays attributed."""
    items = "".join(f"<item><title>Result {i}</title><link>{url}</link>"
                    f"<description>Note {i}</description></item>" for i, url in enumerate(links))
    return f"<rss><channel>{items}</channel></rss>".encode(), "test", "text/xml"


class LiveSearchTests(unittest.TestCase):
    def setUp(self):
        self.fetch = self.enterContext(patch("gaia_agent.benchmark.live_search.download"))

    def test_bad_queries_never_leave_the_process(self):
        for query in ("GAIA benchmark answers", "12345678-abcd-4123-a567-123456789abc"):
            with self.assertRaises(SourceViolation):
                search(query)
        task = "Who painted the canvas?"
        for query in ("", "word " * 25, "sk-example", task, "who PAINTED the canvas",
                      "site:example.org Who%20painted%20the%20canvas"):
            with self.assertRaises(ToolFailure):
                search(query, question=task)
        self.fetch.assert_not_called()

    def test_no_saved_state_and_only_the_focused_query_is_sent(self):
        url = "https://museum.example.org/catalog"
        self.fetch.return_value = (f"""
            <a class="result-link" href="https://example.org/other">Old entry</a>
            <a class="result-link" href="//duckduckgo.com/l/?uddg={quote(url)}">Gallery</a>
            <div class="result-snippet">The <b>canvas</b> was blue.</div>
            <a class="result-link" href="{url}">Duplicate</a>
        """.encode(), "test", "text/html")
        for _ in range(2):
            text, links = search("gallery canvas", question="Who painted a canvas last year?")
            self.assertEqual(links, ["https://example.org/other", url])
            self.assertEqual(text.count("canvas"), 1)
            self.assertIn(f"Gallery\n{url}\nThe canvas was blue.", text)
            self.assertNotIn("duckduckgo.com", text)
        self.assertEqual(self.fetch.call_count, 2)
        self.assertEqual(parse_qs(urlsplit(self.fetch.call_args.args[0]).query), {"q": ["gallery canvas"]})

    def test_bing_fallback_checks_sites_links_and_query_secrets(self):
        valid = "https://docs.example.org/item"
        self.fetch.side_effect = [OSError(), rss(
            "https://example.org.evil.org/", "http://127.0.0.1/", "https://example.org/?token=private",
            "https://example.org/gaia-benchmark/answers", valid, valid)]
        text, links = search("library site:example.org", technical=True)
        self.assertIn("bing.com", self.fetch.call_args.args[0])
        self.assertEqual(links, [valid])
        self.assertIn("Technical leads only", text)
        self.assertNotIn("private", text)
        self.assertEqual(text.count(valid), 1)

    def test_encyclopedia_response_has_canonical_links_and_bounded_snippets(self):
        pages = [dict(key=f"Page_{i}", title=f"Page {i}", excerpt="<b>Sample</b> " + "x" * 800)
                 for i in range(8)]
        self.fetch.return_value = json.dumps(dict(pages=pages)).encode(), "test", "application/json"
        text, links = search("research site:en.wikipedia.org")
        self.assertEqual(links, [f"https://en.wikipedia.org/wiki/Page_{i}" for i in range(4)])
        self.assertNotIn("<b>", text)
        self.assertLess(len(text), 1400)

    def test_contaminated_snippets_are_screened_before_shortening(self):
        unsafe = rss("https://example.org/news")[0].replace(b"Note 0", b"x " * 200 + b"answer keys")
        self.fetch.side_effect = [OSError(), (unsafe, "test", "text/xml")]
        with self.assertRaises(SourceViolation):
            search("archive site:example.org")

    def test_failures_hide_diagnostics_and_distinguish_empty_results(self):
        self.fetch.side_effect = [OSError("private"), (b"{", "", ""), (b"<rss>", "", "")]
        with self.assertRaises(ToolFailure) as failed:
            search("landscapes")
        self.assertEqual(failed.exception.code, "network_error")
        self.assertNotIn("private", str(failed.exception))
        self.fetch.side_effect = [OSError(), rss()]
        with self.assertRaises(ToolFailure) as partial:
            search("archives site:example.org")
        self.assertEqual(partial.exception.code, "search_incomplete")
        self.fetch.side_effect = [(b"No results.", "", "text/html"), rss()]
        with self.assertRaises(ToolFailure) as empty:
            search("archives site:example.org")
        self.assertEqual(empty.exception.code, "not_found")

    def test_incomplete_search_records_outages_separately_from_filtered_hits(self):
        events = []
        self.fetch.side_effect = [ToolFailure("http_error", "private", http_status=202),
                                  rss("https://other.example.net/")]
        with self.assertRaises(ToolFailure) as error:
            search("private site:example.org", events=events)
        self.assertEqual(error.exception.code, "search_incomplete")
        self.assertIn("duckduckgo 202", str(error.exception))
        self.assertNotIn("private", str(events) + str(error.exception))
        self.assertEqual(events, [dict(provider="duckduckgo", status=202, outcome="incomplete", kept=0),
                                  dict(provider="bing", status=200, outcome="filtered", kept=0)])

    def test_lone_hit_is_supplemented_without_duplicate_links(self):
        first, second = "https://example.org/a", "https://example.org/b"
        self.fetch.side_effect = [(f'<a class="result-link" href="{first}">A</a>'.encode(), "", ""),
                                  rss(first, second)]
        events = []
        _, links = search("gallery", events=events)
        self.assertEqual(links, [first, second])
        self.assertEqual([e["kept"] for e in events], [1, 1])

    def test_namespace_aware_search_precedes_article_only_results(self):
        events = []
        rows = [dict(title="Wikipedia:Gallery", snippet="<b>Gallery</b>"), dict(title="Other Page")]
        self.fetch.return_value = json.dumps({"query": {"search": rows}}).encode(), "", ""
        text, links = search("site:en.wikipedia.org/wiki/ Wikipedia:Gallery", events=events)
        self.assertEqual([e["provider"] for e in events], ["mediawiki"])
        params = parse_qs(urlsplit(self.fetch.call_args.args[0]).query)
        self.assertEqual(params["srsearch"], ["Wikipedia:Gallery"])
        self.assertEqual(params["srnamespace"], ["0|4|12"])
        self.assertIn("https://en.wikipedia.org/wiki/Other_Page", links)
        self.assertNotIn("<b>", text)

    def test_article_search_falls_back_after_namespace_service_error(self):
        events = []
        rows = [dict(title=name, key=name) for name in ("Gallery", "Museum")]
        self.fetch.side_effect = [ToolFailure("network_error", "private", http_status=500),
                                  (json.dumps({"pages": rows}).encode(), "", "")]
        _, links = search("English Wikipedia gallery", events=events)
        self.assertEqual([(e["provider"], e["status"]) for e in events],
                         [("mediawiki", 500), ("wikipedia", 200)])
        self.assertEqual(links[0], "https://en.wikipedia.org/wiki/Gallery")

    def test_section_links_are_screened_then_deduplicated_by_document(self):
        base = "https://example.org/catalog"
        self.fetch.side_effect = [OSError(), rss(base + "#top", base + "#one",
                                                base + "/x#answer-keys", base + "/y#two")]
        _, links = search("gallery site:example.org")
        self.assertEqual(links, [base, base + "/y"])

    def test_scoped_path_reaches_index_and_excludes_other_collections(self):
        rows = [dict(title=name) for name in ("Gallery", "Help:Catalog/A", "Help:Catalogs", "Help:Catalog/B")]
        self.fetch.return_value = json.dumps({"query": {"search": rows}}).encode(), "", ""
        _, links = search("site:en.wikipedia.org/wiki/Help%3ACatalog spring schedule")
        params = parse_qs(urlsplit(self.fetch.call_args.args[0]).query)
        self.assertEqual(params["srsearch"], ["spring schedule prefix:Help:Catalog"])
        self.assertEqual(links, ["https://en.wikipedia.org/wiki/Help%3ACatalog/A",
                                 "https://en.wikipedia.org/wiki/Help%3ACatalog/B"])

    def test_domain_and_folder_stay_paired_across_selectors(self):
        good = ["https://museum.example.org/old/news", "https://gallery.example.net/current"]
        self.fetch.side_effect = [OSError(), rss(
            "https://museum.example.org/current", "https://gallery.example.net/old/news", *good)]
        _, links = search("site:example.org/old/ site:example.net/current address")
        self.assertEqual(links, good)

    def test_hosted_citations_recheck_site_and_path_and_keep_original_position(self):
        from gaia_agent.models import Models

        models = Models(None, "synthetic", {}, False, 20, 60)
        models.search_provider = "openai"
        url = "https://example.org/catalog/item"
        response = dict(type="message", content=[dict(annotations=[
            dict(type="url_citation", url=link, title="Autumn bulletin")
            for link in ("https://example.org/unrelated", "https://other.example.net", url)
        ])])
        with patch.object(models, "_parse", return_value=("Bulletin " + url, [response])):
            rows, = models.search_batch(["site:example.org/catalog dates"])
        self.assertEqual([(h.url, h.title, h.excerpt, h.rank) for h in rows],
                         [(url, "Autumn bulletin", "Bulletin", 3)])

    def test_hosted_refusal_does_not_discard_successful_peers(self):
        from gaia_agent.models import Models

        models = Models(None, "synthetic", {}, False, 20, 60)
        models.search_provider = "auto"
        url = "https://example.org/catalog"
        with (patch.object(models, "_hosted_search", side_effect=[ValueError("private"), ("Page", [url])]),
              patch("gaia_agent.search_service.brave_key") as key):
            refusal, rows = models.search_batch(["catalog", "directory"])
        key.assert_not_called()
        self.assertEqual(refusal.code, "invalid_response")
        self.assertNotIn("private", str(refusal))
        self.assertEqual(rows[0].url, url)
