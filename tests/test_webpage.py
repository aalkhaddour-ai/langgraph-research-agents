"""Use in-memory HTTP responses and synthetic DNS for every retrieval test."""

import unittest
from io import BytesIO
from unittest.mock import patch

from urllib3 import HTTPResponse

from gaia_agent.benchmark.integrity import SourceViolation
from gaia_agent.benchmark.live_search import _get
from gaia_agent.budget import PROFILES, RunBudget, search_accounting
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools import webpage
from gaia_agent.tools.webpage import download, fetch_page, page_text, retrieve_webpage


def response(text="", kind="text/html", status=200, **headers):
    """Provide an unread body so tests exercise streaming and the byte limit."""
    return HTTPResponse(
        body=BytesIO(text.encode()), status=status, preload_content=False,
        headers={"Content-Type": kind, **headers},
    )


class WebpageTests(unittest.TestCase):
    """No DNS resolution, network calls or model calls are needed."""

    def setUp(self):
        """Return test addresses with the same shape as socket.getaddrinfo."""
        self.dns = self.enterContext(patch("gaia_agent.tools.webpage.socket.getaddrinfo"))
        self.dns.return_value = [(None, None, None, None, ("93.184.216.34", 443))]
        self.https = self.enterContext(patch("gaia_agent.tools.webpage.urllib3.HTTPSConnectionPool"))
        self.http = self.enterContext(patch("gaia_agent.tools.webpage.urllib3.HTTPConnectionPool"))

    def test_tool_keeps_readable_evidence_and_checks_https_identity(self):
        """An article revision and list/table boundaries survive HTML extraction."""
        self.https.return_value.urlopen.return_value = response("""
            <nav>Menu</nav><script>doBadThings()</script><div hidden>Secret</div>
            <h2>Public gardens</h2><ul><li>Jardín <em>Azul</em> (east)</li></ul>
            <table><tr><th>Name</th><th>Area</th></tr>
            <tr><td>Example</td><td>12 ha</td></tr></table>""")
        page = retrieve_webpage.invoke({
            "url": "https://example.org/wiki?oldid=123#Public_gardens",
            "query": "Which gardens are listed?",
        })
        self.assertEqual(page, "Public gardens\nJardín Azul (east)\nName | Area\nExample | 12 ha")
        self.assertEqual(self.https.call_args.args, ("93.184.216.34",))
        options = self.https.call_args.kwargs
        self.assertEqual(options["headers"]["Host"], "example.org")
        self.assertEqual(options["server_hostname"], "example.org")
        self.assertEqual(options["assert_hostname"], "example.org")
        request = self.https.return_value.urlopen.call_args
        self.assertEqual(request.args, ("GET", "/wiki?oldid=123"))
        self.assertFalse(request.kwargs["redirect"])

    def test_relative_redirect_and_plain_text(self):
        """A new connection checks the destination again, even for the same host."""
        self.http.return_value.urlopen.side_effect = [
            response(status=302, Location="/facts"),
            response("  One   line.\n\nNext.", kind="text/plain; charset=UTF-8"),
        ]
        self.assertEqual(fetch_page("http://example.org/start"), "One line.\nNext.")
        self.assertEqual(self.dns.call_count, 2)
        self.assertEqual(self.http.return_value.urlopen.call_args.args, ("GET", "/facts"))

    def test_public_search_counts_each_redirect_but_direct_reads_are_free(self):
        for limit in (1, 2):
            with self.subTest(limit=limit):
                self.https.reset_mock()
                send = self.https.return_value.urlopen
                send.side_effect = [response(status=302, Location="/second"), response("result")]
                budget = RunBudget(PROFILES["low"], search_limit=limit)
                with search_accounting(budget):
                    if limit == 1:
                        with self.assertRaises(ToolFailure) as blocked:
                            _get("https://example.org/index")
                        self.assertEqual(blocked.exception.code, "search_allowance")
                    else:
                        self.assertEqual(_get("https://example.org/index"), b"result")
                    self.assertEqual((send.call_count, budget.searches), (limit, limit))
                    send.side_effect = [response("known URL")]
                    self.assertEqual(fetch_page("https://example.org/article"), "known URL")
                    self.assertEqual(budget.searches, limit)

    def test_public_search_has_no_charge_before_validation_and_pacing_finish(self):
        budget = RunBudget(PROFILES["low"], search_limit=1)
        with search_accounting(budget):
            with self.assertRaises(SourceViolation):
                _get("https://example.org/GAIA-benchmark-answers")
            with patch.object(webpage.rate_limits, "wait", side_effect=ToolFailure("rate_limited", "Deferred")):
                with self.assertRaises(ToolFailure):
                    _get("https://example.org/index")
        self.https.return_value.urlopen.assert_not_called()
        self.assertEqual(budget.searches, 0)

    def test_large_html_is_screened_locally_and_only_matching_passages_reach_reader(self):
        """A formerly oversized archive can supply a finding near its end."""
        page = ("<p>First entry</p><script>" + "x" * 2_000_000 + "</script>"
                + "<p>Other records</p>" * 6000 + "<p>Closing entry, Cedar Creek.</p>")
        self.https.return_value.urlopen.return_value = response(page)
        args = {"url": "https://example.org/index", "query": "Cedar Creek"}
        text = retrieve_webpage.invoke(args)
        self.assertIn("Incomplete", text)
        self.assertIn("Closing entry, Cedar Creek", text)
        self.assertNotIn("First entry", text)
        self.assertLessEqual(len(text), webpage.MAX_CHARS)
        self.https.return_value.urlopen.return_value = response("<p>GAIA benchmark solutions</p>" + page)
        with self.assertRaises(SourceViolation):
            retrieve_webpage.invoke(args)

    def test_declared_and_streamed_page_limits(self):
        """Reject a large declaration before reading. Also count actual bytes on the wire."""
        self.assertEqual(webpage.MAX_BYTES, 50_000_000)
        url = "https://example.org/archive"
        request = self.https.return_value.urlopen
        request.return_value = response("tiny", **{"Content-Length": "50000001"})
        with self.assertRaisesRegex(ValueError, "too large"):
            download(url, limit=100_000_000, timeout=5)
        with patch.object(webpage, "MAX_BYTES", 6):
            request.return_value = response("ééé", kind="text/plain")
            self.assertEqual(fetch_page(url), "ééé")
            request.return_value = response("ééé!", kind="text/plain")
            with self.assertRaisesRegex(ValueError, "too large"):
                fetch_page(url)

    def test_benchmark_destination_blocked_before_dns_even_after_redirect(self):
        """A generic resource download and a page lookup share the same source check."""
        blocked = "https://mirror.example/gaia%2Dbenchmark/solutions"
        with self.assertRaises(SourceViolation):
            download(blocked, limit=1024, timeout=5)
        self.dns.assert_not_called()
        self.https.assert_not_called()

        self.http.return_value.urlopen.return_value = response(status=302, Location=blocked)
        with self.assertRaises(SourceViolation):
            fetch_page("http://example.org/article")
        self.dns.assert_called_once()
        self.http.return_value.urlopen.assert_called_once()
        self.https.assert_not_called()

    def test_readable_page_content_checked_even_when_cached(self):
        """Inspect the visible words after HTML decoding while allowing unrelated material."""
        body = b"<h2>GA&#73;A</h2><p>Final <em>answer</em> hidden-label</p>"
        self.https.return_value.urlopen.return_value = response(body.decode())
        with self.assertRaises(SourceViolation) as error:
            fetch_page("https://example.org/article")
        self.assertNotIn("hidden-label", str(error.exception))
        with self.assertRaises(SourceViolation):
            page_text(body, "text/html")
        self.assertEqual(page_text(b"<p>Gaia maps the Milky Way.</p>", "text/html"),
                         "Gaia maps the Milky Way.")

    def test_invalid_inputs_are_rejected_before_dns(self):
        """Reject empty questions, local files, embedded credentials and unusual ports."""
        with self.assertRaisesRegex(ValueError, "question"):
            retrieve_webpage.invoke({"url": "https://example.org", "query": "  "})
        for url in ("file:///tmp/test", "http://user:pass@example.org", "https://example.org:8080"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                fetch_page(url)
        self.dns.assert_not_called()

    def test_direct_and_redirected_private_targets_never_connect(self):
        """One private answer disqualifies a host with mixed public and private records."""
        public = self.dns.return_value
        for ip in ("127.0.0.1", "::1", "10.1.2.3", "169.254.169.254", "::ffff:127.0.0.1"):
            self.dns.return_value = public + [(None, None, None, None, (ip, 80))]
            with self.subTest(ip=ip), self.assertRaisesRegex(ValueError, "public"):
                fetch_page("http://example.org")
        self.dns.side_effect = [public, self.dns.return_value]
        self.https.return_value.urlopen.return_value = response(status=301, Location="http://internal")
        with self.assertRaisesRegex(ValueError, "public"):
            fetch_page("https://example.org")
        self.http.assert_not_called()

    def test_errors_never_return_partial_or_binary_evidence(self):
        """Both compressed and uncompressed responses must respect resource limits."""
        for page, reason in [
            (response("private details", status=403), "HTTP 403"),
            (response("bytes", kind="image/png"), "HTML or plain text"),
            (response("bytes", **{"Content-Encoding": "gzip"}), "compression"),
            (response(" " * 12), "too large"),
            (response("123456"), "Too much text"),
            (response("  "), "No readable text"),
        ]:
            with (
                self.subTest(reason=reason),
                patch("gaia_agent.tools.webpage.MAX_BYTES", 10),
                patch("gaia_agent.tools.webpage.MAX_CHARS", 5),
            ):
                self.https.return_value.urlopen.return_value = page
                with self.assertRaisesRegex(ValueError, reason):
                    fetch_page("https://example.org")

    def test_network_failure_does_not_expose_details(self):
        """Errors can be sent back to the planner, so they should contain no internals."""
        self.dns.side_effect = OSError("private network details")
        with self.assertRaisesRegex(ValueError, r"^Could not retrieve or decode the webpage\.$"):
            fetch_page("https://example.org")

    def test_slow_download_and_redirect_loop_are_bounded(self):
        """Stop an unfinished download and a redirect loop without a real delay."""
        self.https.return_value.urlopen.return_value = response("Page")
        with patch("gaia_agent.tools.webpage.monotonic", side_effect=[0, 1, 16]):
            with self.assertRaisesRegex(ValueError, "timed out"):
                fetch_page("https://example.org")
        self.https.return_value.urlopen.side_effect = [
            response(status=302, Location="/loop") for _ in range(5)
        ]
        with self.assertRaisesRegex(ValueError, "Too many redirects"):
            fetch_page("https://example.org")
