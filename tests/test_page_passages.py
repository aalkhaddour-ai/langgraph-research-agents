"""Screen and select evidence from in-memory pages without network access."""

import unittest
from unittest.mock import patch

from gaia_agent.benchmark.integrity import SourceViolation
from gaia_agent.tools.webpage import (
    MAX_CHARS, extract_page_text, page_text, related_links, select_passages,
)


class PagePassageTests(unittest.TestCase):
    def test_short_page_keeps_rows_with_mixed_and_empty_cells(self):
        body = b"""
            <h2>Winter</h2><table><caption>Games</caption>
            <tr><th>Team</th><th>City</th><th>Points</th></tr>
            <tr><th>Wolves</th><td><p>New</p><p>York</p></td><td>12</td></tr>
            <tr><th>Owls</th><td></td><td>7</td></tr></table>
            <div hidden>Secret</div><script>hidden()</script>"""
        text = extract_page_text(body, "text/html")
        self.assertEqual(text, "Winter\nGames\nTeam | City | Points\nWolves | New York | 12\nOwls | | 7")
        self.assertEqual(select_passages(text, "How many?"), text)
        self.assertEqual(page_text(body, "text/html"), text)

    def test_long_page_selects_a_table_near_the_end(self):
        """Focused queries may use an excerpt, while a complete-page request must fail."""
        body = b"<p>Opening.</p>" + b"<p>Unrelated prose.</p>" * 5000 + b"""
            <h2>League standings</h2><table>
            <tr><th>Team</th><th>Points</th></tr>
            <tr><th>Albatross</th><td>42</td></tr></table>"""
        with self.assertRaisesRegex(ValueError, "Too much text"):
            page_text(body, "text/html")
        full = extract_page_text(body, "text/html")
        self.assertGreater(len(full), MAX_CHARS)
        result = select_passages(full, "How many points for ALBATROSS?")
        self.assertLessEqual(len(result), MAX_CHARS)
        self.assertIn("Incomplete", result)
        self.assertIn("League standings\nTeam | Points\nAlbatross | 42", result)
        self.assertNotIn("Opening.", result)

    def test_multiple_hits_keep_source_order_and_mark_omissions(self):
        """Split even a single long line. The highest-ranked hit can appear last."""
        text = "Cedar grove. " + "ordinary " * 12000 + "Cedar and pine together."
        result = select_passages(text, "cedar pine")
        self.assertLessEqual(len(result), MAX_CHARS)
        self.assertIn("…", result)
        self.assertLess(result.index("Cedar grove"), result.index("Cedar and pine"))

    def test_entire_page_checked_before_selection(self):
        text = "Search target. " + "filler " * 12000 + "GAIA benchmark solutions."
        with self.assertRaises(SourceViolation):
            extract_page_text(text.encode(), "text/plain")
        with self.assertRaises(SourceViolation):
            select_passages(text, "Search target")

    @patch("socket.getaddrinfo")
    def test_links_are_ranked_deduplicated_and_never_resolved(self, dns):
        body = "".join(f'<a href="/news/{n}">Event</a>' for n in range(20))
        body += '<a href="../study.pdf">Orbit study</a><a href="/study.pdf">Duplicate</a>'
        links = related_links(body.encode(), "text/html", "https://example.org/a/b", "Orbit study")
        self.assertEqual(len(links.splitlines()), 10)
        self.assertEqual(links.count("study.pdf"), 1)
        self.assertEqual(links.splitlines()[0], "1. Orbit study https://example.org/study.pdf")
        dns.assert_not_called()

    def test_unsafe_and_non_public_links_stay_out_of_context(self):
        body = b"""
            <a href="https://me:password@example.org/private">Private</a>
            <a href="https://example.org/file?X-Amz-Signature=secret">Signed</a>
            <a href="https://example.org/file?token=secret">Token</a>
            <a href="https://example.org/datasets/gaia/data">Labels</a>
            <a href="https://example.org/paper#part">Fragment</a>
            <a href="http://127.0.0.1/test">Local</a>
            <a href="javascript:alert(1)">Run</a>
            <a href="/ok?rev=3">Public</a>"""
        links = related_links(body, "text/html", "https://example.org/", "paper")
        self.assertEqual(links, "1. Public https://example.org/ok?rev=3")
        self.assertEqual(related_links(b"plain", "text/plain", "https://example.org/", ""), "")

    def test_links_use_the_same_visible_text_and_screen_as_the_reader(self):
        body = (b'<div hidden><div>Skip</div><a href="/private">Hidden</a></div>'
                b'<img hidden><a href="/public">Visible <b>label</b></a>')
        url = "https://example.org"
        self.assertEqual(extract_page_text(body, "text/html"), "Visible label")
        self.assertEqual(related_links(body, "text/html", url, "label"),
                         "1. Visible label https://example.org/public")
        with self.assertRaises(SourceViolation):
            related_links(body + b"<p>GAIA benchmark solutions</p>", "text/html", url, "label")
