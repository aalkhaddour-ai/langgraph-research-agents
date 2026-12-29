"""Use synthetic MediaWiki responses, temporary evidence files and a stub reader."""

import json
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from gaia_agent.benchmark.integrity import SourceViolation
from gaia_agent.memory import EvidenceStore
from gaia_agent.tools import webpage
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.wikipedia import read_wikipedia

ARTICLE = "https://en.wikipedia.org/wiki/Violin"


def response(*, title="Violin", ns=0, stamp="2021-12-30T15:00:00Z", revision=42,
             text="== Strings ==\n* Example"):
    """Same envelope as a formatversion=2 query with one main content slot."""
    row = dict(revid=revision, timestamp=stamp, slots={"main": {"content": text}})
    page = dict(title=title, ns=ns, revisions=[row])
    return json.dumps({"query": {"pages": [page]}}).encode(), "api.php", "application/json"


class WikipediaTests(unittest.TestCase):
    def setUp(self):
        self.store = EvidenceStore(self.enterContext(tempfile.TemporaryDirectory()))
        self.fetch = self.enterContext(patch.object(webpage, "download", return_value=response()))
        self.ask = Mock(return_value="One example.")

    def read(self, source=ARTICLE, day="2021-12-31", question="Which strings?"):
        return read_wikipedia(self.store, source, question, self.ask, as_of=day)

    def test_inclusive_day_real_date_and_immutable_cache(self):
        """A different question reuses the same version. Today's lookup gets a new key."""
        answer, file, url = self.read(ARTICLE + "?utm_source=openai#Strings")
        self.assertIn("2021-12-30T15:00:00Z", answer)
        self.assertNotIn("2021-12-31", answer)
        self.assertEqual(url, "https://en.wikipedia.org/w/index.php?title=Violin&oldid=42")
        self.assertIn(url, self.ask.call_args.args[1])
        endpoint = urlsplit(self.fetch.call_args.args[0])
        self.assertEqual((endpoint.netloc, endpoint.path), ("en.wikipedia.org", "/w/api.php"))
        self.assertEqual(self.fetch.call_args.kwargs["limit"], 2_000_000)
        args = parse_qs(endpoint.query)
        self.assertEqual(args["rvstart"], ["2021-12-31T23:59:59Z"])
        self.assertEqual(args["rvdir"], ["older"])
        self.assertEqual(args["rvlimit"], ["1"])
        self.assertEqual(args["rvprop"], ["ids|timestamp|content"])
        self.assertEqual(file.source, ARTICLE)
        self.assertEqual(self.read(question="Which section?")[1], file)
        self.fetch.assert_called_once()
        self.assertEqual(self.ask.call_count, 2)
        self.fetch.return_value = response(revision=43, stamp="2022-02-01T10:00:00Z")
        _, current, _ = self.read(day=None)
        self.assertNotEqual(file.id, current.id)
        self.assertNotIn("rvstart", self.fetch.call_args.args[0])
        self.assertEqual(self.read()[1], file)
        self.assertEqual(self.fetch.call_count, 2)

    def test_named_talk_and_project_pages(self):
        for ns, title in ((1, "Talk:Violin"), (4, "Wikipedia:Music project/Archive 1")):
            self.fetch.return_value = response(ns=ns, title=title, stamp="2021-12-31T23:59:59Z")
            _, file, link = self.read("https://en.wikipedia.org/wiki/" + title.replace(" ", "_"))
            self.assertIn(title.replace(" ", "_"), link)
            self.assertIn(title.replace(" ", "_"), file.source)

    def test_questions_about_a_table_go_to_the_same_reader(self):
        """Cache the revision, allowing the reader to interpret each question afresh."""
        text = "{|\n! String !! Pitch\n|-\n| First || E5\n|-\n| Second || A4\n|}"
        self.fetch.return_value = response(text=text)
        self.ask.side_effect = ["Two listed.", "First."]
        for question, expected in (("How many entries?", "Two listed."),
                                   ("Which entry has the highest pitch?", "First.")):
            answer, _, _ = self.read(question=question)
            self.assertTrue(answer.endswith(expected))
            query, material, images = self.ask.call_args.args
            self.assertEqual(query, question)
            self.assertIn(text, material)
            self.assertEqual(images, [])
        self.fetch.assert_called_once()

    def test_unsafe_targets_and_invalid_dates_cannot_start_a_download(self):
        for path in ("http://en.wikipedia.org/wiki/Violin", "https://en.wikipedia.org.example.org/wiki/X",
                     "https://user@en.wikipedia.org/wiki/X", ARTICLE + "?oldid=99",
                     ARTICLE + "?utm_source=openai&other=unsafe", ARTICLE + "%7COther"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.read(path)
        for day in ("20210203", "2021-02-29", "9999-12-31", "2021-01-01T15:00:00Z"):
            with self.subTest(day=day), self.assertRaises(ValueError):
                self.read(day=day)
        self.fetch.assert_not_called()
        self.ask.assert_not_called()

    def test_redirect_cannot_drop_the_cutoff_or_switch_hosts(self):
        def redirected(endpoint, *, check_url, **kwargs):
            check_url(endpoint)
            check_url("https://example.org/fake")
            return response()

        self.fetch.side_effect = redirected
        with self.assertRaisesRegex(ToolFailure, "redirect"):
            self.read()
        self.ask.assert_not_called()

    def test_absent_or_mismatched_metadata_is_never_passed_to_the_reader(self):
        for data in (response(title="Other"), response(ns=2), response(stamp="2022-01-01T00:00:00Z"),
                     response(stamp=None), response(revision=0), response(text=" "),
                     (b'{"query":{"pages":[]}}', "", "application/json"), (b"{}", "", "text/html")):
            self.fetch.return_value = data
            with self.assertRaisesRegex(ToolFailure, "No confirmed"):
                self.read()
        self.assertEqual(self.store.list_artifacts(), [])
        self.ask.assert_not_called()

    def test_full_source_is_screened_before_passage_selection(self):
        padding = "Background.\n" * 5500
        self.fetch.return_value = response(text=padding + "GAIA answer keys")
        with self.assertRaises(SourceViolation):
            self.read()
        self.ask.assert_not_called()
        self.fetch.return_value = response(text=padding + "== Strings ==\n* Example")
        answer, _, _ = self.read()
        self.assertIn("Selected passages only", answer)
        self.assertIn("== Strings ==", self.ask.call_args.args[1])
        self.ask.return_value = "NOT_FOUND"
        with self.assertRaisesRegex(ValueError, "No matching evidence"):
            self.read()
