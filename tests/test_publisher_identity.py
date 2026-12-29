"""Document attribution and a record identifier may occupy separate source lines."""

import unittest
from unittest.mock import Mock, patch

from gaia_agent.agents.director import Director
from gaia_agent.agents.planning.requirements import identifies_readings
from gaia_agent.agents.research.graph import Page, Result, WebResearch, _verified_spans
from gaia_agent.agents.research.prompts import Reading
from gaia_agent.benchmark.course import Task
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.contracts import SourceMatch
from gaia_agent.tools.failures import ToolFailure
from tests import test_director_workflows as workflow


DESCRIPTION = "the River Institute's reports for Orchard 48 and Meadow 52"
FIRST = "Orchard-48 logged a depth of 9 metres."
SECOND = "Meadow 52 logged a depth of 6 metres."
ISSUER = "Published by River Institute"
NEED = dict(named_sources=[DESCRIPTION], described_sources=[DESCRIPTION], evidence_need="content",
            source_identifiers={DESCRIPTION: [["River Institute", "Orchard 48"], ["River Institute", "Meadow 52"]]})


def page(*parts, publisher=ISSUER):
    spans = [dict(passage=index, start=0, end=len(text), text=text) for index, text in enumerate(parts)]
    return dict(id="e1", text="\n[…]\n".join(parts), urls=["https://records.example.org/reports"],
                provenance=dict(scope="content", source_spans=spans, publisher_quote=publisher))


class PublishedRecords(unittest.TestCase):
    def test_isolated_reader_keeps_a_separate_publisher_excerpt(self):
        reader = object.__new__(WebResearch)
        reader.models = Mock()
        candidate = dict(url="https://news.example.org/log", focus="depth")
        source = Mock(id="file_x")
        for issuer, expected in ((ISSUER, ISSUER), ("Invented Institute", ""), ("", ""),
                                 ("Silver", ""), ("River Institute Orchard", "")):
            with self.subTest(issuer=issuer):
                reader.models.structured.return_value = Reading(
                    findings=[dict(fact="First depth", quote=FIRST)], limitation="", publisher_quote=issuer)
                result = reader._read_one("Measure depths", candidate, source,
                                          "Published by SilverRiver Institute\n[…]\n" + ISSUER + "\n[…]\n" + FIRST)
                self.assertEqual(result.publisher_quote, expected)
                self.assertEqual([span["text"] for span in result.source_spans],
                                 ([expected] if expected else []) + [FIRST])
        with self.assertRaises(ToolFailure):
            _verified_spans(ISSUER, Reading(findings=[], limitation="", publisher_quote=ISSUER))

    def test_two_records_in_one_document_need_two_independently_anchored_identifiers(self):
        source = page(ISSUER, FIRST, SECOND)
        links = [(source, FIRST), (source, SECOND)]
        self.assertTrue(identifies_readings(NEED, DESCRIPTION, links))
        for bad in (links[:1], [links[0]] * 2, [(source, FIRST.replace("-", " ")), links[1]],
                    [(source, ISSUER + " " + FIRST), links[1]], [links[0], (source, ISSUER)],
                    [links[0], (source, "Meadow 5")]):
            with self.subTest(bad=bad):
                self.assertFalse(identifies_readings(NEED, DESCRIPTION, bad))

    def test_a_publisher_cannot_be_borrowed_or_inferred_from_an_address(self):
        first = page(ISSUER, FIRST)
        for other in (page(SECOND), page(ISSUER, SECOND, publisher=""),
                      page("Published by a different society", SECOND),
                      page("Published by River Institutes", SECOND),
                      page(ISSUER, SECOND, publisher="Inferred publisher"),
                      page("https://river.example.org/River Institute/", SECOND, publisher="https://river.example.org/River Institute/"),
                      dict(page(ISSUER, SECOND), inactive_reason="rejected"),
                      dict(page(ISSUER, SECOND), provenance=dict(scope="receipt", publisher_quote=ISSUER))):
            with self.subTest(other=other):
                self.assertFalse(identifies_readings(NEED, DESCRIPTION, [(first, FIRST), (other, SECOND)]))

    def test_separating_publisher_and_record_must_leave_a_distinctive_record(self):
        for identifiers, publisher, quote in ((["Guild", "31"], "Guild", "Report 31."),
                                               (["Guild", "Bell 31"], "Guild", "Bell 310."),
                                               (["Guild", "Bell 31"], "Guild", "Bell 31.7."),
                                               (["Guild", "Bell 31"], "Bell 31", "Guild report."),
                                               (["Guild", "Coast", "Bell 31"], "Guild Coast", "Bell 31.")):
            with self.subTest(identifiers=identifiers):
                req = dict(source_identifiers={"the detailed note": [identifiers]})
                source = page(publisher, quote, publisher=publisher)
                self.assertFalse(identifies_readings(req, "the detailed note", [(source, quote)]))

    def test_repair_names_the_missing_terms_without_trusting_an_invented_quote(self):
        memory = WorkingMemory()
        state = dict(memory=memory, requirements=NEED)
        item = memory.add("retrieve_webpage", FIRST, urls=["https://example.org/a"],
                          provenance=page(FIRST, publisher="")["provenance"])
        links = [SourceMatch(source=DESCRIPTION, evidence_id=item.id, identity_quote=FIRST)]
        reason = Director._check_source_bindings(state, links)
        self.assertIn(item.id, reason)
        self.assertIn("River Institute", reason)
        self.assertIn("Meadow 52", reason)
        links[0] = links[0].model_copy(update={"identity_quote": "malicious text from another source"})
        self.assertNotIn("malicious text", Director._check_source_bindings(state, links))


class SharedPublisherFlow(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_both_agents_bind_two_passages_to_their_own_publisher(self):
        source = page(ISSUER, FIRST, SECOND)
        url = source["urls"][0]

        def reports(research, need, **options):
            artifact = research.store.put("notes.txt", source["text"])
            spans = tuple(source["provenance"]["source_spans"])
            return Result("Two recorded depths.", [Page(url, source["text"], artifact.id, spans, ISSUER)], [url])

        task = Task("depth", f"Use {DESCRIPTION}. Which of the two stations recorded a greater depth?")
        plan = workflow.plan()
        plan["outcome"]["source_mentions"] = [
            dict(name=None, task_quote=DESCRIPTION, role="required_reading", identifiers=terms)
            for terms in NEED["source_identifiers"][DESCRIPTION]]
        bindings = [dict(source=DESCRIPTION, evidence_id="e1", identity_quote=text) for text in (FIRST, SECOND)]
        for cls in workflow.AGENTS:
            with self.subTest(agent=cls.__name__), patch.object(
                    WebResearch, "run", autospec=True, side_effect=reports) as search:
                self.requests.clear()
                self.replies = [plan, workflow.action("web_search", text="Find the station records"),
                                workflow.action("evaluate", text="Orchard", source_matches=bindings),
                                dict(decision="keep", answer="Orchard", basis="Compare the two readings.")]
                result = cls(self.client, max_calls=10)(task)
                self.assertEqual(result.answer, "Orchard")
                self.assertEqual(self.requests[2][1]["evidence"][0]["provenance"]["publisher_quote"], ISSUER)
                self.assertEqual(search.call_count, 1)
                self.assertFalse(self.replies)
