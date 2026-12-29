"""Trace from a caller's description to the original passage without guessing a title."""

import unittest
from unittest.mock import patch

from gaia_agent.agents.planning import PlanReady, record_plan
from gaia_agent.agents.planning.contracts import SourceMention
from gaia_agent.agents.planning.requirements import annotate_titles, check_mentions, identifies_readings
from gaia_agent.agents.research.graph import _verified_spans
from gaia_agent.agents.research.prompts import Reading
from gaia_agent.agents.review.obligations import unmatched_sources
from gaia_agent.benchmark.course import Task
from gaia_agent.memory.citations import literal_texts
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.failures import ToolFailure
from tests import test_director_workflows as workflow
from tests.test_director_workflows import AGENTS, action, plan


def mention(clause, *identifiers):
    return dict(name=None, task_quote=clause, role="required_reading", identifiers=list(identifiers))


def record(question, mentions):
    state = dict(question=question, memory=WorkingMemory(), attempts=[])
    proposal = PlanReady.model_validate(dict(plan()["outcome"], source_mentions=mentions))
    state.update(record_plan(proposal, state, []))
    return state


def reading(text, evidence_id="e1"):
    return dict(id=evidence_id, urls=[f"https://example.org/{evidence_id}"], text=text)


class PassageIdentity(unittest.TestCase):
    def test_title_hints_only_mark_citable_literal_titles_on_the_projected_row(self):
        source = "Factory Manual"
        description = "the safety memorandum"
        required = dict(named_sources=[source, description], described_sources=[description])
        row = reading("Factory Manual. See the safety memorandum.")
        self.assertEqual(annotate_titles(required, row)["matching_titles"], {source: []})
        self.assertNotIn("matching_titles", row)
        for changes in (dict(partial=True), dict(inactive_reason="replaced"), dict(urls=[]),
                        dict(kind="hypothesis"), dict(text="Factory Manuals"),
                        dict(provenance=dict(provisional=True)), dict(provenance=dict(scope="workspace_output")),
                        dict(provenance=dict(reader_generated=True)),
                        dict(provenance=dict(source_spans=[dict(text="The safety memorandum.")])),
                        dict(provenance=dict(scope="search"))):
            with self.subTest(changes=changes):
                projected = annotate_titles(required, dict(row, **changes))
                self.assertNotIn("matching_titles", projected)

    def test_title_hints_cannot_survive_clipping_or_confer_coverage_of_another_edition(self):
        source = "Village Gazette"
        required = dict(named_sources=[source], source_qualifiers={source: ["edition 2", "edition 4"]})
        row = reading("Minutes of the meeting. " * 400 + "Village Gazette edition 4")
        annotated = annotate_titles(required, dict(row, provenance={}))
        self.assertEqual(annotated["matching_titles"], {source: ["edition 4"]})
        self.assertFalse(identifies_readings(required, source, [(annotated, "")]))
        memory = WorkingMemory()
        shortened = memory.context._shorten(annotated, "director", "gpt-4o", 190, False)
        self.assertTrue(shortened["partial"])
        self.assertNotIn("matching_titles", shortened)
        self.assertIn("matching_titles", annotated)

    def test_isolated_reader_keeps_the_heading_and_fact_in_separate_original_passages(self):
        header = "Lake Survey, revision 13"
        excerpt = "Depth was 81 metres."
        page = header + "\nNavigation\n[…]\n" + excerpt
        data = dict(findings=[dict(fact="depth", quote=excerpt)], limitation="")
        for identity, wanted in ((header, [header, excerpt]), ("Lake Survey, revision 1", [excerpt]),
                                 ("Lake Survey, revision 13 Depth", [excerpt]), (excerpt, [excerpt])):
            with self.subTest(identity=identity):
                spans = _verified_spans(page, Reading(**data, identity_quote=identity))
                self.assertEqual(list(literal_texts(dict(provenance=dict(source_spans=spans)))), wanted)
                self.assertEqual(spans[-1]["passage"], 1)
        with self.assertRaises(ToolFailure):
            _verified_spans(page, Reading(identity_quote=header, findings=[], limitation=""))

    def test_grouped_description_preserves_the_distinguishing_identifiers_on_replan(self):
        clause = "the two original registers"
        state = record(f"Compare Bay ward 27 and Dune ward 81. Use {clause}.", [
            mention(clause, "Bay", "27"), mention(clause, "Dune", "81")])
        state.update(record_plan(PlanReady.model_validate(plan()["outcome"]), state, []))
        requirements = state["requirements"]
        self.assertEqual(requirements["source_identifiers"], {clause: [["Bay", "27"], ["Dune", "81"]]})
        first = reading("Bay civic roll 27. Local officer N.")
        second = reading("Dune civic roll 81. Local officer N.", "e2")
        links = [(first, "Bay civic roll 27"), (second, "Dune civic roll 81")]
        for readings, valid in ((links, True), (links[::-1], True), (links[:1], False),
                                ([links[0], links[0]], False), ([links[0], (second, "")], False),
                                ([*links, (reading("Other directory."), "Other directory.")], False),
                                ([links[0], (second, "Dune civic roll 8")], False)):
            with self.subTest(readings=readings):
                self.assertEqual(identifies_readings(requirements, clause, readings), valid)

    def test_descriptions_cannot_borrow_identifiers_from_another_question_or_invented_text(self):
        title = "the latest inspection log"
        state = dict(question=f"Use {title} for tank 304.", attempts=[], memory=WorkingMemory())
        for part in ("30", "building", "304.8", "", "https://example.org/tank"):
            candidate = SourceMention(**mention(title, part))
            self.assertEqual(check_mentions(state, [candidate]), ([], True))
        candidate = SourceMention(**mention(title, "tank", "304"))
        self.assertEqual(check_mentions(state, [candidate]), ([candidate], False))

    def test_number_in_a_description_remains_mandatory_even_if_omitted_from_the_identifiers(self):
        name = "the East arm survey of zone 49"
        state = record("Consult " + name, [mention(name, "East", "survey")])
        row = reading("East survey results for zone 490")
        self.assertFalse(identifies_readings(state["requirements"], name, [(row, row["text"])]))

    def test_numeric_scope_can_span_distinct_readings_but_not_omit_an_explicit_identifier(self):
        clause = "the reports for North 17 and South 32"
        state = record("Compare " + clause, [mention(clause, "North", "17"), mention(clause, "South", "32")])
        north = reading("North 17 capacity fell to 9%.")
        south = reading("South 32 capacity reached 50%.", "e2")
        links = [dict(source=clause, evidence_id=row["id"], identity_quote=row["text"]) for row in (north, south)]
        assessment = dict(source_matches=links, supporting_evidence=["e1", "e2"])
        self.assertEqual(unmatched_sources(state["requirements"], [north, south], assessment), [])
        changed = dict(south, text="South 320 capacity reached 50%.")
        self.assertEqual(unmatched_sources(state["requirements"], [north, changed], assessment), [clause])
        self.assertEqual(unmatched_sources(state["requirements"], [north, south],
                                           dict(assessment, supporting_evidence=["e1"])), [clause])


class RepairCitations(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_empty_identity_quote_gets_specific_feedback_and_reuses_the_reading(self):
        name = "the operating bulletin from the foundry"
        question = "Which shift closes early? Use " + name + " for unit 45."
        proposed = plan()
        proposed["outcome"]["source_mentions"] = [mention(name, "foundry", "45")]
        heading = "Foundry unit 45"
        link = dict(source=name, evidence_id="e1")
        with patch("gaia_agent.tools.sources.fetch_url",
                   return_value=(b"Foundry unit 45. Early closure for shift Z.", "hours.txt", "text/plain")) as fetch:
            for cls in AGENTS:
                with self.subTest(agent=cls.__name__):
                    fetch.reset_mock()
                    self.requests.clear()
                    self.replies = [proposed, workflow.read("https://example.org/hours.txt"),
                                    action("evaluate", text="Z", source_matches=[link]),
                                    action("evaluate", text="Z", source_matches=[dict(link, identity_quote=heading)]),
                                    dict(decision="keep", answer="Z", basis="Shift specified in the source.")]
                    agent = cls(self.client, max_calls=7)
                    result = agent(Task("hours", question))
                    self.assertEqual(result.answer, "Z")
                    self.assertIn("identity_quote", self.requests[3][1]["notice"])
                    self.assertIn("e1", self.requests[3][1]["notice"])
                    self.assertEqual(fetch.call_count, 1)
                    self.assertFalse(self.replies)

    def test_literal_source_hints_point_to_matching_readings_without_switching_a_citation(self):
        title = "Island timetable"
        question = "Use the Island timetable edition 6 to find the evening pier."
        proposed = plan()
        proposed["outcome"]["source_mentions"] = [
            dict(name=title, role="required_reading", task_quote="Use the Island timetable edition 6")]
        pages = [(b"Island timetable edition 60. Pier P.", "old.txt", "text/plain"),
                 (b"Evening crossing. Pier P.", "short.txt", "text/plain"),
                 (b"Island timetable edition 6. Evening departures use pier P.", "current.txt", "text/plain")]
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__), patch(
                    "gaia_agent.tools.sources.fetch_url", side_effect=pages) as fetch:
                self.requests.clear()
                self.replies = [proposed, *(workflow.read("https://example.org/" + filename)
                                           for _, filename, _ in pages),
                                action("evaluate", text="P", source_matches=[dict(source=title, evidence_id="e2")]),
                                action("evaluate", text="P", source_matches=[dict(source=title, evidence_id="e3")]),
                                dict(decision="keep", answer="P", basis="Evening service in latest schedule.")]
                agent = cls(self.client, max_calls=9, answer_mode="final")
                self.assertEqual(agent(Task("commute", question)).answer, "P")
                initial = self.requests[4][1]["evidence"]
                matched = {row["id"]: row["matching_titles"] for row in initial if row.get("matching_titles")}
                self.assertEqual(matched, {"e3": {title: ["edition 6"]}})
                self.assertIn("matching_titles", self.requests[5][1]["notice"])
                self.assertEqual(self.requests[6][1]["source_matches"], [dict(source=title, evidence_id="e3")])
                self.assertEqual(fetch.call_count, 3)
                self.assertFalse(self.replies)
