"""Publisher credit must never substitute for the subject of a required record."""

import unittest
from unittest.mock import Mock, patch

from gaia_agent.agents.contracts import Assessment
from gaia_agent.agents.answer_selection import ReadingSelection, select_reading
from gaia_agent.agents.director import Director
from gaia_agent.agents.planning import PlanReady, record_plan
from gaia_agent.agents.planning.requirements import check_mentions, identifies_readings
from gaia_agent.agents.research.graph import Page, Result, WebResearch
from gaia_agent.agents.review.obligations import semantic_schema, verify_obligations
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import WorkingMemory
from gaia_agent.tools.contracts import SourceMatch
from tests import test_director_workflows as workflow
from tests.test_code_agent import assessment
from tests.test_publisher_identity import page


SOURCE = "the two annual reports"
QUESTION = f"Compare Summit and Lakeside for 2021. Consult {SOURCE}. Which had more rain?"
FIRST = "Summit annual 2021 report. Rainfall was 20 mm."
SECOND = "Lakeside annual 2021 report. Rainfall was 15 mm."
PUBLISHER = "Lakeside Institute"
BYLINE = "Published by " + PUBLISHER


def proposal(publisher=None):
    proposed = workflow.plan()
    proposed["outcome"]["source_mentions"] = [
        dict(name=None, task_quote=SOURCE, role="required_reading",
             records=[dict(key=station, qualifiers=["2021", "annual"], publisher=publisher)
                      for station in ("Summit", "Lakeside")])]
    return proposed


def saved_requirements(question, raw):
    state = dict(question=question, memory=WorkingMemory(), attempts=[])
    outcome = PlanReady.model_validate(raw["outcome"])
    restored = PlanReady.model_validate_json(outcome.model_dump_json())
    assert check_mentions(state, restored.source_mentions) == (outcome.source_mentions, False)
    state.update(record_plan(restored, state, []))
    required = state["requirements"]
    state.update(record_plan(PlanReady.model_validate(workflow.plan()["outcome"]), state, []))
    assert required["source_identifiers"] == state["requirements"]["source_identifiers"]
    return state["requirements"]


def links(*passages):
    return [dict(source=SOURCE, evidence_id="e1", identity_quote=quote) for quote in passages]


class PublisherAttribution(unittest.TestCase):
    def test_disconnected_spans_get_corrective_guidance_without_quoting_the_proposal(self):
        memory = WorkingMemory()
        required = saved_requirements(QUESTION, proposal())
        heading = "Summit annual 2021 report"
        reading = page(heading, "Rainfall was 20 mm.", SECOND, publisher="")
        memory.add("retrieve_webpage", reading["text"], urls=reading["urls"], provenance=reading["provenance"])
        state = dict(memory=memory, requirements=required)

        def blocker(first):
            matches = [SourceMatch(**link) for link in links(first, SECOND)]
            return Director._check_source_bindings(state, matches)

        for invalid in ("Summit annual 2021 report Rainfall was 20 mm.",
                        "Summit annual 2021 report […] Rainfall was 20 mm.", "Private invented heading"):
            message = blocker(invalid)
            self.assertIn("continuous identity_quote", message)
            self.assertIn("e1", message)
            self.assertNotIn(invalid, message)
        self.assertNotIn("continuous identity_quote", blocker("Rainfall was 20 mm."))
        self.assertIn("Empty identity_quote", blocker(""))
        self.assertFalse(blocker(heading))

    def test_source_description_can_differ_from_the_heading_without_losing_issuer_or_edition(self):
        instruction = "Use the signed inspection notice from Pine County for Lotus Trail"
        byline = "Pine County • Field Office"
        for edition in ("", "spring"):
            source = instruction + (f" for {edition}" if edition else "")
            question = source + ". Which entrance closed?"
            proposal = workflow.plan()
            proposal["outcome"]["plan"]["understanding"]["constraints"] = [source]
            record = dict(key="Lotus Trail", qualifiers=[edition] if edition else [], publisher="Pine County")
            proposal["outcome"]["source_mentions"] = [
                dict(name=None, task_quote=source, role="required_reading", records=[record])]
            state = dict(question=question, memory=WorkingMemory(), attempts=[])
            plan = PlanReady.model_validate(proposal["outcome"])
            required = record_plan(plan, state, [])["requirements"]
            self.assertIn(source, required["constraints"])
            self.assertEqual(required["source_identifiers"], {source: [record]})
            for passage, credit, expected in (
                ("Lotus Trail, spring. West entrance closed.", byline, True),
                ("Lotus Trail, autumn. East entrance closed.", byline, not edition),
                ("Lotus Trail, spring. West entrance closed.", "Maple County", False),
                ("Lilac Trail, spring. West entrance closed.", byline, False),
            ):
                with self.subTest(source=source, credit=credit, passage=passage):
                    reading = page(credit, passage, publisher=credit)
                    self.assertEqual(identifies_readings(required, source, [(reading, passage)]), expected)

    def test_credit_cannot_supply_a_missing_subject_to_any_check(self):
        required = saved_requirements(QUESTION, proposal())
        for material, expected in (((FIRST,), False), ((FIRST, FIRST), False), ((FIRST, SECOND), True)):
            with self.subTest(material=material):
                row = page(BYLINE, *material, publisher=BYLINE)
                citations = links(*material)
                memory = WorkingMemory()
                memory.add("retrieve_webpage", row["text"], urls=row["urls"], provenance=row["provenance"])
                blocker = Director._check_source_bindings(
                    dict(memory=memory, requirements=required), [SourceMatch(**link) for link in citations])
                self.assertEqual(not blocker, expected)
                if not expected:
                    self.assertIn("Lakeside", blocker)
                context = dict(requirements=required, question=QUESTION, evidence=[row])
                model = Mock()
                model.structured.return_value = ReadingSelection(
                    answer="Summit", reference="e1", quote=FIRST, source_matches=citations, basis="Higher rainfall.")
                self.assertEqual(bool(select_reading(model, context)), expected)
                checks = dict(sources=True, named_sources=True)
                schema = semantic_schema(Assessment, checks)
                verdict = schema.model_validate(dict(assessment(), supporting_evidence=["e1"], source_matches=citations))
                result = verify_obligations(verdict, dict(context, checks=checks), {})
                self.assertEqual(result.sufficient, expected)

    def test_only_a_declared_publisher_can_be_credited_apart_from_the_record(self):
        question = QUESTION + " The publisher must be Lakeside Institute."
        required = saved_requirements(question, proposal(PUBLISHER))
        for credit, allowed in ((BYLINE, True), ("Published by Lakeside Museum", False), ("", False)):
            row = page(credit, FIRST, SECOND, publisher=credit)
            self.assertEqual(identifies_readings(required, SOURCE, [(row, FIRST), (row, SECOND)]), allowed)
            self.assertFalse(identifies_readings(required, SOURCE, [(row, FIRST)]))
        # A qualifier that happens to be part of a publisher's name must still be in the actual record.
        bad = proposal(PUBLISHER)
        bad["outcome"]["source_mentions"][0]["records"][0]["qualifiers"].append("Institute")
        required = saved_requirements(question, bad)
        row = page(BYLINE, FIRST, SECOND, publisher=BYLINE)
        self.assertFalse(identifies_readings(required, SOURCE, [(row, FIRST), (row, SECOND)]))

    def test_recording_preserves_flat_identifiers_without_inventing_a_distinguishing_key(self):
        raw = workflow.plan()
        groups = [[PUBLISHER, "Summit", "2021"], ["Lakeside", "2021", PUBLISHER]]
        raw["outcome"]["source_mentions"] = [dict(name=None, role="required_reading", task_quote=SOURCE,
                                                 identifiers=terms) for terms in groups]
        required = saved_requirements(QUESTION + " Use Lakeside Institute.", raw)
        self.assertEqual(required["source_identifiers"][SOURCE], groups)
        row = page(BYLINE, FIRST, SECOND, publisher=BYLINE)
        self.assertTrue(identifies_readings(required, SOURCE, [(row, FIRST), (row, SECOND)]))
        row = page(FIRST, SECOND, publisher="")
        self.assertFalse(identifies_readings(required, SOURCE, [(row, FIRST), (row, SECOND)]))


class SharedPublisherChecks(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_both_agents_must_cite_the_second_subject_before_final_selection(self):
        row = page(BYLINE, FIRST, SECOND, publisher=BYLINE)
        url = row["urls"][0]

        def reports(research, need, **options):
            artifact = research.store.put("results.txt", row["text"])
            spans = tuple(row["provenance"]["source_spans"])
            return Result("Two reports.", [Page(url, row["text"], artifact.id, spans, BYLINE)], [url])

        for agent_class in workflow.AGENTS:
            with self.subTest(agent=agent_class.__name__), patch.object(
                    WebResearch, "run", autospec=True, side_effect=reports) as search:
                self.requests.clear()
                self.replies = [
                    proposal(PUBLISHER), workflow.action("web_search", text="Find the two reports."),
                    workflow.action("evaluate", text="Summit", source_matches=links(FIRST)),
                    workflow.action("evaluate", text="Summit", source_matches=links(FIRST, SECOND)),
                    dict(decision="keep", answer="Summit", basis="20 exceeds 15."),
                ]
                task = Task("weather", QUESTION + " The publisher must be Lakeside Institute.")
                result = agent_class(self.client, max_calls=9, answer_mode="final")(task)
                self.assertEqual(result.answer, "Summit")
                self.assertIn("Lakeside", self.requests[3][1]["notice"])
                self.assertEqual(self.requests[-1][1]["source_matches"], links(FIRST, SECOND))
                self.assertEqual(search.call_count, 1)
                self.assertFalse(self.replies)
