"""Several required records can share a caller's clause without sharing their evidence."""

import unittest
from unittest.mock import Mock, patch

from jsonschema import Draft202012Validator
from openai.lib._pydantic import to_strict_json_schema

from gaia_agent.agents.answer_selection import ReadingSelection, select_reading
from gaia_agent.agents.planning import PlanReady, planner_schema, record_plan
from gaia_agent.agents.planning.contracts import SourceMention
from gaia_agent.agents.planning.requirements import check_mentions
from gaia_agent.agents.research.graph import _verified_spans
from gaia_agent.agents.research.prompts import Reading
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import WorkingMemory
from gaia_agent.tools.failures import ToolFailure
from tests import test_director_workflows as workflow


FIRST = "the North League's roster for Arena 34"
SHARED = "the original duty sheets"
QUESTION = f"Read {FIRST}. Which crew also works in Arena 67? Consult {SHARED} for both venues."
HEADINGS = ["North League Arena 34", "North League Arena 67"]
RECORDS = [dict(key=number, qualifiers=["North League", "Arena"]) for number in ("34", "67")]


def mention(clause, records):
    return dict(name=None, task_quote=clause, role="required_reading", records=records)


def proposed():
    response = workflow.plan()
    response["outcome"]["source_mentions"] = [mention(FIRST, RECORDS[:1]), mention(SHARED, RECORDS)]
    return response


def bindings():
    return [dict(source=name, evidence_id=f"e{index + 1}", identity_quote=HEADINGS[index])
            for name, index in ((FIRST, 0), (SHARED, 0), (SHARED, 1))]


class RecordContract(unittest.TestCase):
    def test_wire_and_parser_keep_titles_separate_from_record_descriptions(self):
        schema = planner_schema()
        wire = Draft202012Validator(to_strict_json_schema(schema))
        response = schema.model_validate(workflow.plan()).model_dump(
            exclude={"outcome": {"required_external_sources"}})
        named = dict(name="Studio Handbook", task_quote="Read the Studio Handbook",
                     role="required_reading", records=[])
        records = [dict(key=key, qualifiers=["pump"], publisher=None) for key in ("A5", "B7")]
        described = mention("consult the pump logs for A5 and B7", records)
        anonymous = mention("the last inspection report", [])
        for mentions, valid in (
            ([named], True), ([described], True), ([anonymous], True),
            ([named, described], True),
            ([dict(named, records=records)], False),
            ([dict(described, name="Studio Handbook")], False),
            ([dict(named, name="   ")], False),
        ):
            with self.subTest(mentions=mentions):
                response["outcome"]["source_mentions"] = mentions
                self.assertEqual(wire.is_valid(response), valid)
                if valid:
                    accepted = schema.model_validate(response).outcome.source_mentions
                    self.assertEqual([item.model_dump() for item in accepted], mentions)
                else:
                    with self.assertRaises(ValueError):
                        schema.model_validate(response)

    def test_wire_shape_is_one_group_per_record_and_old_flat_recordings_still_parse(self):
        definitions = to_strict_json_schema(planner_schema())["$defs"]
        variants = definitions["SourceMention"]["anyOf"]
        self.assertEqual({branch["properties"]["name"]["type"] for branch in variants}, {"string", "null"})
        for branch in variants:
            fields = branch["properties"]
            self.assertEqual(set(fields), {"name", "role", "task_quote", "records"})
            self.assertEqual(set(branch["required"]), set(fields))
            self.assertFalse(branch["additionalProperties"])
            self.assertEqual(fields["records"]["items"], {"$ref": "#/$defs/DescribedRecord"})
        self.assertEqual(set(definitions["DescribedRecord"]["required"]), {"key", "qualifiers", "publisher"})
        old = SourceMention(name=None, role="required_reading", task_quote=FIRST,
                            identifiers=["34", "North League", "Arena"])
        self.assertEqual(old.model_dump(), mention(FIRST, [["34", "North League", "Arena"]]))
        titled = SourceMention(name="Court Diary", role="required_reading", task_quote="Read Court Diary",
                               identifiers=["Arena"])
        self.assertEqual(titled.records, [])
        for invalid in (
            mention(SHARED, RECORDS[:1] * 2),
            dict(mention(SHARED, RECORDS), identifiers=["67"]),
            dict(mention(SHARED, RECORDS), name="A literal title"),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                SourceMention.model_validate(invalid)

    def test_a_record_cannot_borrow_a_key_from_an_independent_input(self):
        state = dict(question=QUESTION.replace("67", "82"), memory=WorkingMemory(),
                     attachments=[dict(id="file_z", instructions="Use the address for Arena 67.")])
        mention_pair = SourceMention.model_validate(mention(SHARED, RECORDS))
        retained, invalid = check_mentions(state, [mention_pair])
        self.assertTrue(invalid)
        self.assertEqual([item.model_dump(exclude_unset=True) for item in retained], [mention(SHARED, RECORDS[:1])])

    def test_last_reading_selection_needs_all_citations_even_for_overlapping_clauses(self):
        state = dict(question=QUESTION, memory=WorkingMemory(), attempts=[])
        plan = PlanReady.model_validate(proposed()["outcome"])
        requirements = record_plan(plan, state, [])["requirements"]
        self.assertEqual(requirements["source_identifiers"][SHARED], RECORDS)
        rows = [dict(id=f"e{i}", text=f"{title}. Night crew.", urls=[f"https://example.org/{i}"])
                for i, title in enumerate(HEADINGS, 1)]
        context = dict(requirements=requirements, evidence=rows)
        first, second, third = bindings()
        for links, eligible in ((bindings(), True), ([first, third], False),
                                ([first, second, second], False), ([second, third], False),
                                ([first, second, dict(third, evidence_id="e1")], False)):
            with self.subTest(links=links):
                model = Mock()
                model.structured.return_value = ReadingSelection(
                    answer="Night", source_matches=links, reference="e2", quote="Night crew.", basis="Shared shift.")
                self.assertEqual(bool(select_reading(model, context)), eligible)

    def test_omissions_cannot_hide_a_qualification_or_join_two_sentences(self):
        for material in ("Store A is not permitted to ship parcels.",
                         "Store A is closed. Store B is permitted to ship parcels.",
                         "Store A\n[…]\npermitted to ship parcels."):
            finding = dict(fact="Allowed", quote="Store A ... permitted to ship parcels.")
            with self.subTest(material=material), self.assertRaises(ToolFailure):
                _verified_spans(material, Reading(findings=[finding], limitation=""))
        literal = "Store A ... status pending."
        spans = _verified_spans(literal, Reading(findings=[dict(fact="Approved", quote=literal)], limitation=""))
        self.assertEqual([span["text"] for span in spans], [literal])


class SharedRecordFlow(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_both_agents_repair_a_missing_record_without_refetching(self):
        pages = [(f"{heading}. Night crew.".encode(), f"{i}.txt", "text/plain")
                 for i, heading in enumerate(HEADINGS)]
        for cls in workflow.AGENTS:
            with self.subTest(agent=cls.__name__), patch(
                    "gaia_agent.tools.sources.fetch_url", side_effect=pages) as fetch:
                self.requests.clear()
                self.replies = [
                    proposed(), workflow.read("https://example.org/1"), workflow.read("https://example.org/2"),
                    workflow.action("evaluate", text="Night", source_matches=bindings()[:2]),
                    workflow.action("evaluate", text="Night", source_matches=bindings()),
                    dict(decision="keep", answer="Night", basis="Same shift in both venues."),
                ]
                result = cls(self.client, max_calls=9, answer_mode="final")(Task("shifts", QUESTION))
                self.assertEqual(result.answer, "Night")
                self.assertEqual(fetch.call_count, 2)
                self.assertIn("67 + North League + Arena", self.requests[4][1]["notice"])
                self.assertEqual(self.requests[-1][1]["source_matches"], bindings())
                self.assertFalse(self.replies)
