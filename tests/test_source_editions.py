"""The edition of a named work must come from the request and a matching reading."""

import unittest
from unittest.mock import Mock, patch

from gaia_agent.agents.answer_selection import ReadingSelection, select_reading
from gaia_agent.agents.planning.contracts import SourceMention
from gaia_agent.agents.planning.requirements import identifies_source, task_requirements
from gaia_agent.agents.review.obligations import unmatched_sources
from gaia_agent.benchmark.course import Task
from tests import test_director_workflows as workflow
from tests.test_director_workflows import AGENTS, action, read
from tests.test_named_sources import reading_plan


def requirements(question, *titles, previous=None):
    mentions = [SourceMention(name=title, role="required_reading", task_quote=question) for title in titles]
    plan = dict(understanding={"constraints": []}, subgoals=[], output_contract={"kind": "text"})
    return task_requirements(dict(question=question, requirements=previous), plan, 1, named_sources=mentions)


def reading(text, **provenance):
    return dict(id="e1", text=text, urls=["https://example.org/report"], provenance=provenance)


class SourceEditions(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_explicit_edition_must_match_on_both_submission_paths(self):
        title = "Atlas of Ports"
        question = f"Consult the 2024 edition of the {title}. Which port was added?"
        link = dict(source=title, evidence_id="e1")
        for agent_class in AGENTS:
            for mode in ("direct", "final"):
                for edition in ("2023", "2024"):
                    page = f"{title} ({edition} edition). Added: Westport."
                    with self.subTest(agent=agent_class.__name__, mode=mode, edition=edition), patch(
                            "gaia_agent.tools.sources.fetch_url", return_value=(page.encode(), "atlas.txt", "text/plain")):
                        self.replies = [reading_plan(title, question), read("https://example.org/report")]
                        if mode == "direct":
                            self.replies.append(action("evaluate", text="Westport", source_matches=[link]))
                        else:
                            self.replies.append(dict(answer="Westport", source_matches=[link], reference="e1",
                                                     quote="Added: Westport.", basis="Explicit entry."))
                        agent = agent_class(self.client, max_calls=4 if mode == "direct" else 3, answer_mode=mode)
                        result = agent(Task("port", question))
                        self.assertEqual(result.answer, "Westport" if edition == "2024" else "")
                        self.assertFalse(self.replies)

    def test_versions_preserved_across_replan_and_checked_against_one_literal_span(self):
        title = "Materials Guide"
        question = f'Read "{title}", version 3.2. What is the width?'
        original = requirements(question, title)
        current = requirements(question, previous=original)
        self.assertFalse(current["proof"])
        self.assertEqual(current, original)
        assessment = dict(supporting_evidence=["e1"], source_matches=[dict(source=title, evidence_id="e1")])
        for excerpt, valid in (("Materials Guide v3.2", True), ("Version 3.2 of the Materials Guide", True),
                               ("Materials Guide v3.20", False), ("Materials Guide v3.2.1", False),
                               ("Materials Guide 3.2 edition", False), ("Materials Guide. Width 3.2.", False)):
            with self.subTest(excerpt=excerpt):
                row = reading("Materials Guide version 3.2", reader_generated=True, source_spans=[dict(text=excerpt)])
                self.assertEqual(unmatched_sources(current, [row], assessment), [] if valid else [title])
        split = reading("Materials Guide v3.2", source_spans=[dict(text=title), dict(text="v3.2")])
        self.assertFalse(identifies_source(current, split, title))

    def test_only_local_qualifiers_apply_and_bare_dates_do_not_become_editions(self):
        question = ("Compare Coastal Index, 2024 edition of Shipping Register and Route List 17 "
                    "for shipments in 2023.")
        current = requirements(question, "Coastal Index", "Shipping Register", "Route List 17")
        self.assertTrue(identifies_source(current, reading("Coastal Index 2019 edition."), "Coastal Index"))
        self.assertTrue(identifies_source(current, reading("Route List 17"), "Route List 17"))
        self.assertFalse(identifies_source(current, reading("Route List 17.1"), "Route List 17"))
        for text in ("Shipping Register. Shipments in 2024.", "Shipping Register, 2024 edition of Coastal Index",
                     "Shipping Register 2022 edition. Coastal Index 2024 edition."):
            self.assertFalse(identifies_source(current, reading(text), "Shipping Register"))
        self.assertTrue(identifies_source(current, reading("Shipping Register, edition 2024"), "Shipping Register"))

    def test_optional_edition_is_not_a_requirement_on_another_reading(self):
        question = "You may read the 2nd edition of Local Accounts. Consult the 3rd edition of Local Accounts."
        current = requirements(question, "Local Accounts")
        self.assertTrue(identifies_source(current, reading("Local Accounts, edition 3."), "Local Accounts"))
        self.assertFalse(identifies_source(current, reading("Local Accounts, edition 2."), "Local Accounts"))

    def test_several_editions_can_be_covered_by_separate_readings_without_extra_links(self):
        title = "Rain Record"
        question = f"Compare the 2019 edition of {title} and the 2021 edition of {title}. Which had more rain?"
        current = requirements(question, title)
        evidence = [dict(reading(text), id=f"e{i}") for i, text in enumerate((
            "Rain Record, 2019 edition. 87 mm.", "Rain Record, 2021 edition. 92 mm.",
            "Rain Record, 2022 edition. 88 mm.", "Weather Report, 2019 edition. 44 mm."), 1)]
        for ids, valid in (([1, 2], True), ([2, 1], True), ([1], False), ([2], False), ([1, 1], False),
                           ([1, 3], False), ([4, 2], False), ([1, 2, 3], False), ([1, 2, 4], False)):
            with self.subTest(ids=ids):
                matches = [dict(source=title, evidence_id=f"e{i}") for i in ids]
                review = dict(source_matches=matches, supporting_evidence=[f"e{i}" for i in ids])
                self.assertEqual(unmatched_sources(current, evidence, review), [] if valid else [title])
                model = Mock()
                model.structured.return_value = ReadingSelection(
                    answer="2021", source_matches=matches, reference="e2", quote="2021 edition. 92 mm.",
                    basis="The second reading records more rain.")
                result = select_reading(model, dict(requirements=current, evidence=evidence))
                self.assertEqual(result is not None, valid)
