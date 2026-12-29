"""A required description may point back to identifiers elsewhere in the request."""

import unittest
from unittest.mock import patch

from gaia_agent.agents.contracts import Assessment
from gaia_agent.agents.director import Director
from gaia_agent.agents.review.obligations import semantic_schema, verify_obligations
from gaia_agent.agents.planning.requirements import identifies_readings
from gaia_agent.benchmark.course import Task
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.contracts import SourceMatch
from tests import test_director_workflows as workflow
from tests.test_code_agent import assessment


DESCRIPTION = "the original maintenance logs"
TASK = Task("equipment", f"Which crew serviced both furnace 38 and press 17? Use {DESCRIPTION}.")
FURNACE = "Furnace 38. Crew North."
PRESS = "Press 17. Crew North."


def proposed(*groups):
    response = workflow.plan()
    response["outcome"]["source_mentions"] = [
        dict(name=None, task_quote=DESCRIPTION, role="required_reading", identifiers=list(group))
        for group in groups
    ]
    return response


class DescriptorFeedback(unittest.TestCase):
    def feedback(self, quote, **metadata):
        memory = WorkingMemory()
        requirements = dict(named_sources=[DESCRIPTION], described_sources=[DESCRIPTION])
        item = memory.add("retrieve_webpage", FURNACE, urls=["https://example.org/a"], provenance=metadata)
        link = SourceMatch(source=DESCRIPTION, evidence_id=item.id, identity_quote=quote)
        return Director._check_source_bindings(dict(memory=memory, requirements=requirements), [link])

    def test_only_a_genuine_unmatched_passage_suggests_recovering_task_identifiers(self):
        feedback = self.feedback(FURNACE)
        self.assertIn("replan", feedback)
        self.assertIn("e1", feedback)
        self.assertIn("task_quote", feedback)
        for quote, metadata in (("invented content", {}), ("", {}), (FURNACE, {"scope": "search"}),
                                (FURNACE, {"reader_generated": True}), (FURNACE, {"provisional": True})):
            with self.subTest(quote=quote, metadata=metadata):
                feedback = self.feedback(quote, **metadata)
                self.assertNotIn("replan", feedback)
                self.assertNotIn("invented content", feedback)

    def test_description_with_its_own_distinctive_terms_needs_no_extra_identifiers(self):
        name = "the maintenance workshop index"
        row = dict(text="Workshop index. Annex B.", urls=["https://example.org/index"])
        self.assertTrue(identifies_readings(dict(described_sources=[name]), name, [(row, "Workshop index")]))

    def test_independent_review_distinguishes_uncited_material_from_a_real_identity_mismatch(self):
        checks = dict(sources=True, named_sources=True)
        schema = semantic_schema(Assessment, checks)
        readings = [dict(id="e1", text=FURNACE, urls=["https://example.org/a"]),
                    dict(id="e2", text=PRESS, urls=["https://example.org/b"])]
        snapshot = dict(checks=checks, evidence=readings,
                        requirements=dict(named_sources=[DESCRIPTION], described_sources=[DESCRIPTION]))
        for cited, diagnostic in ((["e1"], True), (["e2"], False)):
            with self.subTest(cited=cited):
                matches = [dict(source=DESCRIPTION, evidence_id="e1", identity_quote=FURNACE)]
                review = schema.model_validate(dict(assessment(ids=cited), source_matches=matches))
                verdict = verify_obligations(review, snapshot, {})
                self.assertFalse(verdict.sufficient)
                self.assertEqual("replan" in verdict.gaps, diagnostic)


class ReuseReadingsOnReplan(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_recover_two_record_identities_without_refetching_or_dropping_the_required_clause(self):
        links = [dict(source=DESCRIPTION, evidence_id=key, identity_quote=quote)
                 for key, quote in [("e1", FURNACE), ("e2", PRESS)]]
        for cls in workflow.AGENTS:
            with self.subTest(agent=cls.__name__), patch("gaia_agent.tools.sources.fetch_url", side_effect=[
                    (FURNACE.encode(), "first.txt", "text/plain"), (PRESS.encode(), "second.txt", "text/plain")
            ]) as fetch:
                self.requests.clear()
                self.replies = [
                    proposed(()), workflow.read("https://example.org/a.txt"), workflow.read("https://example.org/b.txt"),
                    workflow.action("evaluate", text="North", source_matches=links),
                    workflow.action("replan", text="Resolve record identities from the task."),
                    proposed(("furnace", "38"), ("press", "17")),
                    workflow.action("evaluate", text="North", source_matches=links[:1] * 2),
                    workflow.action("evaluate", text="North", source_matches=links),
                    dict(decision="keep", answer="North", basis="Each log names the same crew."),
                ]
                agent = cls(self.client, max_calls=12, answer_mode="final")
                result = agent(TASK)
                self.assertEqual(result.answer, "North")
                self.assertEqual(fetch.call_count, 2)
                self.assertEqual([kind for kind, _ in self.requests].count("Plan"), 2)
                self.assertIn("replan", self.requests[4][1]["notice"])
                self.assertIn("press + 17", self.requests[-2][1]["notice"])
                self.assertEqual(agent.last_run["requirements"]["source_identifiers"],
                                 {DESCRIPTION: [["furnace", "38"], ["press", "17"]]})
                self.assertFalse(self.replies)
