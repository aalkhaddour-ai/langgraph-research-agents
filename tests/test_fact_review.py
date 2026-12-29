"""Both agents should distinguish question premises from evidence and actual gaps."""

import unittest

from gaia_agent.agents.contracts import Assessment, FactCheck
from gaia_agent.agents.review import research_candidate, review_candidate
from gaia_agent.memory.working_memory import WorkingMemory


class FactReviewTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = dict(
            question="Which route serves the only station open after midnight?",
            candidate="Blue",
            evidence=[dict(id="e1", text="Central is open until 02:00 and serves Blue.", provenance={}),
                      dict(id="e2", text="Downloaded timetable", provenance={"scope": "receipt"})],
        )

    def assess(self, *checks, sufficient=True, ids=("e1",), derived="Blue", plan=None):
        review = Assessment(fact_checks=list(checks), supporting_evidence=list(ids), support="Central fits.",
                            derived_answer=derived,
                            gaps="", contradictions="", concerns=["No other stations checked."],
                            confidence="medium", sufficient=sufficient)
        return review_candidate(review, self.snapshot, None, plan or {})

    def test_support_cannot_approve_a_different_answer_or_an_echo(self):
        fact = FactCheck(fact="Central serves Blue", basis="evidence", references=["e1"])
        for candidate, derived in [("Red", "Blue"), ("Blue", ""), ("blue", "Blue"),
                                   (self.snapshot["question"].upper().replace(" ", "  "), self.snapshot["question"])]:
            with self.subTest(candidate=candidate):
                self.snapshot["candidate"] = candidate
                result = self.assess(fact, derived=derived)
                self.assertFalse(result.sufficient)
                self.assertTrue(result.gaps)
        self.snapshot["candidate"] = "Blue"
        self.assertTrue(self.assess(fact, derived="Blue.", plan={"output_format": {"kind": "word"}}).sufficient)

    def test_web_proposal_cannot_replace_observations_computation_or_revision(self):
        memory = WorkingMemory()
        state = dict(question=self.snapshot["question"], memory=memory, attempts=[],
                     plan={"evidence_need": "content"})
        suggestion = memory.add("web_search", "Guidance", guidance=True, provenance={"proposal": "Blue"})
        self.assertFalse(research_candidate(state, suggestion))
        memory.add("retrieve_webpage", "Central serves Blue.")
        self.assertEqual(research_candidate(state, suggestion), "Blue")
        for field in [dict(method={"algorithm": "Verify"}), dict(frame_task={"unit": "stops"}),
                      dict(derivation="general_reasoning"), dict(approach="clarify")]:
            with self.subTest(field=field):
                self.assertFalse(research_candidate(dict(state, plan=field), suggestion))
        state["attempts"].append({"candidate": "Blue"})
        self.assertFalse(research_candidate(state, suggestion))

    def test_given_and_observation_suffice_despite_optional_caveat(self):
        premise = FactCheck(fact="Unique match assumed", basis="given",
                            references=["the only station open\nafter midnight"])
        match = FactCheck(fact="Central matches and serves Blue", basis="evidence", references=["e1"])
        self.assertTrue(self.assess(premise, match).sufficient)
        self.assertFalse(self.assess(premise, match, sufficient=False).sufficient)
        self.snapshot["question"] = "Prove that exactly one station is open after midnight. Which route serves it?"
        self.assertFalse(self.assess(premise, match).sufficient)

    def test_incomplete_or_conflicting_facts_override_approval(self):
        for basis, fact in [("missing", "Operating hours unknown"), ("contradicted", "Two matches"), ("missing", " ")]:
            with self.subTest(basis=basis, fact=fact):
                result = self.assess(FactCheck(fact=fact, basis=basis, references=[]))
                self.assertFalse(result.sufficient)
                self.assertTrue(result.contradictions if basis == "contradicted" else result.gaps)

    def test_every_positive_fact_needs_its_own_attribution(self):
        for basis, refs in [("given", []), ("given", ["Blue"]), ("evidence", []),
                            ("evidence", ["e3"]), ("evidence", ["e2"]), ("evidence", ["facts"])]:
            with self.subTest(basis=basis, refs=refs):
                fact = FactCheck(fact="The route is Blue", basis=basis, references=refs)
                self.assertFalse(self.assess(fact, ids=("e1", "e2")).sufficient)

    def test_current_python_facts_can_be_checked_with_their_inputs(self):
        self.snapshot.update(code="return routes[station]", facts={"station": "Central", "route": "Blue"})
        result = FactCheck(fact="Blue serves Central", basis="evidence", references=["e1", "facts"])
        self.assertTrue(self.assess(result).sufficient)

    def test_local_facts_are_not_missing_observations(self):
        self.snapshot["evidence"] = []  # No evidence IDs for a self-contained computation.
        result = FactCheck(fact="Blue serves Central", basis="evidence", references=["facts"])
        self.assertFalse(self.assess(result, ids=["facts"]).sufficient)
        self.snapshot.update(code="return routes[station]", facts={"station": "Central", "route": "Blue"})
        checked = self.assess(result, ids=["facts"])
        self.assertTrue(checked.sufficient)
        self.assertEqual(checked.supporting_evidence, [])
        self.assertFalse(self.assess(result, ids=["facts", "unknown"]).sufficient)

    def test_common_knowledge_needs_no_quote_but_cannot_replace_a_required_source(self):
        self.snapshot["evidence"] = []
        fact = FactCheck(fact="A week has seven days.", basis="common_knowledge", references=[])
        self.assertTrue(self.assess(fact, ids=[]).sufficient)
        self.assertFalse(self.assess(fact, ids=[], plan={"evidence_need": "content"}).sufficient)
        fact.references = ["fictional"]
        self.assertFalse(self.assess(fact, ids=[]).sufficient)
