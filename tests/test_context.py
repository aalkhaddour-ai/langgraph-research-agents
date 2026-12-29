"""Check that shorter prompts preserve distinct facts, conflicts and recall handles."""

import json
import unittest
from copy import deepcopy
from unittest.mock import patch

from gaia_agent.memory.context import findings, plan_for_step, review_input, verdicts
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.models import Models


class ContextTests(unittest.TestCase):
    def test_follow_up_plan_keeps_source_constraints_without_repeating_the_query(self):
        lookup = dict(action="read_wikipedia", source="https://en.wikipedia.org/wiki/Moon",
                      text="Long query " * 120, as_of="2020-12-31", offset=0, video=None)
        plan = dict(approach="inspect", first_lookup=lookup, page=dict(required=True))
        projected = plan_for_step(plan)
        self.assertNotIn("Long query", str(projected))
        self.assertEqual(projected["first_lookup"]["as_of"], lookup["as_of"])
        self.assertTrue(projected["page"]["required"])
        self.assertEqual(plan["first_lookup"]["text"], "Long query " * 120)

    def test_all_frame_observations_survive_review_without_crowding_the_router(self):
        memory = WorkingMemory()
        frames = [dict(frame_id=f"clip@{i}s", seconds=i, subjects=[]) for i in range(8)]
        details = dict(provisional=True, video_passes=[dict(sampled=8)], frames=frames)
        memory.add("analyze_video", "Sampled 8 frames.", provenance=details)
        original = deepcopy(memory.view())
        self.assertEqual(findings(memory.view())[0]["provenance"],
                         {"provisional": True, "video_passes": [dict(sampled=8)]})
        review = review_input(dict(evidence=original))
        table = review["evidence"][0]["provenance"]["frames"]
        self.assertEqual([dict(zip(table["columns"], values)) for values in table["values"]], frames)
        self.assertLess(len(json.dumps(review)), len(json.dumps(original)))
        self.assertEqual(original, memory.transcript())

    def test_irregular_observations_preserve_their_individual_fields(self):
        memory = WorkingMemory()
        frames = [dict(seconds=i) for i in range(6)]
        frames[1]["note"] = "Blurry"
        memory.add("analyze_video", "Samples.", provenance=dict(frames=frames))
        original = dict(evidence=memory.transcript())
        self.assertEqual(review_input(original), original)

    def test_recalled_excerpts_reference_only_identical_proofs_in_the_same_request(self):
        memory = WorkingMemory()
        proof = dict(origin_id="file_1", content_id="1234", scope="properties")
        memory.add("reader", "Color Blue", provenance=proof)
        metadata = dict(proof, excerpt_of="e1", character_offset=6)
        memory.add("get_evidence", "Blue", provenance=metadata)
        memory.add("get_evidence", "Blue", provenance=dict(metadata, provisional=True))
        rows = memory.transcript()
        _, excerpt, changed = review_input(dict(evidence=rows))["evidence"]
        self.assertEqual(excerpt["text"], "Blue")
        self.assertEqual(excerpt["provenance"]["same_provenance_as"], "e1")
        self.assertEqual(excerpt["provenance"]["scope"], "properties")
        self.assertEqual(excerpt["provenance"]["character_offset"], 6)
        self.assertNotIn("content_id", excerpt["provenance"])
        self.assertTrue(changed["provenance"]["provisional"])
        self.assertEqual(review_input(dict(evidence=rows[1:]))["evidence"], rows[1:])

    def test_only_model_review_and_final_choice_use_references(self):
        memory = WorkingMemory()
        fact = "A sufficiently long finding repeated across two independently labelled links."
        for label in ("one", "two"):
            memory.add("web_search", fact, urls=[f"https://{label}.example"])
        memory.add("get_evidence", fact)
        context = dict(question="What happened?", evidence=memory.transcript())
        models = Models(None, "fixture", {}, False, 10, 30)
        with patch.object(models, "_parse") as capture:
            for role, final in (("answer_evaluator", False), ("final_decision", True)):
                models.structured(role, "", context, None, final=final)
                rows = json.loads(capture.call_args.args[2])["evidence"]
                self.assertEqual(rows[1]["same_text_as"], "e1")
                self.assertEqual(rows[1]["urls"], ["https://two.example"])
                self.assertEqual(rows[2]["text"], fact)
            for role in ("code_writer", "program_reviewer", "answer_evaluator"):
                models.structured(role, "", dict(context, code="return 1"), None)
                rows = json.loads(capture.call_args.args[2])["evidence"]
                self.assertEqual([r["text"] for r in rows], [fact] * 3)
        self.assertEqual(context["evidence"], memory.transcript())

    def test_only_identical_complete_findings_share_text(self):
        memory = WorkingMemory()
        fact = "Three entries were recorded on Monday."
        memory.add("read_file", fact)
        memory.add("web_search", fact, urls=["https://first.example"])
        memory.add("web_search", fact, urls=["https://second.example"])
        memory.add("web_search", "Four entries were recorded on Monday.")
        memory.add("troubleshoot", fact, guidance=True)
        memory.add("web_search", "Lookup failed.", error=dict(code="error", message="Lookup failed."))
        raw = memory.view()
        compact = findings(raw)
        self.assertEqual(raw, memory.view())
        self.assertEqual(compact[0]["text"], fact)
        self.assertTrue(compact[0]["partial"])
        self.assertEqual(compact[2]["same_text_as"], "e2")
        self.assertEqual(compact[2]["urls"], ("https://second.example",))
        self.assertIn("Four entries", compact[3]["text"])
        self.assertTrue(compact[4]["guidance"])
        self.assertEqual(json.dumps(compact[5]).count("Lookup failed."), 1)
        self.assertLess(len(json.dumps(compact)), len(json.dumps(raw)))

    def test_keep_coverage_when_model_context_is_short(self):
        memory = WorkingMemory()
        details = dict(video_passes=[dict(sampled=5, max_gap=0.4)], requested_page=True)
        memory.add("analyze_video", "Five samples.", provenance=details)
        memory.add("analyze_video", "Long source " * 25, provenance=details)
        short, = findings(memory.context.rows("director", ids={"e1"}))
        long, = findings(memory.context.rows("director", ids={"e2"}, token_budget=435))
        self.assertEqual(short["provenance"], {"requested_page": True})
        self.assertTrue(long["partial"])
        self.assertEqual(long["provenance"], details)
        self.assertEqual(memory.get("e1").provenance, details)

    def test_history_retains_candidates_and_blockers_without_replaying_old_commentary(self):
        review = dict(sufficient=False, gaps="Missing date", contradictions="Wrong year",
                      support="Unrelated background", concerns=["Already resolved"])
        attempts = [dict(candidate=name, assessment=review, step=i, evidence_ids=["e1"])
                    for i, name in enumerate(("A", "B"))]
        original = deepcopy(attempts)
        prior, current = verdicts(attempts)
        self.assertEqual(attempts, original)
        self.assertEqual(prior["candidate"], "A")
        self.assertEqual(prior["assessment"], dict(sufficient=False, gaps="Missing date",
                                                   contradictions="Wrong year"))
        self.assertEqual(current["assessment"], review)
