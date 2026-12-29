"""One recorded event may have zero or several findings. Only active facts support an answer."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from gaia_agent.agents.research.graph import Page
from gaia_agent.memory import EvidenceStore, LoadResult, WorkingMemory
from gaia_agent.memory.inputs import prepare_inputs
from gaia_agent.tools.contracts import ResearchStep
from gaia_agent.tools.toolbox import Toolbox
from gaia_agent.tools.storage import READ_BYTES


class RecorderTests(unittest.TestCase):
    def setUp(self):
        self.store = EvidenceStore()
        self.memory = WorkingMemory(store=self.store)
        self.recorder = self.memory.recorder
        self.box = Toolbox(self.store, Mock(), False, question="How many rows?")

    def run_tool(self, name, source="", query=""):
        return self.box.run(ResearchStep(action=name, source=source, text=query, offset=0, video=None),
                            self.memory)

    def test_receipt_without_finding_and_failure_after_a_success(self):
        file = self.store.put("list.csv", "id\none")
        receipt = self.run_tool("acquire_resource", file.id)
        self.assertEqual(receipt.status, "success")
        self.assertFalse(receipt.observation_ids)
        self.assertEqual(receipt.artifact_ids, (file.id,))
        success = self.run_tool("read_file", file.id)
        failed = self.run_tool("read_file", "file_unknown")
        self.assertTrue(failed.failed)
        self.assertFalse(failed.observation_ids or failed.artifact_ids)
        self.assertNotEqual(failed.event_id, success.event_id)
        self.assertEqual([o.id for o in self.memory.get_observations()], [success.id])
        self.assertEqual(self.memory.operations[failed.event_id], failed)

    def test_rebinding_a_local_input_cannot_inflate_progress(self):
        file = self.store.put("list.csv", "id\none")
        self.run_tool("acquire_resource", file.id)
        progress = self.memory.progress
        rebound = self.run_tool("acquire_resource", file.id)
        self.assertEqual(rebound.status, "success")
        self.assertEqual(rebound.artifact_ids, (file.id,))
        self.assertFalse(rebound.observation_ids)
        self.assertEqual(self.memory.progress, progress)

    def test_same_reading_under_a_different_goal_is_not_fresh_evidence(self):
        body = "Original receipt " * 200
        url = "https://example.org/receipts"
        self.memory.add_observation("lookup", body, urls=[url], subgoal_id="a")
        checkpoint, initial = len(self.memory.entries), self.memory.progress
        duplicate = self.memory.add_observation("lookup", body, urls=[url], subgoal_id="b")
        self.assertEqual(self.memory.progress, initial)
        self.assertEqual(self.memory.evidence_counts(checkpoint), (1, 0))
        self.assertEqual(self.memory.observations_for_subgoal("b"), [duplicate])
        self.memory.add_observation("lookup", body, urls=["https://example.org/independent"])
        self.memory.add_observation("lookup", "Corrected date", urls=[url])
        self.assertEqual(self.memory.evidence_counts(checkpoint), (3, 2))
        self.assertEqual(len(self.memory.full_history()), 4)

    def test_equal_computed_values_for_distinct_goals_do_advance_progress(self):
        for goal in ("income", "expenses"):
            self.memory.add_observation("calculate", "200", files=["file_statements"], subgoal_id=goal,
                                        provenance=dict(scope="calculation"))
        self.assertEqual(self.memory.evidence_counts(1), (2, 1))

    def test_only_compact_original_inputs_skip_the_interpretation_call(self):
        body = "å" * (READ_BYTES // 2)
        compact = self.store.put("journal.txt", body)
        large = self.store.put("appendix.txt", body + "x")
        downloaded = self.store.acquire("https://example.org/news.txt", lambda: LoadResult(
            data=b"News", name="news.txt", mime="text/plain"))
        store, _ = prepare_inputs(self.store, attachments=[compact, large, downloaded])
        models = Mock()
        models.ask.return_value = "Selected information"
        self.memory = WorkingMemory(store=store)
        self.box = Toolbox(store, models, False, question="Identify the first word.")
        result = self.run_tool("read_document", compact.id, "First word?")
        self.assertEqual(result.text, body)
        self.assertTrue(result.provenance["extracted_text"])
        self.assertNotIn("task_instruction_source", result.provenance)
        models.ask.assert_not_called()
        for item in (large, downloaded):
            with self.subTest(name=item.name):
                result = self.run_tool("read_document", item.id, "First word?")
                self.assertEqual(result.text, models.ask.return_value)
                self.assertNotIn("extracted_text", result.provenance)
                self.assertNotIn("task_instruction_source", result.provenance)
        self.assertEqual(models.ask.call_count, 2)

    def test_opaque_bytes_are_a_receipt_without_hex_or_cell_claims(self):
        file = self.store.put("workbook.xlsx", b"\x00\xff\xfe\x01")
        result = self.run_tool("read_file", file.id)
        self.assertFalse(result.evidence or result.observation_ids)
        self.assertFalse(result.coverage["complete"])
        self.assertNotIn("00fffe", str(self.memory.context.rows("director")))
        self.assertFalse(self.memory.context.rows("answer_evaluator", evidence_only=True))

    def test_multiple_pages_are_linked_to_one_search_not_its_proposal(self):
        pages = [Page(file_id=self.store.put(f"{i}.txt", str(i)).id,
                      url=f"https://example.org/{i}", text=f"row {i}") for i in (1, 2)]
        self.box.research = Mock()
        self.box.research.run.return_value = SimpleNamespace(
            summary="Read two sources", pages=pages, links=[p.url for p in pages], candidate="2")
        search = self.run_tool("web_search", query="records")
        self.assertEqual(search.observation_ids, ("e1", "e2"))
        self.assertEqual(search.artifact_ids, tuple(page.file_id for page in pages))
        self.assertEqual(self.memory.events[0].observation_ids, search.observation_ids)
        self.assertEqual([o.event_ids for o in self.memory.get_observations()], [(search.event_id,)] * 2)
        self.assertFalse(search.evidence)
        self.assertNotIn("proposal", str(self.memory.context.rows("answer_evaluator", evidence_only=True)))
        self.assertEqual(self.memory.recorder.traces[0].event_id, search.event_id)

    def test_linked_corrections_invalidate_excerpts_and_computed_results(self):
        original = self.recorder.record("read_file", "blue", source="file_card", files=["file_card"])
        self.memory.add("get_evidence", "blue", provenance={"excerpt_of": original.id})
        self.memory.add("execute_python", "2", provenance={"computation": {"inputs": ["e2"]}})
        new = self.recorder.record("analyze_image", "red", files=["file_card"], supersedes=original.id)
        self.assertEqual(self.memory.get_observation(new.id).revision, 2)
        self.assertEqual([o.id for o in self.memory.get_observations()], [new.id])
        self.assertFalse(self.memory.search("blue"))
        self.assertFalse(self.memory.get(original.id).evidence)
        self.assertEqual(len(self.memory.full_history()), 4)
        with self.assertRaises(ValueError):
            self.memory.excerpt(original.id)
        self.memory.reject_observation(new.id, "Incorrect reading")
        self.assertFalse(self.memory.context.rows("answer_evaluator", evidence_only=True))

    def test_corrections_do_not_hide_independent_conflicting_sources(self):
        a = self.recorder.record("read_file", "10", files=["first"], subgoal_id="a")
        b = self.recorder.record("read_file", "11", files=["second"], subgoal_id="b", kind="contradiction")
        self.memory.add_observation("compare", "Source conflict", event_ids=[a.event_id, b.event_id],
                                    uncertainty="Unresolved", kind="gap")
        self.assertEqual(self.memory.observations_for_subgoal("a")[0].id, a.id)
        self.assertEqual(self.memory.observations_for_source("second")[0].id, b.id)
        self.assertEqual(len(self.memory.get_observations(evidence_only=True)), 2)
        self.assertEqual(len(self.memory.get_observations([a.id, b.id])), 2)

    def test_repeated_failures_do_not_count_as_progress_and_recovery_is_linked(self):
        for _ in range(2):
            failed = self.recorder.record("read_document", "Could not parse", source="file_1",
                                          error={"code": "parse"}, subgoal_id="a")
        self.assertEqual(self.memory.progress, 0)
        self.assertEqual(len(self.memory.unresolved_issues()), 2)
        self.recorder.record("read_file", "yes", source="file_2", subgoal_id="a")
        self.assertEqual(len(self.memory.unresolved_issues()), 2)
        self.recorder.record("read_file", "no", source="file_1", subgoal_id="a")
        self.assertFalse(self.memory.unresolved_issues())
        recovery = self.memory.changes_since(failed.event_id)[1]
        self.assertIn(failed.event_id, recovery.resolves)
        self.assertNotIn("parse", str(self.memory.context.rows("director")))
        self.assertEqual(len(self.memory.full_history()), 4)

    def test_receipts_and_hypotheses_cannot_resolve_failed_content_reads(self):
        self.recorder.record("read_document", "Could not parse", source="file_card", failed=True)
        for tool, text, provenance in (
                ("inspect_file", "card.txt", {"scope": "properties"}),
                ("read_file", "hex: 00ff", {}),
                ("read_document", "First impression", {"provisional": True})):
            self.recorder.record(tool, text, provenance=provenance, source="file_card")
        guess = self.recorder.record("reader", "Potential", source="file_card", kind="hypothesis")
        self.assertFalse(guess.evidence)
        self.assertEqual(len(self.memory.unresolved_issues()), 1)
        with self.assertRaises(ValueError):
            self.recorder.assign_candidate(guess, SimpleNamespace(references=[guess.id]))
        fact = self.recorder.record("reader", "Confirmed", source="file_card")
        self.assertFalse(self.memory.unresolved_issues())
        self.memory.reject_observation(fact.id, "Recalled")
        with self.assertRaises(ValueError):
            self.recorder.assign_candidate(fact, SimpleNamespace(references=[fact.id]))

    def test_directory_result_cannot_suggest_recall_as_evidence(self):
        self.recorder.record("list_artifacts", "name " * 1500)
        row, = self.memory.context.rows("director", token_budget=600)
        self.assertTrue(row["partial"])
        self.assertNotIn("continuation", row)

    def test_a_failed_calculation_and_independent_alternative(self):
        failed = self.recorder.record("calculate", "Unsupported", error={"code": "invalid_input"})
        self.recorder.record("execute_python", "5", resolves=[failed.event_id])
        self.assertFalse(self.memory.unresolved_issues())
        self.assertEqual([o.text for o in self.memory.get_observations()], ["5"])
        with self.assertRaises(ValueError):
            self.memory.add_observation("calculate", "5", event_ids=[failed.event_id])

    def test_raw_results_share_the_authorized_store_without_becoming_sources(self):
        text = "a" * 15000 + "exact ending"
        result = self.recorder.record("read_document", text)
        observation = self.memory.get_observation(result.id)
        self.assertEqual(observation.raw_result_id, result.raw_result_id)
        self.assertEqual(self.store.read(result.raw_result_id).decode(), text)
        self.assertFalse(self.store.list_artifacts())
        self.assertEqual(self.memory.excerpt(result.id, 15000), "exact ending")
        self.assertEqual(self.memory.search("ending"), [dict(id=result.id, offset=15006)])
        with self.assertRaises(ValueError):
            self.store.acquire(result.raw_result_id)
        for tool in ("inspect_file", "read_file"):
            with self.assertRaisesRegex(ValueError, "get_evidence"):
                self.box.storage[tool].invoke({"file_id": result.raw_result_id})
