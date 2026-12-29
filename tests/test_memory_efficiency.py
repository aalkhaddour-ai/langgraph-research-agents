"""Role budgets, complete evidence recovery and query scoping without network access."""

import unittest
from unittest.mock import Mock, patch

from gaia_agent.memory import ContextConfig, WorkingMemory
from gaia_agent.memory.summaries import Excerpts, LineSelection


class MemoryEfficiencyTests(unittest.TestCase):
    def test_director_subtracts_current_schema_and_prompt_before_projection(self):
        from gaia_agent.agents.director import Director
        from gaia_agent.budget import RunBudget, PROFILES

        memory = WorkingMemory(context=ContextConfig(default_capacity=12000, output_tokens=1000))
        memory.add("lookup", "The agreement allows ten days.")
        director = Director(Mock(budget=RunBudget(PROFILES["low"])),
                            Mock(allow_code=False, searches=[], read_limits={}))
        state = dict(question="What is the deadline?", memory=memory, attempts=[])
        context = director._context(state, "director", instructions="Review", schema={})
        self.assertEqual(context["evidence"][0]["id"], "e1")
        for field in ("instructions", "schema", "notice"):
            arguments = {"instructions": "Review", "schema": {}, field: "X" * 14000}
            if field == "notice":
                state["notice"] = arguments.pop(field)
            limited = director._context(state, "director", **arguments)
            self.assertEqual(limited["evidence"][0]["omitted_records"], 1)
        self.assertEqual(memory.get_observation("e1").text, "The agreement allows ten days.")

    def test_duplicate_pressure_keeps_distinct_facts_and_provenance(self):
        memory = WorkingMemory()
        facts = [label * 95 for label in "ABC"]
        for number, text in enumerate([*facts, *([facts[-1]] * 12)]):
            memory.add("lookup", text, files=[f"file_{number}"], provenance={"row": number})
        rows = memory.context.findings("director")
        self.assertEqual({row.get("text") for row in rows if "text" in row}, set(facts))
        self.assertEqual([row["id"] for row in rows], [e.id for e in memory.entries])
        self.assertEqual(rows[-1]["same_text_as"], "e3")
        self.assertEqual(rows[-1]["files"], ("file_14",))
        self.assertEqual(rows[-1]["provenance"], {"row": 14})

    def test_failures_do_not_displace_supporting_evidence_for_review(self):
        memory = WorkingMemory()
        original = [str(n) * 90 for n in range(3)]
        for text in original:
            memory.add("reader", text)
        for _ in range(6):
            memory.add("lookup", "timeout " * 11, error={"code": "timeout"})
        memory.add("troubleshoot", "technical advice", guidance=True)
        rows = memory.context.rows("director")
        self.assertEqual(rows[3]["error"]["code"], "timeout")
        self.assertTrue(rows[-1]["guidance"])
        self.assertEqual(memory.context.rows("answer_evaluator"), rows[:3])
        self.assertEqual([row["text"] for row in memory.transcript()], [e.text for e in memory.entries])

    def test_delegates_receive_only_selected_ids_before_sizing(self):
        memory = WorkingMemory()
        for number in range(7):
            memory.add("reader", str(number) * 95)
        memory.add("lookup", "error", failed=True)
        memory.add("troubleshoot", "guidance", guidance=True)
        selected = {"e9", "e8", "e7", "e1", "unknown"}
        rows = memory.context.rows("researcher", ids=selected)
        self.assertEqual([r["id"] for r in rows], ["e1", "e7", "e8", "e9"])
        self.assertEqual(rows[0]["text"], "0" * 95)
        self.assertFalse(rows[0]["partial"])
        self.assertEqual(memory.context.rows("answer_evaluator", ids=selected), rows[:2])
        self.assertEqual(memory.context.rows("researcher", ids=set()), [])

    def test_multiple_pages_continue_without_reconstructing_individual_records(self):
        memory = WorkingMemory()
        for number in range(7):
            memory.add("reader", str(number) * 100)
        seen = []
        cursor = 0
        while cursor is not None:
            page = memory.context.page("researcher", token_budget=750, cursor=cursor)
            self.assertLessEqual(page.tokens_used, page.token_budget)
            seen.extend(row["id"] for row in page.rows)
            if page.omitted_ids:
                self.assertEqual(page.rows[-1]["omitted_records"], len(page.omitted_ids))
            cursor = page.next_cursor
        self.assertCountEqual(seen, [record.id for record in memory.get_observations()])

    def test_repeated_raw_result_is_read_once_per_search_and_distinct_suffixes_survive(self):
        memory = WorkingMemory()
        texts = ["x" * 15000 + " first"] * 8 + ["x" * 15000 + " second"]
        for text in texts:
            memory.add("reader", text)
        with patch.object(memory.store, "read", wraps=memory.store.read) as read:
            self.assertEqual(memory.search("second"), [{"id": "e9", "offset": 15001}])
            self.assertEqual(read.call_count, 2)
        self.assertEqual([item.text for item in memory.full_history()], texts)
        self.assertFalse(any(row["partial"] for row in memory.transcript()))

    def test_casefold_expansions_report_original_character_offsets(self):
        memory = WorkingMemory()
        for prefix in ("Straße ", "İstanbul ", "oﬃce " * 100):
            memory.add("reader", prefix + "Résumé")
        memory.add("lookup", "Résumé", failed=True)
        memory.add("troubleshoot", "Résumé", guidance=True)
        hits = memory.search("RÉSUMÉ")
        self.assertEqual(len(hits), 3)
        for hit in hits:
            self.assertEqual(memory.excerpt(hit["id"], hit["offset"], 6), "Résumé")
        self.assertEqual(memory.search("ss"), [{"id": "e1", "offset": 4}])

    def test_excerpts_have_distinct_coverage_even_when_text_matches(self):
        memory = WorkingMemory()
        for tool in ("reader", "read_file", "get_evidence", "read_file"):
            memory.add(tool, "x" * 90)
        self.assertEqual([r["partial"] for r in memory.transcript()], [False, True, True, True])
        self.assertTrue(all("text" in row for row in memory.context.findings("director")))

    def test_summary_is_scoped_grounded_budgeted_and_not_a_complete_read(self):
        models = Mock(overrides={}, default="fixture")
        models.available.return_value = True
        models.structured.return_value = Excerpts(passages=["Amount 2.75 USD", "invented"])
        memory = WorkingMemory(models=models, question="How much is owed?")
        raw = "Transaction history. " * 1000 + "Amount 2.75 USD"
        item = memory.add("read_document", raw, files=["file_a"], uncertainty="Provisional")
        for role in ("director", "planner"):
            row, = memory.context.rows(role, token_budget=650)
            self.assertEqual(row["text"], "Amount 2.75 USD")
            self.assertTrue(row["partial"])
            self.assertTrue(row["text_truncated"])
            self.assertNotIn("coverage", row)
            self.assertEqual(row["continuation"]["source"], item.id)
            self.assertEqual(row["uncertainty"], "Provisional")
            self.assertEqual(row["files"], ("file_a",))
        models.structured.assert_called_once()
        self.assertEqual(models.structured.call_args.args[0], "summarizer")
        self.assertEqual(models.structured.call_args.args[2]["data"], raw)
        self.assertEqual(item.text, raw)

    def test_selected_lines_survive_final_selection_without_another_request(self):
        models = Mock(overrides={}, default="fixture", role_options={})
        models.available.return_value = True
        models.structured.return_value = LineSelection(lines=[74, 1, 0, 1000, 74, 3])
        raw = "Audit report\r\n\r\n" + "Station A · normal pressure\r\n" * 71 + "Station B · warning ‘low’"
        memory = WorkingMemory(models=models, question="Identify warnings")
        item = memory.add("read_document", raw)
        for role in ("director", "researcher", "final_decision"):
            row, = memory.context.rows(role, token_budget=750)
            self.assertEqual(row["text"], "Audit report\n…\nStation A · normal pressure\n…\nStation B · warning ‘low’")
            self.assertTrue(row["partial"])
            self.assertEqual(row["continuation"]["source"], item.id)
        models.structured.assert_called_once()
        self.assertEqual(models.structured.call_args.args[2]["lines"]["74"], "Station B · warning ‘low’")
        self.assertEqual(item.text, raw)

    def test_final_selection_cannot_start_a_new_summary(self):
        models = Mock(overrides={}, default="fixture", role_options={})
        memory = WorkingMemory(models=models, question="Identify warnings")
        memory.add("read_document", "Station A · nominal\n" * 500)
        row, = memory.context.rows("final_decision", token_budget=700)
        self.assertTrue(row["partial"])
        models.structured.assert_not_called()

    def test_follow_up_cannot_displace_a_previous_finding(self):
        models = Mock(overrides={}, default="fixture", role_options={})
        models.available.return_value = True
        models.structured.return_value = LineSelection(lines=[1, 2])
        memory = WorkingMemory(models=models, question="Did every inspection pass?")
        first = memory.add("read_document", "Initial inspection\nValve failed\n" + "Normal\n" * 800)
        first_page = memory.context.page("researcher", token_budget=3000)
        self.assertIn("Valve failed", first_page.rows[0]["text"])
        later = memory.add("read_document", "Second inspection\nValve passed\n" + "Normal\n" * 325)
        for role in ("researcher", "director", "delegated_researcher", "final_decision"):
            with self.subTest(role=role):
                priority = [later.id, first.id] if role == "final_decision" else []
                page = memory.context.page(role, token_budget=3000, priority_ids=priority)
                self.assertEqual(page.omitted_ids, ())
                self.assertEqual([row["id"] for row in page.rows], [first.id, later.id])
                self.assertIn("Valve failed", page.rows[0]["text"])
                self.assertIn("Valve passed", page.rows[1]["text"])
                self.assertLessEqual(page.tokens_used, page.token_budget)
        self.assertEqual(models.structured.call_count, 2)
        # A scoped request should have room for the original, unchanged report.
        single, = memory.context.rows("final_decision", ids=[later.id], token_budget=3000)
        self.assertEqual(single["text"], later.text)
        self.assertFalse(single["partial"])
        self.assertEqual(models.structured.call_count, 2)

    def test_share_only_current_citations_and_keep_pagination_when_space_is_tight(self):
        memory = WorkingMemory()
        early = memory.add("reader", "North record. " * 480)
        recent = memory.add("reader", "South record. " * 220)
        refs = [recent.id, early.id]
        page = memory.context.page("final_decision", token_budget=4200, priority_ids=refs)
        self.assertEqual([row["id"] for row in page.rows], [early.id, recent.id])
        self.assertTrue(all(row["partial"] for row in page.rows))
        small = memory.context.page("final_decision", token_budget=600, priority_ids=refs)
        self.assertEqual([row["id"] for row in small.rows], [recent.id])
        self.assertLessEqual(small.tokens_used, small.token_budget)
        self.assertEqual(small.omitted_ids, (early.id,))
        self.assertEqual(small.next_cursor, 1)
        memory.reject_observation(early.id, "Superseded")
        remaining, = memory.context.rows("final_decision", token_budget=4200, priority_ids=refs)
        self.assertEqual(remaining["text"], recent.text)

    def test_complete_readings_that_fit_together_are_not_shortened(self):
        models = Mock(overrides={}, default="fixture", role_options={})
        models.available.return_value = True
        models.structured.return_value = Excerpts(passages=["Warranty expired."])
        memory = WorkingMemory(models=models, question="What is under warranty?")
        earlier = memory.add("reader", "Warranty expired. " + "A" * 2100)
        memory.context.page("director", token_budget=600)
        current = memory.add("reader", "Warranty renewed. " + "B" * 5000)
        page = memory.context.page("director", token_budget=8000)
        self.assertEqual([row["text"] for row in page.rows], [earlier.text, current.text])
        self.assertLessEqual(page.tokens_used, page.token_budget)
        models.structured.assert_called_once()

    def test_short_excerpt_with_large_attribution_cannot_hide_its_source(self):
        models = Mock(overrides={}, default="fixture", role_options={})
        models.available.return_value = True
        models.structured.return_value = LineSelection(lines=[2])
        memory = WorkingMemory(models=models, question="Did the permit expire?")
        earlier = memory.add_observation("reader", "Record A\nExpired in May\n" + "Terms\n" * 900,
                                         provenance={"layout": "A" * 9000})
        memory.context.page("researcher", token_budget=3500)
        recall = memory.add_observation("get_evidence", "Record A", provenance=dict(
            earlier.provenance, excerpt_of=earlier.id, character_offset=0))
        latest = memory.add_observation("reader", "Renewal application pending.")
        for role in ("researcher", "director", "final_decision"):
            page = memory.context.page(role, token_budget=3500)
            self.assertLessEqual(page.tokens_used, page.token_budget)
            self.assertEqual([r["id"] for r in page.rows], [earlier.id, recall.id, latest.id])
            self.assertEqual(page.rows[0]["text"], "Expired in May")
            self.assertEqual(page.rows[1]["provenance"]["excerpt_of"], earlier.id)
            self.assertTrue(page.rows[1]["partial"])
        models.structured.assert_called_once()

    def test_old_pages_do_not_bury_primary_findings_or_the_current_page(self):
        models = Mock(overrides={}, default="fixture", role_options={})
        models.available.return_value = True
        models.structured.return_value = LineSelection(lines=[1, 2])
        memory = WorkingMemory(models=models, question="How did the shipment change?")
        details = dict(layout="x" * 8000)
        line = "Return processed after dispatch. " + "A" * 500
        first = memory.add_observation("reader", "Prior manifest\n" + line + "\nparcel\n" * 1400,
                                       provenance=details)
        memory.context.page("director", token_budget=4200)
        later = memory.add_observation("reader", "Updated manifest. " + "B" * 420)
        for i in range(5):
            page = memory.add_observation("get_evidence", str(i) * 950,
                                          provenance=dict(details, excerpt_of=first.id, character_offset=950 * i))
        for role in ("director", "researcher", "delegated_researcher", "final_decision"):
            result = memory.context.page(role, token_budget=4200)
            rows = {r["id"]: r["text"] for r in result.rows}
            self.assertIn(line, rows[first.id])
            self.assertEqual(rows[later.id], later.text)
            self.assertEqual(rows[page.id], page.text)
            self.assertLessEqual(result.tokens_used, result.token_budget)
            self.assertCountEqual([*rows, *result.omitted_ids], [r.id for r in memory.entries])
        models.structured.assert_called_once()

    def test_invalid_line_selection_uses_grounded_fallback(self):
        models = Mock(overrides={}, default="fixture", role_options={})
        models.structured.return_value = LineSelection(lines=[0, -1, 9999])
        memory = WorkingMemory(models=models, question="Find basalt")
        memory.add("extract", "granite\n" * 400 + "basalt")
        row, = memory.context.rows("researcher", token_budget=650)
        self.assertIn("basalt", row["text"])
        self.assertTrue(row["partial"])

    def test_no_model_capacity_still_preserves_late_information(self):
        models = Mock(overrides={}, default="fixture")
        models.available.return_value = False
        memory = WorkingMemory(models=models, question="Invoice amount?")
        item = memory.add("reader", "notes " * 5000 + "Invoice amount 3.125 USD")
        short, = memory.context.rows("director", token_budget=700)
        self.assertIn("3.125 USD", short["text"])
        self.assertTrue(short["partial"])
        models.structured.assert_not_called()
        self.assertEqual(memory.excerpt(item.id, 30000), "Invoice amount 3.125 USD")

    def test_per_model_context_counts_schema_instructions_inputs_and_output(self):
        config = ContextConfig(role_tokens={"planner": 1200}, model_tokens={"tiny": 1500}, output_tokens=300)
        memory = WorkingMemory(context=config, question="Choose")
        memory.add("reader", "data" * 200)
        page = memory.context.page("planner", model="tiny", instructions="x" * 200, schema={"key": "y" * 75},
                                   attachments=[{"label": "z" * 100}], other_inputs={"plan": "w" * 100})
        self.assertLess(page.token_budget, 750)
        self.assertLessEqual(page.tokens_used, page.token_budget)
        self.assertTrue(page.rows[0]["partial"])
        self.assertEqual(memory.context.page("planner", model="tiny", expected_output=1500).omitted_ids, ("e1",))
        self.assertFalse(memory.context.rows("researcher")[0]["partial"])
