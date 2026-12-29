"""Plan validation, early inspection, task stability and source requirements."""

import unittest
from unittest.mock import Mock

from openai.lib._pydantic import to_strict_json_schema

from gaia_agent.agents.planning import (
    ContextRequired, ContractCorrection, Plan, PlanReady, configure_task, execution_plan, planner_schema,
    planning_inspection, propose_plan, record_plan, request_context, unresolved_sources,
)
from gaia_agent.memory import EvidenceStore
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.toolbox import Toolbox


def task_plan(goal="Calculate the net change", *, output=None, goals=(), constraints=()):
    return Plan(understanding=dict(goal=goal, givens=[], constraints=list(constraints), open_questions=[]),
                output_contract=output or {}, subgoals=list(goals))


def subgoal(name, *dependencies, target=None):
    return dict(id=name, target=target or name, depends_on=list(dependencies), success_criteria="A cited value.")


class PlanningRevisions(unittest.TestCase):
    def setUp(self):
        self.models = Mock()
        self.toolbox = Toolbox(EvidenceStore(), self.models, True)
        self.state = dict(question="Find the change. Use two decimal places.", memory=WorkingMemory(),
                          attachments=[], attachment=None, steps=0, attempts=[])
        self.history = []

    def accept(self, plan, correction=None):
        outcome = PlanReady(plan=plan, correction=correction)
        self.state.update(record_plan(outcome, self.state, self.history))

    def test_only_three_core_sections_for_every_capability_set(self):
        self.assertEqual(list(Plan.model_fields), ["understanding", "output_contract", "subgoals"])
        schema = to_strict_json_schema(planner_schema())
        self.assertEqual(set(schema["$defs"]["Understanding"]["properties"]),
                         {"goal", "givens", "constraints", "open_questions"})
        for retired in ("selection_inputs", "first_lookup", "method", "approach", "frame_task", "derivation"):
            self.assertNotIn(retired, schema["$defs"]["Plan"]["properties"])

    def test_defined_video_count_needs_one_call_and_no_preview(self):
        self.models.structured.return_value = planner_schema()(
            outcome=PlanReady(plan=task_plan("Count occupants in each clip", output=dict(kind="count"))))
        result = propose_plan(self.models, self.toolbox.capabilities, {"question": "Count occupants."})
        self.assertIsInstance(result, PlanReady)
        record_plan(result, self.state, self.history)
        self.models.structured.assert_called_once()
        self.assertFalse(self.state["memory"].entries)

    def test_pending_question_selects_document_and_prevents_repeated_requests(self):
        item = self.toolbox.store.put("test.pdf", b"fixture", mime="application/pdf")
        self.state["attachments"] = [dict(item.summary(), role="question")]
        request = ContextRequired(missing="Questions in the file", reason="No question text yet.", sources=[item.id])
        self.state.update(request_context(request, self.state))
        self.assertNotIn("plan", self.state)
        step = planning_inspection(self.state, self.toolbox)
        self.assertEqual((step.action, step.source), ("read_document", item.id))
        self.state["memory"].add("read_document", "unavailable", error={"code": "timeout"})
        with self.assertRaisesRegex(ValueError, "new information"):
            request_context(request, self.state)
        self.state["memory"].add("read_document", "Name a city.", files=[item.id],
                                 provenance={"extracted_text": True})
        self.accept(task_plan("Name a city"))
        self.assertIsNone(self.state["pending_context"])
        self.assertEqual(unresolved_sources(self.state), [])

    def test_unchanged_planning_read_moves_to_another_source_then_stops(self):
        files = [self.toolbox.store.put(f"{city}.txt", city) for city in ("Paris", "Rome")]
        self.state["attachments"] = [dict(item.summary(), role="instructions") for item in files]
        self.state["pending_context"] = dict(missing="Read questions", sources=[])
        for file in files:
            step = planning_inspection(self.state, self.toolbox)
            self.assertEqual(step.source, file.id)
            self.assertTrue(self.toolbox.run(step, self.state["memory"]).evidence)
        with self.assertRaisesRegex(ValueError, "No further authorized"):
            planning_inspection(self.state, self.toolbox)
        self.models.ask.assert_not_called()

    def test_optional_search_and_a_question_about_search_do_not_create_requirements(self):
        for question in ("You may use web search.", "Do not search the web.", "What is web search?",
                         "How do I perform a web search?", "Search online if needed."):
            with self.subTest(question=question):
                state = dict(self.state, question=question)
                state.update(record_plan(task_plan(), state, []))
                self.assertFalse(state["requirements"]["web_search"])
                self.assertEqual(unresolved_sources(state), [])

    def test_spreadsheet_headers_and_ambiguous_names(self):
        files = [self.toolbox.store.put("test.csv", contents) for contents in ("city,value", "part,price")]
        self.state["attachments"] = [f.summary() for f in files]
        request = ContextRequired(missing="Headers", reason="Resolve requested comparison.", sources=["test.csv"])
        self.state.update(request_context(request, self.state))
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            planning_inspection(self.state, self.toolbox)
        self.state["pending_context"]["sources"] = [files[0].id]
        self.assertEqual(planning_inspection(self.state, self.toolbox).action, "analyze_spreadsheet")

    def test_missing_dependency_cycles_and_duplicate_ids_rejected(self):
        for goals in ([subgoal("a", "missing")], [subgoal("a", "b"), subgoal("b", "a")],
                      [subgoal("a"), subgoal("a")], [subgoal("a", "b", "b"), subgoal("b")]):
            with self.subTest(goals=goals), self.assertRaises(ValueError):
                task_plan(goals=goals)

    def test_ids_survive_reordering_and_cannot_be_recycled(self):
        self.accept(task_plan(goals=[subgoal("net", "start"), subgoal("start")]))
        self.accept(task_plan(goals=[subgoal("a", target="start"), subgoal("b", "a", target="net")]))
        self.assertEqual(self.state["plan"]["subgoals"], [subgoal("start"), subgoal("net", "start")])
        self.accept(task_plan())
        with self.assertRaisesRegex(ValueError, "new subgoal ID"):
            self.accept(task_plan(goals=[subgoal("start", target="Final cost")]))

    def test_changed_active_target_receives_fresh_id_and_its_dependants_follow_it(self):
        self.accept(task_plan(goals=[subgoal("read", target="Find the initial meter reading"),
                                     subgoal("read_2", target="Find the previous charge")]))
        revised = task_plan(goals=[subgoal("read", target="Find the latest meter reading"),
                                   subgoal("read_3", "read", target="Compute consumption"),
                                   subgoal("other", target="Find the initial meter reading")])
        self.accept(revised)
        latest, difference, initial = self.state["plan"]["subgoals"]
        self.assertNotIn(latest["id"], {"read", "read_2", "read_3"})
        self.assertEqual(difference["depends_on"], [latest["id"]])
        self.assertEqual(initial["id"], "read")
        self.assertEqual(self.history[0]["subgoals"][0]["id"], "read")
        self.assertEqual(revised.subgoals[0].id, "read")
        self.accept(revised)
        self.assertEqual(self.history[-1], self.history[-2])

    def test_preserve_constraints_and_contract_during_strategy_change(self):
        self.accept(task_plan(output=dict(kind="decimal", decimal_places=2), constraints=["Current version"]))
        self.accept(task_plan(output=dict(kind="integer")))
        self.assertEqual(self.state["plan"]["output_contract"]["decimal_places"], 2)
        self.assertFalse(self.state["contract_history"][0]["accepted"])
        self.assertIn("Current version", self.state["requirements"]["constraints"])
        self.assertEqual(self.state["contract_revision"], 1)
        self.assertEqual(self.state["plan_revision"], 2)

    def test_exact_precision_change_and_wrong_value_with_right_quote(self):
        self.accept(task_plan(output=dict(kind="decimal", decimal_places=1)))
        reason = ContractCorrection(quote="two decimal places", reference="question", reason="Misread precision.")
        self.accept(task_plan(output=dict(kind="decimal", decimal_places=3)), reason)
        self.assertFalse(self.state["contract_history"][-1]["accepted"])
        self.accept(task_plan(output=dict(kind="decimal", decimal_places=2)), reason)
        self.assertTrue(self.state["contract_history"][-1]["accepted"])
        self.assertEqual(self.state["contract_revision"], 2)
        self.assertEqual(self.history[0]["output_contract"]["decimal_places"], 1)

    def test_invented_precision_can_be_removed(self):
        self.state["question"] = "Find the change."
        self.accept(task_plan(output=dict(kind="decimal", decimal_places=1)))
        self.accept(task_plan(output=dict(kind="decimal")),
                    ContractCorrection(reason="No precision requested.", unsupported_assumption="One decimal place."))
        self.assertTrue(self.state["contract_history"][-1]["accepted"])

    def test_only_caller_designated_instruction_can_amend_contract(self):
        for role, accepted in (("input", False), ("question", True)):
            self.setUp()
            self.state["question"] = "Use the supplied task."
            self.state["attachments"] = [dict(id="file_x", role=role)]
            self.state["memory"].add("read_document", "Return two decimal places.", files=["file_x"],
                                      provenance={"extracted_text": True})
            self.accept(task_plan(output=dict(kind="decimal")))
            self.accept(task_plan(output=dict(kind="decimal", decimal_places=2)), ContractCorrection(
                reason="Question text now available.", reference="file_x", quote="two decimal places"))
            self.assertEqual(self.state["contract_history"][-1]["accepted"], accepted)

    def test_required_versus_optional_source_and_receipts(self):
        for request, required in (("Use", True), ("You may use", False)):
            self.setUp()
            url = "https://example.org/report"
            self.state["question"] = f"{request} {url}."
            self.accept(task_plan())
            self.state["memory"].add("acquire_resource", "available", urls=[url], provenance=dict(scope="receipt"))
            self.assertEqual(bool(unresolved_sources(self.state)), required)
            self.state["memory"].add("retrieve_webpage", "Net change was zero.", urls=[url])
            self.assertFalse(unresolved_sources(self.state))

    def test_director_configuration_leaves_plan_unchanged(self):
        self.accept(task_plan(output=dict(kind="count")))
        self.state.update(configure_task(self.state, self.toolbox))
        self.assertEqual(self.state["plan"], self.history[0])
        self.assertEqual(execution_plan(self.state)["answer_type"], "count")
        self.models.structured.assert_not_called()

    def test_program_success_on_one_file_cannot_credit_other_bound_files(self):
        self.state["attachments"] = [dict(id="file_x", required=True), dict(id="file_y", required=True)]
        self.accept(task_plan())
        snapshot = dict(code="calculation", audit=dict(approved=True), facts=dict(total=6), evidence=[],
                        available_files=["file_x", "file_y"], bound_inputs=dict(
                            files={"file_x": "file_x.csv", "file_y": "file_y.csv"}, opened_files=["file_x"]))
        self.assertEqual(unresolved_sources(self.state, snapshot=snapshot), ["file_y"])
        snapshot["bound_inputs"]["opened_files"].append("file_y")
        self.assertFalse(unresolved_sources(self.state, snapshot=snapshot))
        snapshot["bound_inputs"].pop("opened_files")
        self.assertEqual(unresolved_sources(self.state, snapshot=snapshot), ["file_x", "file_y"])

    def test_video_metadata_accepts_alias_and_sentence_punctuation(self):
        for prompt, need in (("Which city is in the title of", "properties"),
                             ("Give the duration of the video at", "properties"),
                             ("Which city is shown after the title in", "content")):
            with self.subTest(prompt=prompt):
                self.setUp()
                url = "https://youtu.be/aBcDef_-123"
                self.state["question"] = f"{prompt} {url}?"
                self.accept(task_plan())
                self.assertEqual(self.state["requirements"]["required_sources"], [url])
                self.assertEqual(self.state["requirements"]["evidence_need"], need)
                self.state["memory"].add("video_info", "City A", provenance=dict(scope="properties"),
                                         urls=["https://www.youtube.com/watch?v=aBcDef_-123"])
                self.assertEqual(bool(unresolved_sources(self.state)), need == "content")

    def test_explicit_and_optional_sources_do_not_contaminate_other_clauses(self):
        first, second = "https://example.org/hint", "https://example.org/wiki/Item_(data)"
        self.state["question"] = f"You can consult {first}. Use {second}."
        self.accept(task_plan())
        self.assertEqual(unresolved_sources(self.state), [second])
        self.accept(task_plan("Try another method"))
        self.assertEqual(unresolved_sources(self.state), [second])

    def test_explicit_filename_or_entire_set_determines_mandatory_inputs(self):
        for prompt, expected in (("You may use alpha.txt.", []), ("Use alpha.txt.", ["file_a"]),
                                 ("Read both attached files.", ["file_a", "file_b"])):
            with self.subTest(prompt=prompt):
                self.setUp()
                self.state["question"] = prompt
                self.state["attachments"] = [dict(id="file_a", name="alpha.txt"), dict(id="file_b", name="beta.txt")]
                self.accept(task_plan())
                self.assertEqual(unresolved_sources(self.state), expected)

    def test_only_a_request_to_submit_proof_triggers_written_proof_checks(self):
        for prompt, needed in (("Give a proof that this is minimal.", True), ("Prove optimality.", True),
                               ("Do not include a proof.", False), ("What year was the proof published?", False),
                               ("What is the title of https://example.org/proof?", False)):
            with self.subTest(prompt=prompt):
                self.setUp()
                self.state["question"] = prompt
                self.accept(task_plan())
                self.assertEqual(bool(self.state["requirements"]["proof"]), needed)

    def test_program_instructions_are_distinct_from_permission_or_a_language_question(self):
        for prompt, needed in (("You may use Python to calculate the sum.", False),
                               ("What does enumerate do in Python?", False),
                               ("How do I use Python to read a text file?", False),
                               ("Use Python to calculate the sum.", True),
                               ("Compute the mean in Python.", True),
                               ("Do not use Python for this task.", False)):
            with self.subTest(prompt=prompt):
                self.setUp()
                self.state["question"] = prompt
                self.accept(task_plan())
                self.assertEqual(self.state["requirements"]["program"], needed)

    def test_dates_do_not_make_a_required_source_optional_or_trigger_arithmetic(self):
        for when in ("May 2024", "2024-05-01"):
            with self.subTest(when=when):
                self.setUp()
                url = "https://example.org/report"
                self.state["question"] = f"As of {when}, use {url} to find the chief officer."
                self.accept(task_plan())
                self.assertEqual(unresolved_sources(self.state), [url])
                self.assertFalse(self.state["requirements"]["arithmetic"])
