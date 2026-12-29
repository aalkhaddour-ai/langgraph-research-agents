"""Source inspection uses the run ledger. A blind classification has its own prompt budget."""

import unittest
from unittest.mock import Mock, patch

from gaia_agent.agents.code.controller import CodeAgentController
from gaia_agent.agents.code.state import Output, Program
from gaia_agent.agents.llm.controller import LLMAgentController
from gaia_agent.agents.review import Recheck
from gaia_agent.memory import ContextConfig, WorkingMemory
from gaia_agent.tools.contracts import Assignment


class SourceLedgerTests(unittest.TestCase):
    def test_partial_read_is_reported_but_never_promoted_to_a_complete_read(self):
        url = "https://example.org/stations"
        for agent in (CodeAgentController, LLMAgentController):
            for reason, expected in (("time", "too little time"), ("model_calls", "model call allowance")):
                with self.subTest(agent=agent.__name__, reason=reason):
                    controller, state = self.completed_program(agent, [url, "file_missing"])
                    memory = state["memory"]
                    partial = memory.add_observation(
                        "sensor_reader", "Partial survey", urls=[url + "#part"], provenance=dict(provisional=True),
                        coverage=dict(inspected=7, sampled=12, budget_reason=reason, complete=False))
                    memory.add_observation("reader", "Other survey", urls=["https://example.org/other"],
                                           provenance=dict(provisional=True), coverage=dict(inspected=8, sampled=9))
                    result = controller._decide(dict(state, plan={"goal": "Find the range."}))
                    self.assertEqual(result["submission_status"], "unresolved")
                    self.assertEqual(result["answer"], "")
                    for text in (partial.id, "7/12 inspected", expected, url, "file_missing"):
                        self.assertIn(text, result["reason"])
                    self.assertNotIn("8/9", result["reason"])
                    memory.reject_observation(partial.id, "Wrong sensor.")
                    self.assertNotIn("7/12", controller._source_blocker(state))
                    memory.add_observation("sensor_reader", "All stations", urls=[url], files=["file_missing"])
                    self.assertEqual(controller._source_blocker(state), "")

    def completed_program(self, controller_type, required, *, opened=(), approved=True):
        memory = WorkingMemory(context=ContextConfig(role_tokens={"answer_evaluator": 500}))
        controller = controller_type(Mock(), Mock(), answer_mode="final")
        state = dict(question="Compare the requested inputs.", memory=memory,
                     requirements=dict(required_sources=required))
        proof = dict(code="calculation", facts={"change": 2}, audit={"approved": approved},
                     bound_inputs=dict(files={"file_rates": "rates.csv"}, opened_files=list(opened)))
        if controller_type is CodeAgentController:
            self.addCleanup(controller.workspace.close)
            controller.programs.append(dict(review=proof["audit"]))
            state.update(computed=True, program=Program(objective="Compare", code=proof["code"], packages=[]),
                         output=Output(answer="2", facts=proof["facts"]), bound_inputs=proof["bound_inputs"])
        else:
            memory.add("execute_python", "2", provenance=dict(scope="computation", computation=proof))
        return controller, state

    def test_successful_inspection_survives_context_omission_in_both_agents(self):
        url = "https://example.org/report"
        for agent in (CodeAgentController, LLMAgentController):
            with self.subTest(agent=agent.__name__):
                controller, state = self.completed_program(agent, [url])
                memory = state["memory"]
                reading = memory.add("retrieve_webpage", "Price rose by two.", urls=[url],
                                     provenance={"discovered_by": "web_search"})
                state["requirements"]["web_search"] = "Find the report by searching."
                memory.add("read_document", "Unrelated material. " * 400)
                self.assertIn(reading.id, memory.context.page("answer_evaluator").omitted_ids)
                with patch.object(memory.store, "read", side_effect=AssertionError("Fetched a raw payload")):
                    self.assertEqual(controller._source_blocker(state), "")
                memory.reject_observation(reading.id, "Superseded by another edition.")
                blocker = controller._source_blocker(state)
                self.assertIn(url, blocker)
                self.assertIn("web search", blocker)

    def test_receipts_and_unusable_records_do_not_establish_inspection(self):
        url = "https://example.org/appendix"
        for agent in (CodeAgentController, LLMAgentController):
            with self.subTest(agent=agent.__name__):
                controller, state = self.completed_program(agent, [url])
                memory = state["memory"]
                memory.add("acquire_resource", "Downloaded", urls=[url], provenance={"scope": "receipt"})
                for details in (dict(guidance=True), dict(failed=True), dict(kind="hypothesis"),
                                dict(provenance={"requested_page": False}),
                                dict(provenance={"provisional": True}), dict(provenance={"opaque": True})):
                    memory.add("reader", "Unconfirmed", urls=[url], **details)
                self.assertIn(url, controller._source_blocker(state))

    def test_only_audited_reads_of_bound_files_count_in_both_agents(self):
        for agent in (CodeAgentController, LLMAgentController):
            for approved, opened, covered in ((False, ["file_rates"], False), (True, [], False),
                                              (True, ["file_rates", "file_unbound"], True)):
                with self.subTest(agent=agent.__name__, approved=approved, opened=opened):
                    controller, state = self.completed_program(
                        agent, ["file_rates", "file_unbound"], opened=opened, approved=approved)
                    blocker = controller._source_blocker(state)
                    self.assertIn("file_unbound", blocker)
                    self.assertEqual("file_rates" not in blocker, covered)


class ClassificationContextTests(unittest.TestCase):
    def check_membership(self, *, delegate, evaluator_tokens, classifier_tokens, capacity=20_000):
        models = Mock(default="fixture", overrides={"classification_check": "specialist"},
                      role_options={"classification_check": {"max_output_tokens": 400}})
        models.available.return_value = True
        models.structured.return_value = Recheck(classifications=[
            dict(item="South", included=False, basis="Annual report records no shipments.")])
        controller = CodeAgentController(models, Mock(), delegate=delegate)
        self.addCleanup(controller.workspace.close)
        controller.selection_proposal = "North, South"
        config = ContextConfig(role_tokens={"answer_evaluator": evaluator_tokens,
                                            "classification_check": classifier_tokens},
                               model_tokens={"specialist": capacity})
        memory = WorkingMemory(context=config, models=models)
        source = memory.add("read_document", "Only the northern office reported shipments.")
        memory.add("read_document", "Another assignment", subgoal_id="unrelated")
        memory.add("execute_python", "Generated assertion")
        memory.add("reader", "Prior table", provenance={"computation": {"facts": {"rows": "x" * 3000}}})
        memory.add("help", "Retry", guidance=True)
        state = dict(memory=memory, question="List offices with shipments.",
                     plan=dict(selection_inputs=["North", "South"], selection_rule="Reported shipments"),
                     program_assignment=Assignment(scope="subgoal", target="Identify offices", subgoal_id="report"))
        result = Output(answer="North", facts={"classifications": [
            dict(item=name, included=name == "North", basis="Initial table") for name in ("North", "South")]})
        self.assertEqual(controller._selection(state, result), result)
        models.structured.assert_called_once()
        role, instructions, context, schema = models.structured.call_args.args
        self.assertEqual((role, schema), ("classification_check", Recheck))
        self.assertEqual(context["items"], ["South"])
        self.assertEqual(set(context), {"rule", "items", "evidence"})
        return source.id, [row["id"] for row in context["evidence"]]

    def test_standalone_and_delegated_checks_filter_before_sizing_their_own_context(self):
        for delegate in (False, True):
            with self.subTest(delegate=delegate):
                source, visible = self.check_membership(delegate=delegate, evaluator_tokens=1, classifier_tokens=800)
                self.assertEqual(visible, [source])
                _, visible = self.check_membership(delegate=delegate, evaluator_tokens=5000, classifier_tokens=1)
                self.assertEqual(visible, [])

    def test_specialist_reserves_instructions_schema_and_its_own_output(self):
        for capacity, enough in ((1000, False), (3000, True)):
            with self.subTest(capacity=capacity):
                source, visible = self.check_membership(delegate=False, evaluator_tokens=5000,
                                                        classifier_tokens=5000, capacity=capacity)
                self.assertEqual(visible, [source] if enough else [])
