"""Final selection can inspect a checked result without receiving its replay files."""

import json
import unittest
from unittest.mock import Mock

from gaia_agent.agents.code.state import Output
from gaia_agent.agents.answer_selection import final_input
from gaia_agent.agents.director import Director
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import ArtifactReference, ContextConfig, EvidenceStore, WorkingMemory
from tests import test_director_workflows as workflow
from tests.test_code_agent import check, program


class FinalProgramProjection(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_decision_view_retains_original_references_when_full_payloads_would_displace_them(self):
        memory = WorkingMemory(context=ContextConfig(default_tokens=1200, role_tokens={}))
        source = memory.add("read_file", "The last measured temperature was 11.", provenance=dict(whole_file=True))
        for role in ("director", "researcher"):
            for value in ("11", "long sequence " * 900):
                with self.subTest(role=role, long=len(value) > 2):
                    report = dict(tool="extract", status="success", references=[source.id], result=value,
                                  requested_task="Read the last temperature.", facts={"rows": "large " * 1600},
                                  uncertainty="Partial year.")
                    view, remaining = memory.context.operation_view(report, role)
                    self.assertIn("facts_omitted", view)
                    self.assertEqual(view["uncertainty"], "Partial year.")
                    self.assertEqual(view["references"], [source.id])
                    self.assertIn("result" if value == "11" else "result_omitted", view)
                    self.assertEqual(report["result"], value)
                    self.assertIn("rows", report["facts"])
                    reading, = memory.context.findings(role, other_inputs=view, token_budget=remaining)
                    self.assertEqual(reading["text"], source.text)

    def test_both_agents_keep_normalized_answer_and_exact_facts_once_within_budget(self):
        source = EvidenceStore()
        amounts = source.put("orders.tsv", "2.5\n1\n")
        question = "Use Python to total the amounts in the provided file. Use two decimal places."
        body = """source = inputs["attachments"][0]["id"]
with open(inputs["files"][source]) as stream:
    terms = [float(line) for line in stream]
return answer(sum(terms), facts={"amounts": terms})"""

        def execute(code, files):
            manifest = json.loads(files["inputs.json"])
            self.workspace.opened_inputs = {manifest["files"][amounts.id]}
            return json.dumps(dict(answer="3.5", facts={"amounts": [2.5, 1]}))

        self.workspace.run.side_effect = execute
        for cls in workflow.AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                self.replies = [
                    workflow.plan(output_contract=dict(kind="decimal", decimal_places=2)), program(body), check(),
                    workflow.action("evaluate", text="3.50"),
                    dict(basis="Total of the two order amounts.", decision="keep", answer="3.50"),
                ]
                agent = cls(self.client, max_calls=5, answer_mode="final",
                            context=dict(role_tokens={"final_decision": 600}))
                result = agent(Task("inventory", question), store=source,
                               attachments=[ArtifactReference(amounts.id, required=True)])
                self.assertEqual(result.answer, "3.50")
                self.assertFalse(result.metadata["verified"])
                self.assertEqual([name for name, _ in self.requests],
                                 ["Plan", "Program", "ExecutionAudit",
                                  "Action" if cls is workflow.LLMAgent else "Research", "Selection"])
                request = self.requests[-1][1]
                self.assertEqual(request["audited_program"]["opened_files"], [amounts.id])
                self.assertEqual(request["audited_program"]["answer"], "3.50")
                self.assertEqual(json.dumps(request).count('"amounts": [2.5, 1]'), 1)
                self.assertNotIn("bound_inputs", json.dumps(request))
                self.assertNotIn("request_missing", json.dumps(request))
                self.assertNotIn("calculation_omitted", request)
                step = agent.last_run["replay_data"].steps[-1]
                self.assertEqual(step["result"]["answer"], "3.5")
                self.assertEqual(json.loads(step["files"]["inputs.json"])["files"].keys(), {amounts.id})

    def test_delegated_projection_prefers_a_live_result_over_the_nested_input_history(self):
        question = "Use Python to calculate the number of open berths."
        memory = WorkingMemory(context=ContextConfig(role_tokens={"final_decision": 1400}))
        source = memory.add("read_file", "Open berths: 4, 6, 8", files=["log"], provenance=dict(whole_file=True))
        old = memory.add("reader", "obsolete ledger code")
        assignment = dict(scope="question", target=question)
        manifest = dict(files={"log": "log.tsv"}, opened_files=["log"],
                        observations=[memory.context.row(item) for item in (source, old)])
        proof = dict(answer="3", code="source code " * 2000, audit=dict(approved=True),
                     inputs=[source.id], facts={"berths": [4, 6, 8]}, assignment=assignment, bound_inputs=manifest)
        current = memory.add("execute_python", "3", provenance=dict(scope="computation", computation=proof))
        memory.reject_observation(old.id, "Old unrelated ledger was corrected.")
        memory.add("reader", "Several more pages of supplementary records. " * 600)
        state = dict(question=question, memory=memory, requirements=dict(required_sources=["log"], program=True),
                     plan={}, attempts=[], steps=4)
        director = Director(Mock(), Mock())
        selection = final_input(state, "3", "Completed",
                                program_receipt=director._program_receipt(state, "3"))
        self.assertEqual([row["id"] for row in selection["evidence"]], [source.id, current.id])
        self.assertEqual(selection["correction_readings"], [source.id])
        self.assertEqual(selection["evidence"][-1]["provenance"]["computation"]["facts"], proof["facts"])
        self.assertNotIn("obsolete ledger", json.dumps(selection))
        self.assertNotIn("bound_inputs", json.dumps(selection))
        self.assertNotIn("source code", json.dumps(selection))
        self.assertEqual(current.provenance["computation"]["bound_inputs"]["observations"][1]["text"], old.text)
        self.assertEqual(current.provenance["computation"]["code"], "source code " * 2000)
        memory.add("read_file", "No open berths", supersedes=source.id)
        self.assertIsNone(director._program_receipt(state, "3"))
        self.assertNotIn(current.id, [row["id"] for row in final_input(state, "3", "")["evidence"]])

    def test_normalization_accepts_equivalent_spellings_only_for_current_matching_proofs(self):
        question = "Give the weight to two decimal places."
        director = Director(Mock(), Mock())
        proof = dict(answer="3.5", code="program", facts={"parts": [2, 1.5]}, audit=dict(approved=True),
                     assignment=dict(scope="question", target=question))
        for text, extra, valid in (("3.50", {}, True), ("3.51", {}, False),
                                 ("3.5", dict(provisional=True), False), ("3.5", dict(excerpt_of="e0"), False),
                                 ("3.5", dict(assignment=dict(scope="research", target=question)), False)):
            with self.subTest(text=text, extra=extra):
                memory = WorkingMemory()
                memory.add("execute_python", text, provenance=dict(scope="computation", computation=proof, **extra))
                state = dict(question=question, memory=memory,
                             plan=dict(output_contract=dict(kind="decimal", decimal_places=2)))
                self.assertEqual(bool(director._program_receipt(state, "3.50")), valid)

    def test_large_required_reading_keeps_its_id_and_coverage_without_authorizing_corrections(self):
        memory = WorkingMemory(context=ContextConfig(role_tokens={"final_decision": 1300}))
        source = memory.add("read_document", "Wind speeds from each station. " * 300, files=["towers"])
        question = "Calculate the highest reading."
        manifest = dict(observations=[memory.context.row(source)])
        proof = dict(answer="12", code="program", facts={"maximum": 12}, audit=dict(approved=True),
                     assignment=dict(scope="question", target=question), inputs=[source.id], bound_inputs=manifest)
        calculation = memory.add("execute_python", "12", provenance=dict(scope="computation", computation=proof))
        state = dict(question=question, memory=memory, requirements=dict(required_sources=["towers"]),
                     plan={}, attempts=[], steps=2)
        receipt = Director(Mock(), Mock())._program_receipt(state, "12")
        selection = final_input(state, "12", "Completed", program_receipt=receipt)
        first, second = selection["evidence"]
        self.assertEqual([first["id"], second["id"]], [source.id, calculation.id])
        self.assertTrue(first["partial"])
        self.assertEqual(second["provenance"]["computation"]["facts"], {"maximum": 12})
        self.assertEqual(selection["correction_readings"], [])
        self.assertEqual(memory.get_observation(source.id).text, manifest["observations"][0]["text"])

    def test_offloaded_results_use_the_original_when_the_visible_text_is_shortened(self):
        question = "Return the entire sequence."
        value = "abcdefghijk" * 250
        memory = WorkingMemory(context=ContextConfig(role_tokens={"final_decision": 900}))
        assignment = dict(scope="question", target=question)
        proof = dict(answer=value, code="program", facts={"groups": 250}, assignment=assignment,
                     audit=dict(approved=True))
        original = memory.add("execute_python", value, provenance=dict(scope="computation", computation=proof))
        self.assertTrue(original.raw_result_id)
        state = dict(question=question, memory=memory, plan=dict(output_contract=dict(kind="literal")),
                     attempts=[], steps=1)
        director = Director(Mock(), Mock())
        receipt = director._program_receipt(state, value)
        selection = final_input(state, value, "Completed", program_receipt=receipt)
        shown = selection["evidence"][0]
        self.assertTrue(shown["partial"])
        self.assertLess(len(shown["text"]), len(value))
        self.assertEqual(shown["provenance"]["computation"]["facts"], proof["facts"])
        self.assertEqual(original.text, value)
        self.assertEqual(director._program_receipt(state, value), receipt)

    def test_direct_calculation_uses_the_execution_even_if_the_graph_retains_an_old_output(self):
        question = "Which compartment has two wheels?"
        director = Director(Mock(), Mock())
        director.programs = [dict(code="program", review=dict(approved=True))]
        executed = dict(answer="Rear", facts={"current": "two"})
        director.executions = [dict(version=1, result=executed)]
        state = dict(question=question, memory=WorkingMemory(), plan={}, attempts=[], steps=1,
                     computed=True, output=Output(answer="Rear", facts={"stale": "nine"}))
        current = final_input(state, "Rear", "", program_receipt=director._program_receipt(state, "Rear"))
        self.assertEqual(current["calculation"]["facts"], executed["facts"])
        self.assertNotIn("stale", json.dumps(current))
        self.assertIsNone(director._program_receipt(state, "Left"))
        director.executions[0]["version"] = 2
        self.assertIsNone(director._program_receipt(state, "Rear"))

    def test_oversized_facts_are_explicitly_omitted_in_both_paths(self):
        question = "Which partition is largest?"
        for delegated in (False, True):
            with self.subTest(delegated=delegated):
                memory = WorkingMemory(context=ContextConfig(role_tokens={"final_decision": 1300}))
                director = Director(Mock(), Mock())
                state = dict(question=question, memory=memory, plan={}, attempts=[], steps=1)
                memory.add("read_file", "Partition W has the most items.", files=["inventory"],
                           provenance=dict(whole_file=True))
                state["requirements"] = dict(required_sources=["inventory"])
                result = dict(answer="W", facts={"rows": "large result " * 3000})
                if delegated:
                    proof = dict(**result, assignment=dict(scope="question", target=question),
                                 code="program", audit=dict(approved=True))
                    memory.add("execute_python", "W", provenance=dict(scope="computation", computation=proof))
                else:
                    director.programs = [dict(code="program", review=dict(approved=True))]
                    director.executions = [dict(version=1, result=result)]
                    state.update(computed=True, output=Output(**result))
                selection = final_input(state, "W", "", program_receipt=director._program_receipt(state, "W"))
                self.assertIn("calculation_omitted", selection)
                self.assertNotIn("large result", json.dumps(selection))
                self.assertIn("Partition W", json.dumps(selection))
                self.assertEqual(selection["correction_readings"], ["e1"])
                self.assertIn("large result", result["facts"]["rows"])
