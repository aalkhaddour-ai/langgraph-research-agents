"""The last tool-free request can see exactly which files an audited program read."""

import json
import unittest
from unittest.mock import Mock

from gaia_agent.agents.answer_selection import Selection, decide
from gaia_agent.agents.director import Director
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import ArtifactReference, EvidenceStore, WorkingMemory
from tests import test_director_workflows as workflow
from tests.test_code_agent import check, program


class SelectionReceipts(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_a_direct_file_read_has_support_without_a_separate_reader_call(self):
        question = "What is the sum of measurements in the provided meter log? Return the value as an integer."
        code = ("source = inputs['attachments'][0]['id']\n"
                "with open(inputs['files'][source]) as data:\n"
                "    values = [int(x) for x in data]\n"
                "return answer(sum(values), facts={'rows': len(values)})")
        for agent_class in workflow.AGENTS:
            with self.subTest(agent=agent_class.__name__):
                store = EvidenceStore()
                meter = store.put("observations.txt", "42\n5\n8\n")
                other = store.put("unused.txt", "99")

                def run(_program, files):
                    paths = json.loads(files["inputs.json"])["files"]
                    self.assertEqual(set(paths), {meter.id, other.id})
                    self.workspace.opened_inputs = {paths[meter.id]}
                    return json.dumps(dict(answer="55", facts={"rows": 3}))

                self.workspace.run.side_effect = run
                self.replies = [
                    workflow.plan(output_contract=dict(kind="integer")),
                    workflow.action("compute", text=question, assignment=dict(scope="question", target=question)),
                    program(code), check(), workflow.action("evaluate", text="55"),
                    dict(basis="The program summed three measurements.", decision="keep", answer="55"),
                ]
                agent = agent_class(self.client)
                prediction = agent(Task("meters", question), store=store,
                                   attachments=[ArtifactReference(meter.id, required=True), other])
                self.assertEqual(prediction.answer, "55")
                self.assertFalse(prediction.metadata["verified"])
                self.assertFalse(self.replies)
                name, request = self.requests[-1]
                self.assertEqual(name, "Selection")
                self.assertEqual(request["audited_program"],
                                 dict(answer="55", opened_files=[meter.id], references=[]))
                self.assertFalse(request["allow_best_effort"])
                self.assertNotIn("42\n5\n8", json.dumps(request).replace("\\n", "\n"))
                self.assertEqual(agent.last_run["calls_by_role"]["final_decision"], 1)

    def test_only_a_matching_current_program_can_establish_file_access(self):
        question = "Count the records."
        director = Director(Mock(), Mock())
        assignment = dict(scope="question", target=question)
        manifest = dict(files={"a": "a.bin"}, opened_files=["a", "missing"], observations=[])
        proof = dict(answer="8", code="def solve(inputs): ...", assignment=assignment,
                     audit=dict(approved=True, concern="Check the header."), bound_inputs=manifest)
        for change in ({}, dict(audit=dict(approved=False)), dict(answer="7"), dict(inputs=["e6"]),
                       dict(assignment=dict(scope="research", target=question)),
                       dict(assignment=dict(scope="question", target="Another task"))):
            with self.subTest(change=change):
                memory = WorkingMemory()
                memory.add("compute", "8", provenance=dict(scope="computation", computation=proof | change))
                state = dict(question=question, memory=memory, plan={})
                receipt = director._program_receipt(state, "8")
                if change:
                    self.assertIsNone(receipt)
                else:
                    self.assertEqual(receipt, dict(answer="8", references=[], opened_files=["a"],
                                                   concern="Check the header."))

    def test_a_gap_in_the_final_choice_is_never_filled_from_free_text(self):
        context = dict(question="Which serving line opened first?", proposal="North", evidence=[],
                       audited_program=dict(answer="North", opened_files=["log"], references=[]))
        models = Mock()
        models.structured.return_value = Selection(basis="No time was recorded for East.",
                                                   decision="unresolved", answer="")
        self.assertEqual(decide(models, context), "")
        self.assertIn("opened_files", models.structured.call_args.args[1])
        self.assertIn("No time", context["unresolved"])

    def test_public_basis_precedes_the_choice_and_never_acts_as_a_correction(self):
        properties = list(Selection.model_json_schema()["properties"])
        self.assertLess(properties.index("basis"), properties.index("decision"))
        context = dict(question="Choose the smaller label, 5 or 2.", proposal="5", evidence=[])
        model = Mock()
        model.structured.return_value = Selection(basis="2 is smaller.", decision="keep", answer="5")
        self.assertEqual(decide(model, context), "5")
        self.assertNotIn("opened_files", model.structured.call_args.args[1])
        model.structured.return_value = Selection(basis="2 is smaller.", decision="correct", answer="2",
                                                  reference="question", quote="5 or 2")
        self.assertEqual(decide(model, context), "2")
        self.assertTrue(context["correction"]["accepted"])
