"""Required computations on supplied data enter the audited program route."""

import json
import unittest

from gaia_agent.agents.code.prompts import code_writer_instructions
from gaia_agent.agents.planning import method_ready
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import ArtifactReference, EvidenceStore, WorkingMemory
from tests import test_director_workflows as workflow
from tests.test_code_agent import check, program
from tests.test_director_workflows import AGENTS, action, plan, read


class SuppliedInputs(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def run_program(self, cls, *, count, opened, expect_answer):
        self.requests.clear()
        store = EvidenceStore()
        inputs = [store.put("runs.tsv", "3\t11\n5\t8\n"), store.put("more.tsv", "7\t4\n")][:count]
        task = Task("row-products", "Use Python to sum the products of the two numbers on each line "
                    "across all supplied files. Return one integer.")
        expected = "73" if count == 1 else "101"
        body = """products = []
for item in inputs['attachments']:
    with open(inputs['files'][item['id']]) as stream:
        for line in stream:
            left, right = map(int, line.split())
            products.append(left * right)
return answer(sum(products), facts={'products': products})"""

        def sandbox(code, files):
            manifest = json.loads(files["inputs.json"])
            self.assertEqual(list(manifest["files"]), [item.id for item in inputs])
            self.workspace.opened_inputs = set(list(manifest["files"].values())[:opened])
            for item in inputs:
                self.assertEqual(files[manifest["files"][item.id]], store.read(item.id))
            return json.dumps(dict(answer=expected, facts={"products": [33, 40, 28][:count + 1]}))

        self.workspace.run.side_effect = sandbox
        self.replies = [plan(output_contract=dict(kind="integer")), program(body), check(),
                        action("evaluate", text=expected)]
        if expect_answer:
            self.replies.append(dict(decision="keep", answer=expected, basis="Audited row products."))
        agent = cls(self.client, max_calls=5, answer_mode="final")
        result = agent(task, store=store, attachments=[ArtifactReference(item.id, required=True) for item in inputs])
        self.assertEqual([name for name, _ in self.requests[:3]], ["Plan", "Program", "ExecutionAudit"])
        self.assertEqual(self.requests[1][1]["assignment"]["scope"], "question")
        self.assertEqual(result.answer, expected if expect_answer else "")
        self.assertFalse(self.replies)
        if expect_answer:
            receipt = self.requests[-1][1]["audited_program"]
            self.assertEqual(receipt["opened_files"], sorted(item.id for item in inputs))
            self.assertEqual(receipt["answer"], expected)
        else:
            self.assertIn(inputs[-1].id, result.metadata["gaps"])

    def test_one_or_multiple_required_files_use_the_audited_route(self):
        for cls in AGENTS:
            for count in (1, 2):
                with self.subTest(agent=cls.__name__, count=count):
                    self.run_program(cls, count=count, opened=count, expect_answer=True)

    def test_an_audit_cannot_credit_unopened_required_files(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.run_program(cls, count=2, opened=1, expect_answer=False)

    def test_optional_python_preserves_a_reader_only_solution(self):
        store = EvidenceStore()
        file = store.put("line.txt", "The requested stop is Elms.")
        task = Task("stop", "If helpful, use Python. Which stop does the attached file name?")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.replies = [plan(), read(file.id), action("evaluate", text="Elms")]
                result = cls(self.client, answer_mode="direct")(task, store=store, file_id=file.id)
                self.assertEqual(result.answer, "Elms")
                self.assertFalse(self.replies)
        self.workspace.run.assert_not_called()

    def test_instruction_file_must_be_read_before_program_dispatch(self):
        store = EvidenceStore()
        item = store.put("rule.txt", "Give the larger of 13 and 42.")
        task = Task("rule", "Use Python. Follow the instructions in the attached rule.txt.")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                self.replies = [
                    plan(), read(item.id),
                    action("compute", text=task.question, assignment=dict(scope="question", target=task.question)),
                    program("return answer(max(13, 42), evidence=['e1'], facts={'values': [13, 42]})"),
                    check(), action("evaluate", text="42"), dict(decision="keep", answer="42", basis="Compared both numbers."),
                ]
                self.workspace.run.return_value = json.dumps(dict(answer="42", evidence=["e1"], facts={"max": 42}))
                agent = cls(self.client, max_calls=7, answer_mode="final")
                result = agent(task, store=store, attachments=[ArtifactReference(item.id, role="task")])
                self.assertEqual(result.answer, "42")
                writer = next(payload for name, payload in self.requests if name == "Program")
                self.assertEqual(writer["observations"][0]["tool"], "read_file")
                self.assertFalse(self.replies)

    def test_required_program_waits_for_other_prerequisites(self):
        state = dict(question="Use Python to process the supplied file.", memory=WorkingMemory(),
                     outcome="planned", attachments=[dict(id="f", name="result.txt")],
                     requirements=dict(program=True, required_sources=["f"]), plan={})
        self.assertTrue(method_ready(state))
        for changes in (dict(requirements=dict(program=False, required_sources=["f"])),
                        dict(requirements=dict(program=True, required_sources=["https://example.test/x", "f"])),
                        dict(requirements=dict(state["requirements"], web_search="Use web search.")),
                        dict(requirements=dict(state["requirements"], named_sources=["Record"])),
                        dict(planning_metadata=dict(external_facts=["Find the interest rate."])),
                        dict(task_instruction_sources=["f"]), dict(outcome="observed"),
                        dict(execution=dict(first_lookup=dict(action="execute_python", source="f"))),
                        dict(execution=dict(defer_solver=True))):
            with self.subTest(changes=changes):
                self.assertFalse(method_ready(state | changes))

    def test_writer_guidance_distinguishes_local_paths_from_requests(self):
        instructions = code_writer_instructions(dict(id="f"), lookups={"read_document"})
        self.assertIn('inputs["attachments"]', instructions)
        self.assertIn('inputs["files"]', instructions)
        self.assertIn("exact action name", instructions)
        self.assertIn("read_document", instructions)
        self.assertNotIn("web_search", instructions)
