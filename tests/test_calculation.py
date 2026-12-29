"""Check the ordinary Python action with synthetic inputs and a mocked sandbox."""

import unittest
from unittest.mock import Mock, patch

from gaia_agent.agents.code.environment import TaskEnvironment
from gaia_agent.agents.llm.controller import LLMAgentController
from gaia_agent.agents.llm.state import Action
from gaia_agent.memory import EvidenceStore, LoadResult
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.contracts import ResearchStep
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.toolbox import Toolbox


class CalculationTests(unittest.TestCase):
    def setUp(self):
        self.store = EvidenceStore()
        self.models = Mock(max_calls=8, calls=1)
        self.question = "Find the total.\n| Part | Quantity |\n|---|---|\n| A | 12 |"
        self.tools = Toolbox(self.store, self.models, allow_code=True, question=self.question)

    @patch("gaia_agent.tools.workspace.PythonWorkspace.run", return_value="12")
    def test_director_selects_code_for_inline_data(self, execute):
        """A table in the question still goes through ordinary action selection."""
        code = ('rows = open("question.txt").read().splitlines()[3:]\n'
                'print(sum(int(row.split("|")[2]) for row in rows))')
        self.models.structured.return_value = Action(
            action="execute_python", source="question", text=code, offset=0, video=None,
        )
        controller = LLMAgentController(self.models, self.tools)
        state = dict(question=self.question, steps=0, attachment=None, attempts=[], memory=WorkingMemory(),
                     plan_checkpoint=(0, 0), plan=dict(approach="compute", understanding={"missing": []}))
        selected = controller.next_step(state)
        role, _, request, schema = self.models.structured.call_args.args
        self.assertEqual((role, selected["route"]), ("director", "tool_executor"))
        self.assertIn("execute_python", schema.variants)
        self.assertEqual(request["question"], self.question)
        execute.assert_not_called()
        result = controller.tool_executor({**state, **selected})
        execute.assert_called_once_with(code, {"question.txt": self.question.encode()})
        self.assertEqual(result["memory"].entries[0].text, "12")

    @patch("gaia_agent.tools.toolbox.execute_python", return_value="15")
    def test_attachment_uses_its_basename_package_and_original_bytes(self, execute):
        file = self.store.put("imports/shop.xlsx", b"fixture workbook")
        code = ('import openpyxl\n'
                'book = openpyxl.load_workbook("shop.xlsx", read_only=True, data_only=True, keep_links=False)\n'
                'rows = book.active.iter_rows(min_row=2, values_only=True)\n'
                'print(sum(row[1] for row in rows))')
        step = Action(action="execute_python", source=file.id, text=code, offset=0, video=None, package="openpyxl")
        item = self.tools.run(step, WorkingMemory())
        execute.assert_called_once_with(code, {"shop.xlsx": b"fixture workbook"}, package="openpyxl")
        self.assertEqual(item.files, (file.id,))

    @patch("gaia_agent.tools.toolbox.execute_python")
    def test_disabled_python_rejects_a_model_request(self, execute):
        tools = Toolbox(self.store, self.models, allow_code=False, question=self.question)
        step = Action(action="execute_python", source="question", text="print(1)", offset=0, video=None)
        item = tools.run(step, WorkingMemory())
        self.assertEqual(item.error["code"], "disabled")
        execute.assert_not_called()

    def test_snippets_reject_prose_before_workspace_dispatch_and_allow_revision(self):
        memory = WorkingMemory()
        workspace = Mock(wheels={})
        self.tools.environment = TaskEnvironment(workspace)
        workspace.run.return_value = "15"
        request = Action(action="execute_python", source="", text="Add three and twelve.", offset=0, video=None)
        result = self.tools.run(request, memory)
        self.assertEqual(result.error["code"], "invalid_input")
        self.assertIn("Python source", result.text)
        workspace.run.assert_not_called()
        corrected = request.model_copy(update={"text": "print(3 + 12)"})
        self.assertEqual(self.tools.run(corrected, memory).text, "15")
        workspace.run.assert_called_once()

    def test_scratch_file_change_allows_retry_but_immediate_duplicate_is_blocked(self):
        memory = WorkingMemory()
        workspace = Mock(wheels={})
        self.tools.environment = TaskEnvironment(workspace)
        workspace.run.side_effect = [ToolFailure("execution_failed", "Missing file."), "", "42"]
        read = Action(action="execute_python", source="", text="print(open('x').read())", offset=0, video=None)
        write = read.model_copy(update={"text": "open('x','w').write('42')"})
        self.assertTrue(self.tools.run(read, memory).failed)
        self.assertEqual(self.tools.run(read, memory).error["code"], "duplicate")
        self.assertFalse(self.tools.run(write, memory).failed)
        self.assertEqual(self.tools.run(read, memory).text, "42")
        self.assertEqual(self.tools.run(read, memory).error["code"], "duplicate")
        self.assertEqual(workspace.run.call_count, 3)

    @patch("gaia_agent.tools.toolbox.execute_python", side_effect=ToolFailure("timeout", "Stopped."))
    def test_delegates_cannot_reset_or_reuse_the_controller_workspace(self, disposable):
        memory = WorkingMemory()
        workspace = Mock(wheels={})
        workspace.run.return_value = "done"
        self.tools.environment = TaskEnvironment(workspace)
        action = Action(action="execute_python", source="", text="print('done')", offset=0, video=None)
        self.assertEqual(self.tools.run(action, memory).text, "done")
        delegate = ResearchStep.model_validate(action.model_dump())
        self.assertEqual(self.tools.run(delegate, memory).error["code"], "timeout")
        disposable.assert_called_once()
        workspace.close.assert_not_called()
        self.assertFalse(self.tools.environment.recording.reset_pending)

    def test_setup_receipts_are_never_evidence_or_available_when_disabled(self):
        memory = WorkingMemory()
        workspace = Mock(wheels={})
        self.tools.environment = TaskEnvironment(workspace)
        request = Action(action="install_packages", packages=["sample"], source="", text="", offset=0, video=None)
        self.tools.allow_code = False
        self.assertEqual(self.tools.run(request, memory).error["code"], "disabled")
        workspace.install.assert_not_called()
        self.tools.allow_code = True
        workspace.install.return_value = ["sample==1"]
        self.assertTrue(self.tools.run(request, memory).guidance)
        self.assertEqual(memory.view(evidence_only=True), [])
        workspace.install.assert_called_once_with(["sample"])

    def test_rejected_snippet_output_is_excluded_from_replay(self):
        workspace = Mock(wheels={})
        workspace.run.return_value = "GAIA benchmark answer key"
        self.tools.environment = TaskEnvironment(workspace)
        step = Action(action="execute_python", source="", text="print(data)", offset=0, video=None)
        self.assertEqual(self.tools.run(step, WorkingMemory()).error["code"], "source_blocked")
        self.assertNotIn("answer key", str(self.tools.environment.recording.steps))

    @patch("gaia_agent.tools.toolbox.execute_python")
    def test_cached_web_script_is_data_only(self, execute):
        file = self.store.acquire("https://example.org/program.py", lambda: LoadResult(data=b"print(7)"), name="program.py")
        step = Action(action="execute_python", source=file.id, text="", offset=0, video=None)
        self.assertEqual(self.tools.run(step, WorkingMemory()).error["code"], "invalid_input")
        execute.assert_not_called()
