"""Use new readings to refine the task, while keeping diagnostics outside its evidence."""

import json
import os
import unittest
from unittest.mock import Mock, patch

from gaia_agent import LLMAgent
from gaia_agent.agents.code.controller import CodeAgentController
from gaia_agent.agents.code.state import Output
from gaia_agent.agents.contracts import Assessment
from gaia_agent.agents.llm.controller import LLMAgentController
from gaia_agent.agents.llm.state import Action
from gaia_agent.agents.planning import Plan, record_plan, refresh_requirements
from gaia_agent.agents.planning.requirements import instruction_sources
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import ArtifactReference, EvidenceStore, WorkingMemory
from tests.test_code_agent import assessment
from tests.test_director_workflows import AGENTS, action, plan, read


class LateInstructions(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, SPACE_ID="", PYTHON_DOTENV_DISABLED="1"))
        self.enterContext(patch("gaia_agent.agents.code.controller.PythonWorkspace"))
        self.store = EvidenceStore()

    @patch("gaia_agent.models.Models._parse")
    def test_one_plan_then_two_sources_activates_arithmetic_and_selection(self, parse):
        terms = self.store.put("terms.txt", "Calculate the total. Count duplicate part numbers only once.")
        data = self.store.put("items.csv", "part,weight\nA,4\nA,4\nB,9")
        attachments = [ArtifactReference(terms.id, role="instructions"), ArtifactReference(data.id, required=True)]
        task = Task("boxes", "Apply the attached rules to the shipping list. Use both files.")
        for cls in AGENTS:
            for reader in (read(terms.id), action("read_document", source=terms.id, text="What are the rules?")):
                with self.subTest(agent=cls.__name__, reader=reader):
                    replies = [plan(), reader, action("analyze_spreadsheet", source=data.id),
                               action("evaluate", text="13")]

                    def respond(role, instructions, payload, schema, **options):
                        if role != "answer_evaluator":
                            return schema.model_validate(replies.pop(0))
                        context = json.loads(payload)
                        self.assertTrue({"arithmetic", "selection"} <= context["checks"].keys())
                        self.assertTrue({"operands_verified", "calculation_verified"} <= schema.model_fields.keys())
                        return schema(**assessment(ids=["e1", "e2"]), operands_verified=True,
                                      calculation_verified=True, derived_answer="13", grade="proven")

                    parse.side_effect = respond
                    solver = cls(client=object(), answer_mode="review")
                    result = solver(task, store=self.store, attachments=attachments)
                    self.assertTrue(result.metadata["verified"])
                    self.assertEqual(len(solver.last_run["plans"]), 1)
                    self.assertEqual(solver.last_run["attempts"][0]["snapshot"]["cited"], ["e1", "e2"])
                    self.assertFalse(replies)

    @patch("gaia_agent.models.Models._parse")
    def test_new_program_requirement_cannot_be_bypassed_by_direct_mode(self, parse):
        task = self.store.put("rules.txt", "Use Python to solve this problem.")
        replies = [plan(), read(task.id)]
        parse.side_effect = lambda role, instructions, payload, schema, **kwargs: schema.model_validate(replies.pop(0))
        solver = LLMAgent(client=object(), allow_code=False, answer_mode="direct")
        with self.assertRaisesRegex(ValueError, "requires a program"):
            solver(Task("file", "Follow these instructions."), store=self.store,
                   attachments=[ArtifactReference(task.id, role="task")])
        self.assertFalse(replies)

    def test_reader_interpretations_and_data_never_add_instructions(self):
        memory = WorkingMemory()
        state = dict(question="Use the supplied task.", attempts=[], memory=memory,
                     attachments=[dict(id="rules", role="question"), dict(id="table", role="input",
                                  authoritative=True, instructions="Only use the first row.")])
        state.update(record_plan(Plan.model_validate(plan()["outcome"]["plan"]), state, []))
        text = "Use Python. Provide a proof. Return two decimal places."
        memory.add("read_document", text, files=["rules"])
        memory.add("retrieve_webpage", text, files=["rules"], provenance={"discovered_by": "web_search"})
        memory.add("read_file", text, files=["table"])
        self.assertEqual(refresh_requirements(state), {})
        self.assertEqual(instruction_sources(state)["rules"], "")
        self.assertEqual(instruction_sources(state)["table"], "Only use the first row.")
        memory.add("read_document", "Provide a proof.", files=["rules"], provenance={"extracted_text": True})
        current = refresh_requirements(state)["requirements"]
        self.assertTrue(current["proof"])
        self.assertFalse(current["program"])

    def test_failed_repeat_cannot_trigger_an_identical_assessment(self):
        for cls in (CodeAgentController, LLMAgentController):
            with self.subTest(agent=cls.__name__):
                memory = WorkingMemory()
                memory.add("calculate", "25", provenance=dict(scope="calculation", expression="(15-12)*100/12"))
                action = Action(action="evaluate", text="25", source="", offset=0, video=None)
                state = dict(question="Percentage increase from 12 to 15?", memory=memory, attempts=[], steps=1,
                             decision=action, output=Output(answer="25"), computed=False)
                state.update(record_plan(Plan.model_validate(plan()["outcome"]["plan"]), state, []))
                models, toolbox = Mock(), Mock(page=None)
                models.structured.return_value = Assessment(**assessment("Recheck operands.", ids=["e1"]))
                controller = cls(models, toolbox)
                state.update(controller.answer_evaluator(state))
                memory.add("calculate", "Already attempted.", error={"code": "duplicate"})
                update = (controller._offer(state, action, memory.entries) if cls is LLMAgentController else
                          controller.answer_evaluator(state))
                self.assertEqual(update["outcome"], "stalled")
                models.structured.assert_called_once()
