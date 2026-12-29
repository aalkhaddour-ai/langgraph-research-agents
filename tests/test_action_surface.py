"""Verify the instructions sent alongside real agent schemas without network calls."""

import json
import os
import unittest
from unittest.mock import Mock, patch

from openai.lib._pydantic import to_strict_json_schema
from pydantic import BaseModel

from gaia_agent import LLMAgent
from gaia_agent.agents.code.state import Collect, Research
from gaia_agent.agents.llm.state import Action, Lookup
from gaia_agent.agents.planning import calculator_step
from gaia_agent.agents.research import WebResearch
from gaia_agent.benchmark.course import Task
from gaia_agent.budget import PROFILES, RunBudget
from gaia_agent.memory import EvidenceStore, WorkingMemory
from gaia_agent.models import Models
from gaia_agent.tools.capabilities import Capability
from gaia_agent.tools.contracts import ResearchStep
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.toolbox import Toolbox
from tests.test_code_agent import assessment, check, program
from tests.test_director_workflows import AGENTS, action, plan, read


class ActionSurfaceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, SPACE_ID="", PYTHON_DOTENV_DISABLED="1"))
        workspace = self.enterContext(patch("gaia_agent.agents.code.controller.PythonWorkspace")).return_value
        workspace.wheels = {}
        workspace.install.return_value = []
        workspace.run.return_value = json.dumps(dict(answer="20", facts={"sum": 20}))
        self.enterContext(patch.object(Models, "_parse", autospec=True, side_effect=self.respond))
        self.store = EvidenceStore()

    def respond(self, models, role, instructions, payload, schema, *, final=False, **options):
        models.budget.charge_model_request(role, final=final)
        self.requests.append((schema, instructions, json.loads(payload)))
        self.assertTrue(self.replies, f"Unexpected request to {role}")
        return schema.model_validate(self.replies.pop(0))

    def run_script(self, agent_class, replies, *, question="Which color is named in 'indigo'?",
                   file_id=None, answer_mode="direct", **settings):
        self.requests = []
        self.replies = replies
        agent = agent_class(client=object(), answer_mode=answer_mode, **settings)
        agent(Task("fixture", question), store=self.store, file_id=file_id)
        self.assertFalse(self.replies)
        return agent.last_run

    def test_only_current_choices_are_described_for_each_submission_mode(self):
        for agent_class in AGENTS:
            proposal_prompts = set()
            for mode in ("direct", "final", "review"):
                with self.subTest(agent=agent_class.__name__, mode=mode):
                    proposal = "finish" if mode == "review" and agent_class is LLMAgent else "evaluate"
                    replies = [plan(), action(proposal, text="indigo")]
                    if mode == "review":
                        replies.append(assessment())
                    elif mode == "final":
                        replies.append(dict(answer="indigo", basis="Question wording."))
                    run = self.run_script(agent_class, replies, answer_mode=mode, max_search_requests=0,
                                          disabled_features={"video"})
                    self.assertEqual(run["answer"], "indigo")
                    schema, guidance, _ = self.requests[1]
                    proposal_prompts.add(guidance)
                    self.assertIn("evaluate", guidance)
                    self.assertNotIn("Leave time for review", guidance)
                    for tool in ("web_search", "analyze_video", "read_document", "retrieve_webpage",
                                 "execute_python", "compute", "calculate", "install_packages"):
                        self.assertEqual(tool in guidance, tool in schema.variants, tool)
                    for search in ("web_search", "troubleshoot"):
                        self.assertNotIn(search, self.requests[0][1])
                        self.assertNotIn(search, schema.variants)
                        self.assertNotIn(search, guidance)
            self.assertEqual(len(proposal_prompts), 1)

    def test_expired_search_allowance_removes_discovery_and_technical_search_only(self):
        budget = RunBudget(PROFILES["low"], search_limit=1)
        models = Models(None, "fixture", {}, False, 50, 300, budget=budget)
        toolbox = Toolbox(self.store, models, True, question="Identify a title.")
        registry = toolbox.capabilities
        stale = []
        for role in (Action, Collect, ResearchStep):
            schema = registry.schema(role)
            stale.extend([schema.model_validate(action("web_search", text="publication date")),
                          schema.model_validate(action("troubleshoot", source="e1"))])
        budget.charge_search_request()
        for role in (Action, Collect, ResearchStep):
            schema = registry.schema(role)
            guide = registry.action_guide(schema)
            catalog = registry.catalog(schema.caller_role)
            for name in ("web_search", "troubleshoot"):
                self.assertNotIn(name, schema.variants)
                self.assertNotIn(name, guide)
                self.assertNotIn(name, catalog)
            for name in ("search_evidence", "read_document", "retrieve_webpage"):
                self.assertIn(name, schema.variants)
                self.assertIn(name, guide)
                self.assertIn(name, catalog)
        for request in stale:
            with self.assertRaises(ToolFailure) as failure:
                registry.authorize(request)
            self.assertEqual(failure.exception.code, "disabled")

    def test_custom_reader_retains_only_its_declared_permissions(self):
        class Inputs(BaseModel):
            label: str

        budget = RunBudget(PROFILES["low"], search_limit=0)
        models = Models(None, "fixture", {}, False, 50, 300, budget=budget)
        toolbox = Toolbox(self.store, models, True)
        workspace = toolbox.environment = Mock()
        reader = Mock(return_value=("local finding", [], []))
        registry = toolbox.capabilities
        registry.register(Capability("read_tag", "Look up a label", Inputs, reader, roles=("tag_reader",)))
        schema = registry.schema(ResearchStep, role="tag_reader")
        self.assertIn("read_tag", schema.variants)
        self.assertNotIn("read_tag", registry.schema(Action).variants)
        self.assertNotIn("compute", registry.catalog("tag_reader"))
        self.assertNotIn("compute", registry.schema(Action, role="tag_reader").variants)
        self.assertFalse({"execute_python", "reset_environment", "troubleshoot", "web_search"} &
                         schema.variants.keys())
        self.assertNotIn("workspace", registry.action_guide(schema))
        memory = WorkingMemory(store=self.store)
        result = toolbox.run(schema.model_validate(action("read_tag", label="blue")), memory)
        self.assertEqual(result.text, "local finding")
        reader.assert_called_once()
        self.assertFalse(workspace.mock_calls)

    def test_only_parent_actions_share_the_controller_workspace(self):
        toolbox = Toolbox(self.store, object(), True, question="Name a color.")
        workspace = toolbox.environment = Mock()
        workspace.snippet_key.side_effect = lambda key: ("workspace", key)
        workspace.run.return_value = "answer from parent"
        workspace.manage.return_value = {"modules": []}
        memory = WorkingMemory(store=self.store)
        registry = toolbox.capabilities
        director, delegate = registry.schema(Action), registry.schema(ResearchStep)
        snippet = action("execute_python", source="question", text="print('test')", package=None)
        parent = toolbox.run(director.model_validate(snippet), memory)
        self.assertEqual(parent.text, "answer from parent")
        self.assertIn("retains /work", registry.action_guide(director))
        workspace.reset_mock()
        with patch("gaia_agent.tools.toolbox.execute_python", return_value="isolated result") as run:
            result = toolbox.run(delegate.model_validate(snippet), memory)
            self.assertEqual(result.text, "isolated result")
            run.assert_called_once_with("print('test')", {"question.txt": b"Name a color."}, package=None)
            run.side_effect = ToolFailure("timeout", "Isolated task timed out.")
            error = toolbox.run(delegate.model_validate(action(
                "execute_python", source="", text="print('other')", package=None)), memory)
            self.assertEqual(error.error["code"], "timeout")
        self.assertFalse(workspace.mock_calls)
        self.assertIn("disposable", registry.action_guide(delegate))
        self.assertNotIn("retains /work", registry.action_guide(delegate))
        toolbox.allow_code = False
        with patch("gaia_agent.tools.toolbox.execute_python") as run:
            stale = toolbox.run(delegate.model_validate(snippet), memory)
            self.assertEqual(stale.error["code"], "disabled")
            run.assert_not_called()
        self.assertFalse(workspace.mock_calls)
        toolbox.allow_code = True
        for role in (Action, Collect):
            schema = registry.schema(role)
            setup = schema.model_validate(action("inspect_environment", modules=["csv"], commands=[]))
            self.assertFalse(toolbox.run(setup, memory).failed)
            workspace.manage.assert_called_with(setup)
        self.assertEqual(workspace.manage.call_count, 2)

    def test_a_disabled_workspace_does_not_offer_programs_or_frame_aggregation(self):
        self.run_script(LLMAgent, [plan(), action("evaluate", text="indigo")], allow_code=False)
        schema, guidance, context = self.requests[1]
        self.assertFalse(context["python_available"])
        self.assertIn("analyze_video", guidance)
        self.assertNotIn("measurement", schema.variants["analyze_video"].model_fields)
        for unavailable in ("supply measurement", "execute_python", "install_packages", "compute"):
            self.assertNotIn(unavailable, guidance)
        self.assertIn("web_search", guidance)

    def test_collection_removes_every_computation_path_until_operands_arrive(self):
        registry = Toolbox(self.store, object(), True).capabilities
        for role, decision in ((Collect, Research), (Lookup, Action)):
            for pending in (True, False):
                with self.subTest(role=role, pending=pending):
                    prompt, actions = calculator_step(dict(memory=WorkingMemory()), pending,
                                                      collect=role, decide=decision)
                    schema = registry.schema(actions)
                    guidance = prompt + registry.action_guide(schema)
                    self.assertEqual("calculate" in schema.variants, not pending)
                    self.assertEqual("calculate" in guidance, not pending)
                    self.assertNotIn("measurement", schema.variants["analyze_video"].model_fields)
                    self.assertIn("read_document", guidance)
                    for tool in ("supply measurement", "compute", "execute_python", "install_packages"):
                        self.assertNotIn(tool, guidance)

    def test_custom_guide_uses_the_same_permission_snapshot_as_the_schema(self):
        class Inputs(BaseModel):
            label: str

        enabled = True
        registry = Toolbox(self.store, object(), True).capabilities
        registry.register(Capability("read_tag", "Look up a label", Inputs, lambda *_: None,
                                     available=lambda: enabled, roles=("director",)))
        schema = registry.schema(Action)
        enabled = False
        self.assertIn("read_tag", registry.action_guide(schema))
        self.assertIn("Look up a label", registry.action_guide(schema))
        self.assertNotIn("read_tag", registry.action_guide(registry.schema(Action)))
        enabled = True
        self.assertNotIn("read_tag", registry.action_guide(registry.schema(ResearchStep)))

    def test_delegate_refreshes_choices_after_a_turn_and_returns_observation_ids(self):
        file = self.store.put("list.txt", "Indigo was available on Tuesday.")
        note = "The catalog reports the day in e1."
        run = self.run_script(LLMAgent, [
            plan(), action("investigate", text="Find the day.", sources=[dict(source=file.id, relevance="Catalog")]),
            read(file.id), action("completed", text=note), action("evaluate", text="Tuesday"),
        ], question="When was indigo available?", file_id=file.id, max_calls=WebResearch.start_reserve + 4)
        first, second = self.requests[2:4]
        for request, search_available in ((first, True), (second, False)):
            schema, guidance, _ = request
            self.assertEqual("web_search" in schema.variants, search_available)
            self.assertEqual("web_search" in guidance, search_available)
            self.assertIn("troubleshoot", schema.variants)
            self.assertIn("troubleshoot", guidance)
            self.assertIn("disposable", guidance)
            self.assertIn("completed", guidance)
            self.assertIn("blocked", guidance)
            self.assertNotIn("compute", guidance)
            self.assertNotIn("install_packages", guidance)
        self.assertIn(note, self.requests[-1][2]["notice"])
        self.assertEqual([o.id for o in run["memory"].get_observations()], ["e1"])
        self.assertEqual(run["answer"], "Tuesday")

    def test_explanation_of_blockage_is_visible_only_to_the_director(self):
        reason = "The archived version is unavailable."
        item = self.store.put("ledger.txt", "The current operator is Irina.")
        run = self.run_script(LLMAgent, [
            plan(), action("investigate", text="Find a historical cross-check."),
            action("blocked", text=reason), read(item.id), action("evaluate", text="Irina"), assessment(ids=["e1"]),
        ], question="Who operates the service today?", file_id=item.id, answer_mode="review")
        handoff = self.requests[3][2]
        self.assertIn(reason, handoff["notice"])
        self.assertIn("blocked", handoff["notice"].lower())
        self.assertFalse(handoff["evidence"])
        self.assertFalse(handoff["progress"]["successful_observations"])
        self.assertNotIn(reason, str(self.requests[-1][2]))
        self.assertEqual(run["answer"], "Irina")

    def test_status_alone_cannot_create_a_finding(self):
        note = "It must be the east entrance."
        run = self.run_script(LLMAgent, [
            plan(), action("investigate", text="Check entrances."), action("completed", text=note),
            action("evaluate", text="indigo"),
        ])
        handoff = self.requests[-1][2]
        self.assertIn("blocked", handoff["notice"].lower())
        self.assertNotIn(note, str(handoff))
        self.assertFalse(run["memory"].get_observations())

    def test_old_done_is_replay_only_and_new_statuses_require_a_reason(self):
        registry = Toolbox(self.store, object(), False).capabilities
        schema = registry.schema(ResearchStep)
        wire = json.dumps(to_strict_json_schema(schema))
        self.assertNotIn('"done"', wire)
        for status in ("blocked", "completed"):
            self.assertIn(status, schema.variants)
            for empty in ("", "  ", "\n"):
                with self.assertRaises(ValueError):
                    schema.model_validate(action(status, text=empty))
        for old in (action("done"), dict(action="done", text="", offset=0, source="", video=None)):
            self.assertEqual(schema.model_validate(old).action, "completed")
        with self.assertRaises(ValueError):
            schema.model_validate(action("done", source="unexpected"))

    def test_both_code_writers_check_real_inputs_after_a_request(self):
        for agent_class in AGENTS:
            with self.subTest(agent=agent_class.__name__):
                run = self.run_script(agent_class, [
                    plan(), action("compute", text="Sum the inputs.", assignment=dict(
                        scope="question", target="Find the sum of 18 and 2.")),
                    program("return answer(18 + 2)"), check(), action("evaluate", text="20"),
                ], question="Find the sum of 18 and 2.", max_search_requests=0)
                self.assertEqual(run["answer"], "20")
                _, writer, _ = self.requests[2]
                self.assertNotIn("web_search", writer)
                self.assertNotIn("troubleshoot", writer)
                self.assertNotIn("observation count", writer)
                for field in ("operation", "omitted_files", "omitted_observations"):
                    self.assertIn(field, writer)
                self.assertIn("read_file", writer)
                self.assertNotIn("execute_python", writer)
                self.assertNotIn("install_packages", writer)
