"""Exercise setup at the stall boundary without contacting a package registry."""

import json
import unittest

from gaia_agent import LLMAgent
from gaia_agent.benchmark.course import Task
from gaia_agent.budget import BudgetProfile
from gaia_agent.tools.failures import ToolFailure
from tests import test_director_workflows as workflow
from tests.test_code_agent import assessment, check, program
from tests.test_director_workflows import AGENTS, action, plan


class SetupRecovery(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver
    profile = BudgetProfile(stall_threshold=1, blocker_threshold=2)
    task = Task("export", "Which color is recorded in the sample?")
    snippet = action("execute_python", source="", text="import palette\nprint(palette.sample())", package=None)
    install = action("install_packages", packages=["palette"])

    def test_dependency_change_leaves_room_for_the_failed_operation(self):
        compute = action("compute", text=self.task.question,
                         assignment=dict(scope="question", target=self.task.question))
        code = program("import palette\nreturn answer(palette.sample())")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                missing = ToolFailure("module_missing", "Missing palette")
                self.workspace.install.return_value = ["palette==1"]
                if cls is LLMAgent:
                    self.workspace.run.side_effect = [missing, "blue"]
                    self.replies = [plan(), self.snippet, self.install, self.snippet,
                                    action("finish", text="blue"), assessment(ids=["e3"])]
                else:
                    self.workspace.run.side_effect = [missing, missing, json.dumps(dict(answer="blue"))]
                    self.replies = [plan(), compute, code, code, self.install, compute, code, check(),
                                    action("evaluate", text="blue"), assessment()]
                agent = cls(self.client, answer_mode="review", profile=self.profile)
                result = agent(self.task)
                self.assertEqual(result.answer, "blue")
                self.assertTrue(result.metadata["verified"])
                memory = agent.last_run["memory"]
                self.assertTrue(any(event.operation == "install_packages" for event in memory.events))
                self.assertFalse(any(row.tool == "install_packages" for row in memory.get_observations()))
                self.assertFalse(self.replies)

    def test_empty_install_and_unrelated_setup_do_not_reset_stalls(self):
        for reason, pins in (("module_missing", []), ("execution_failed", ["palette==1"])):
            with self.subTest(reason=reason):
                self.workspace.run.side_effect = [ToolFailure(reason, "Failure")]
                self.workspace.install.return_value = pins
                self.replies = [plan(), self.snippet, self.install, dict(answer="gray", basis="Unconfirmed")]
                agent = LLMAgent(self.client, profile=self.profile)
                result = agent(self.task)
                self.assertFalse(result.metadata["verified"])
                self.assertEqual(agent.last_run["stalled"], 2)
                self.assertFalse(self.replies)

    def test_changing_dependencies_alone_cannot_keep_a_run_alive(self):
        self.workspace.run.side_effect = [ToolFailure("module_missing", "Missing palette")]
        self.workspace.install.side_effect = [["palette==1"], ["palette==2"], ["palette==3"]]
        self.replies = [plan(), self.snippet, self.install, action("install_packages", packages=["palette==2"]),
                        action("install_packages", packages=["palette==3"]), dict(answer="gray", basis="Unconfirmed")]
        agent = LLMAgent(self.client, profile=self.profile)
        result = agent(self.task)
        self.assertFalse(result.metadata["verified"])
        self.assertEqual(agent.last_run["stalled"], 2)
        self.assertEqual(agent.last_run["memory"].progress, 0)
        self.assertFalse(self.replies)
