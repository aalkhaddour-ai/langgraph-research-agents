"""Only a final model decision may trigger a tool or submit an answer."""

import json
import os
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI

from gaia_agent import LLMAgent
from gaia_agent.agents.research import Page, Result, WebResearch
from gaia_agent.agents.settings import SearchConfig
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import ArtifactReference, EvidenceStore
from gaia_agent.tools.failures import ToolFailure
from tests.test_code_agent import assessment
from tests.test_director_workflows import AGENTS, action, plan, read
from tests.test_model_recovery import reply
from tests.workflow_requests import action_names


def turn(final, *, commentary=None):
    """Build one Responses turn with an optional, well-formed earlier action."""
    response = reply(json.dumps(final))
    response["output"][0].update(phase="final_answer", status="completed")
    if commentary:
        draft = reply(json.dumps(commentary))["output"][0]
        draft.update(id="msg_draft", phase="commentary", status="completed")
        response["output"].insert(0, draft)
    return response


class FinalDecisionFlow(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, SPACE_ID="", PYTHON_DOTENV_DISABLED="1"))
        self.enterContext(patch("gaia_agent.agents.code.controller.PythonWorkspace"))
        self.client = self.enterContext(OpenAI(
            api_key="fixture", base_url="https://mock.invalid/v1", max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(self.deliver))))
        self.store = EvidenceStore()
        self.other = self.store.put("notes.txt", "Old label: red.")

    def deliver(self, request):
        self.assertEqual(request.url.host, "mock.invalid")
        self.requests.append(json.loads(request.content))
        self.assertTrue(self.responses, "Unexpected extra model request")
        return httpx.Response(200, json=self.responses.pop(0))

    def test_external_fact_starts_with_a_real_check_without_inventing_a_required_source(self):
        task = Task("opening", "Which entrance did the museum reopen last spring?")
        pending = plan()
        pending["outcome"]["external_facts"] = ["The entrance reopened last spring"]
        address = "https://example.org/bulletin.txt"
        for agent_class in AGENTS:
            with self.subTest(agent=agent_class.__name__), patch(
                    "gaia_agent.tools.sources.fetch_url", return_value=(b"West entrance", "notice.txt", "text/plain")) as fetch:
                self.requests = []
                self.responses = [turn(pending), turn(read(address), commentary=read(self.other.id)),
                                  turn(action("evaluate", text="West")), turn(dict(answer="West"))]
                agent = agent_class(self.client, max_calls=10)
                self.assertEqual(agent(task).answer, "West")
                _, first, after_read, _ = self.requests
                self.assertTrue({"finish", "evaluate"}.isdisjoint(action_names(first)))
                self.assertIn("web_search", action_names(first))
                initial = json.loads(first["input"])
                self.assertEqual(initial["external_facts"], pending["outcome"]["external_facts"])
                self.assertFalse(initial["requirements"]["web_search"])
                self.assertFalse(initial["requirements"].get("named_sources"))
                self.assertIn("evaluate", action_names(after_read))
                self.assertNotIn("external_facts", json.loads(after_read["input"]))
                fetch.assert_called_once()

    def test_optional_check_must_fit_the_budget_and_cannot_enable_search(self):
        pending = plan()
        pending["outcome"]["external_facts"] = ["The current time zone"]
        task = Task("zone", "What time zone does the city use in winter?")
        for agent_class in AGENTS:
            for calls, allowance in ((3, 5), (10, 0)):
                with self.subTest(agent=agent_class.__name__, calls=calls):
                    self.requests = []
                    self.responses = [turn(pending), turn(action("evaluate", text="CET")), turn(dict(answer="CET"))]
                    agent = agent_class(self.client, max_calls=calls, search=SearchConfig(allowance=allowance))
                    self.assertEqual(agent(task).answer, "CET")
                    self.assertIn("evaluate", action_names(self.requests[1]))
                    self.assertNotIn("web_search", action_names(self.requests[1]))
                    self.assertEqual(agent.last_run["calls"], 3)
                    self.assertFalse(agent.last_run["memory"].events)

    def test_unchanged_material_is_reported_once_and_unaffordable_search_disappears(self):
        task = Task("doors", "Which entrance reopened?")
        url = "https://example.org/notice"
        data = "West entrance reopened."

        def bulletin(researcher, need, **options):
            page = Page(url, data, researcher.store.put("news.txt", data).id)
            return Result("One bulletin.", [page], [url])

        for agent_class in AGENTS:
            with self.subTest(agent=agent_class.__name__), patch.object(
                    WebResearch, "run", autospec=True, side_effect=bulletin) as research:
                self.requests = []
                self.responses = [turn(plan()), turn(action("web_search", text="opening bulletin")),
                                  turn(action("web_search", text="alternative entrance records")),
                                  turn(action("evaluate", text="West")), turn(dict(answer="West"))]
                agent = agent_class(self.client, max_calls=10)
                self.assertEqual(agent(task).answer, "West")
                _, first, second, third, _ = self.requests
                self.assertIn("web_search", action_names(first))
                self.assertIn("web_search", action_names(second))
                self.assertNotIn("web_search", action_names(third))
                decision = json.loads(third["input"])
                self.assertEqual(decision["progress"]["new_evidence_since_plan"], 1)
                self.assertIn("repeated", decision["last_result"])
                self.assertIn("evaluate", action_names(third))
                self.assertEqual(research.call_count, 2)

    def test_an_empty_last_decision_ends_unresolved_without_a_placeholder_or_crash(self):
        task = Task("color", "What color is the rear door?")
        for agent_class in AGENTS:
            with self.subTest(agent=agent_class.__name__):
                self.requests = []
                self.responses = [turn(plan()), turn(read(self.other.id)),
                                  turn(dict(answer="", best_guess="", basis="The door is missing."))]
                agent = agent_class(self.client, max_calls=3)
                prediction = agent(task, store=self.store, attachments=[self.other])
                self.assertEqual(len(agent.last_run["memory"].get_observations(evidence_only=True)), 1)
                self.assertEqual((prediction.answer, prediction.metadata["status"]), ("", "unresolved"))
                self.assertFalse(prediction.metadata["verified"])
                self.assertIn("No concrete answer", agent.last_run["explanation"]["stopped"])
                self.assertFalse(self.responses)

    def test_invalid_calculator_instruction_never_reaches_the_tool_and_can_be_repaired(self):
        task = Task("seats", "There are 6 rows of 18 seats. How many seats are there?")
        target = dict(scope="question", target=task.question, subgoal_id=None)
        for agent_class in AGENTS:
            with self.subTest(agent=agent_class.__name__):
                self.requests = []
                self.responses = [turn(plan()),
                                  turn(action("calculate", text="Find the total seats.", assignment=target)),
                                  turn(action("calculate", text="6 * 18", assignment=target)),
                                  turn(dict(answer="108"))]
                agent = agent_class(self.client, max_calls=4)
                self.assertEqual(agent(task).answer, "108")
                memory = agent.last_run["memory"]
                self.assertEqual([(event.operation, event.status) for event in memory.events],
                                 [("calculate", "success")])
                self.assertEqual(memory.get_observations()[0].provenance["expression"], "6 * 18")
                self.assertFalse(self.responses)

    def test_short_supplied_documents_preserve_both_sides_of_a_lookup(self):
        question = Task("workshop", "Using both files, which room hosts the workshop with a vacancy?")
        sessions = self.store.put("registration.txt", "S12 is full. S91 has one vacancy.")
        rooms = self.store.put("building.md", "S12 is in Cedar. S91 is in Maple.")
        inputs = [ArtifactReference(item.id, required=True) for item in (sessions, rooms)]
        for agent_class in AGENTS:
            with self.subTest(agent=agent_class.__name__):
                self.requests = []
                self.responses = [turn(plan()),
                                  turn(action("read_document", source=sessions.id, text="Which session has space?")),
                                  turn(action("read_document", source=rooms.id, text="Where is S91?")),
                                  turn(action("evaluate", text="Maple")), turn(dict(answer="Maple"))]
                agent = agent_class(self.client, max_calls=5)
                result = agent(question, store=self.store, attachments=inputs)
                self.assertEqual(result.answer, "Maple")
                self.assertEqual(agent.last_run["calls"], 5)
                evidence = agent.last_run["memory"].get_observations(evidence_only=True)
                self.assertEqual([row.text for row in evidence], [self.store.read(item.id).decode()
                                                                  for item in (sessions, rooms)])
                for row in evidence:
                    self.assertTrue(row.provenance["extracted_text"])
                    self.assertNotIn("task_instruction_source", row.provenance)
                self.assertEqual(len(json.loads(self.requests[-2]["input"])["evidence"]), 2)

    def test_failed_optional_check_allows_a_different_strategy_without_a_false_reading(self):
        pending = plan()
        pending["outcome"]["external_facts"] = ["The translation of the label"]
        task = Task("translation", "Which color is verde in English? You may consult a dictionary.")
        address = "https://example.org/colors.txt"
        for agent_class in AGENTS:
            with self.subTest(agent=agent_class.__name__), patch(
                    "gaia_agent.tools.sources.fetch_url", side_effect=ToolFailure("missing", "No entry.")):
                self.requests = []
                self.responses = [turn(pending), turn(read(address)), turn(action("evaluate", text="green"))]
                agent = agent_class(self.client, max_calls=10, answer_mode="direct")
                self.assertEqual(agent(task).answer, "green")
                self.assertNotIn("evaluate", action_names(self.requests[1]))
                self.assertIn("evaluate", action_names(self.requests[2]))
                self.assertFalse(agent.last_run["memory"].get_observations(evidence_only=True))
                self.assertFalse(agent.last_run["verified"])

    def test_premature_submission_requires_fresh_decision_and_actual_read(self):
        card = self.store.put("current.txt", "Current label: green.")
        inputs = [ArtifactReference(card.id, required=True), self.other]
        for agent_class in AGENTS:
            with self.subTest(agent=agent_class.__name__):
                submit = "finish" if agent_class is LLMAgent else "evaluate"
                self.requests = []
                self.responses = [
                    turn(plan()),
                    turn(action(submit, text="red"), commentary=read(self.other.id)),
                    turn(read(card.id)),
                    turn(action(submit, text="green")),
                    turn(assessment(ids=["e1"])),
                ]
                agent = agent_class(self.client, answer_mode="review")
                prediction = agent(Task("card", "What is the current label?"),
                                   store=self.store, attachments=inputs)
                self.assertFalse(self.responses)
                self.assertEqual(prediction.answer, "green")
                self.assertTrue(prediction.metadata["verified"])

                _, premature, recovery, submission, review = self.requests
                for request in (premature, recovery):
                    choices = action_names(request)
                    self.assertIn("read_file", choices)
                    self.assertTrue({"finish", "evaluate"}.isdisjoint(choices))
                    context = json.loads(request["input"])
                    self.assertFalse(context["evidence"])
                    self.assertFalse(context["attempts"])
                    self.assertIn(card.id, context["requirements"]["required_sources"])
                previous_input = json.loads(premature["input"])
                fresh_input = json.loads(recovery["input"])
                self.assertEqual(fresh_input["calls"], previous_input["calls"] + 1)
                self.assertTrue(fresh_input["notice"])
                self.assertIn(submit, action_names(submission))
                self.assertEqual(json.loads(review["input"])["candidate"], "green")

                run = agent.last_run
                self.assertEqual(run["calls"], 5)
                self.assertEqual([attempt["candidate"] for attempt in run["attempts"]], ["green"])
                event, = run["memory"].events
                self.assertEqual((event.operation, event.input_refs), ("read_file", (card.id,)))
                reading, = run["memory"].get_observations()
                self.assertIn("green", reading.text)

    def test_allowed_final_submission_skips_competing_tool_commentary(self):
        for agent_class in AGENTS:
            with self.subTest(agent=agent_class.__name__):
                submit = "finish" if agent_class is LLMAgent else "evaluate"
                self.requests = []
                self.responses = [
                    turn(plan()), turn(action(submit, text="amber"), commentary=read(self.other.id)),
                    turn(assessment()),
                ]
                agent = agent_class(self.client, answer_mode="review")
                result = agent(Task("color", "The badge is amber. What color is the badge?"),
                               store=self.store, file_id=self.other.id)
                self.assertFalse(self.responses)
                self.assertTrue({"read_file", submit} <= action_names(self.requests[1]))
                self.assertEqual(result.answer, "amber")
                self.assertTrue(result.metadata["verified"])
                self.assertEqual(agent.last_run["calls"], 3)
                self.assertFalse(agent.last_run["memory"].events)
                self.assertFalse(agent.last_run["memory"].get_observations())
