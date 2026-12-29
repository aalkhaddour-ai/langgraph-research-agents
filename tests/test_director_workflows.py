"""Drive both real graph builders with explicit actions and an offline transport."""

import json
import os
import unittest
from threading import Event
from unittest.mock import patch

import httpx
from openai import OpenAI

from gaia_agent import CodeAgent, LLMAgent
from gaia_agent.benchmark.course import Task
from gaia_agent.budget import BudgetProfile, RunCancelled
from gaia_agent.memory import ArtifactReference, EvidenceStore
from gaia_agent.tools.failures import ToolFailure
from tests.test_code_agent import assessment, check, program


def plan(**fields):
    core = dict(understanding=dict(goal="Identify the requested value", constraints=[], givens=[],
                                   open_questions=[]), output_contract={}, subgoals=[])
    return dict(outcome=dict(kind="plan_ready", plan=core | fields))


def action(name, **fields):
    return dict(step=dict(action=name, **fields))


def read(item):
    return action("read_file", source=item, offset=0)


AGENTS = (LLMAgent, CodeAgent)


class DirectorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, SPACE_ID="", PYTHON_DOTENV_DISABLED="1"))
        self.workspace = self.enterContext(patch("gaia_agent.agents.code.controller.PythonWorkspace")).return_value
        self.workspace.wheels = {}
        self.workspace.install.return_value = []
        self.requests = []
        self.client = self.enterContext(OpenAI(
            api_key="fixture", base_url="https://mock.invalid/v1", max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(self.deliver))))

    def deliver(self, request):
        self.assertEqual(request.url.host, "mock.invalid")
        body = json.loads(request.content)
        name = body["text"]["format"]["name"]
        payload = body["input"]
        self.requests.append((name, json.loads(payload) if isinstance(payload, str) else payload))
        self.assertTrue(self.replies, f"Unexpected request to {name}")
        answer = self.replies.pop(0)
        if callable(answer):
            answer = answer()
        part = dict(type="output_text", text=json.dumps(answer), annotations=[])
        message = dict(type="message", role="assistant", id="msg", content=[part])
        return httpx.Response(200, json=dict(object="response", id="resp", status="completed",
                                              model="fixture", output=[message]))

    def test_shortest_success_all_modes_at_minimum(self):
        for cls in AGENTS:
            for mode, fallback, minimum in (("review", True, 4), ("review", False, 3),
                                             ("direct", True, 3), ("final", True, 3)):
                with self.subTest(agent=cls.__name__, mode=mode, fallback=fallback):
                    options = dict(answer_mode=mode, force_best_answer=fallback)
                    with self.assertRaisesRegex(ValueError, f"at least {minimum}"):
                        cls(self.client, max_calls=minimum - 1, **options)
                    self.replies = [plan(), action("evaluate", text="amber")]
                    if mode == "review":
                        self.replies.append(assessment())
                    elif mode == "final":
                        self.replies.append(dict(answer="amber"))
                    solver = cls(self.client, max_calls=minimum, **options)
                    result = solver(Task("marker", "What color is amber?"))
                    self.assertEqual(result.answer, "amber")
                    self.assertFalse(self.replies)
                    self.assertEqual(result.metadata["verified"], mode == "review")
                    self.assertEqual(solver.last_run["calls"], 2 + int(mode != "direct"))
                    self.assertEqual(solver.last_run["route"], "answer_assembler")
                    expected_roles = ["planner", "director" if cls is LLMAgent else "researcher"]
                    if mode == "review":
                        expected_roles.append("answer_evaluator")
                    elif mode == "final":
                        expected_roles.append("final_decision")
                    self.assertEqual([row["role"] for row in solver.usage], expected_roles)
                    self.assertEqual([row["model_role"] for row in solver.usage], expected_roles)

    def test_window_restarts_preserve_reviews_artifacts_and_call_accounting(self):
        source = EvidenceStore()
        files = [source.put(f"stage-{i}.txt", f"Mark {i}") for i in range(5)]
        for cls in AGENTS:
            for distance in (2, 6):
                with self.subTest(agent=cls.__name__, reassessment=distance):
                    self.replies = [plan(), *(read(item.id) for item in files), action("evaluate", text="4"),
                                    assessment(ids=["e5"])]
                    profile = BudgetProfile(max_calls=None, timeout=None, window_steps=10, reassess_at=distance)
                    solver = cls(self.client, answer_mode="review", profile=profile)
                    result = solver(Task("marks", "What number is in the last file?"),
                                    store=source, attachments=files)
                    self.assertTrue(result.metadata["verified"])
                    self.assertEqual((result.answer, solver.last_run["calls"]), ("4", 8))
                    self.assertFalse(self.replies)
                    self.assertGreaterEqual(solver.last_run["windows"], 2)
                    self.assertEqual(solver.last_run["plan_revision"], 1)
                    self.assertEqual(solver.last_run["attempts"][0]["snapshot"]["cited"], ["e5"])
                    self.assertEqual(len(solver.last_run["memory"].get_observations()), 5)

    def test_cancel_during_persistent_planning_never_selects_an_answer(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                cancellation = Event()
                self.replies = [lambda: cancellation.set() or plan()]
                solver = cls(self.client, profile="persistent", cancellation=cancellation)
                with self.assertRaises(RunCancelled):
                    solver(Task("cancel", "Where is the next meeting?"))
                self.assertIsNone(solver.last_run)
                self.assertFalse(self.replies)

    def test_planner_receives_requested_context_before_first_plan(self):
        source = EvidenceStore()
        item = source.put("assignment.txt", "Use the word teal as the answer.")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                self.replies = [dict(outcome=dict(kind="context_required", missing="The requested deliverable",
                                                 reason="The file defines the task.", sources=[item.id])),
                                plan(), action("evaluate", text="teal"), assessment(ids=["e1"])]
                solver = cls(self.client, answer_mode="review")
                result = solver(Task("context", "Answer the question in this file."),
                                store=source, attachments=[ArtifactReference(item.id, role="question")])
                self.assertEqual(result.answer, "teal")
                self.assertTrue(result.metadata["verified"])
                self.assertEqual([name for name, _ in self.requests[:2]], ["Plan", "Plan"])
                self.assertIsNone(self.requests[1][1]["plan"])
                self.assertIn("teal", self.requests[1][1]["evidence"][0]["text"])
                self.assertEqual(len(solver.last_run["plans"]), 1)
                self.assertIsNone(solver.last_run["pending_context"])
                self.assertEqual(len(solver.last_run["memory"].get_observations()), 1)

    def test_task_document_supplies_verbatim_context_before_planning(self):
        from scripts.workflow_comparison import fixture

        question, files = fixture("document")
        source = EvidenceStore()
        document = source.put(*next(iter(files.items())))
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                self.replies = [dict(outcome=dict(kind="context_required", missing="The task in the report",
                                                  reason="We need the question.", sources=[document.id])),
                                plan(output_contract=dict(kind="integer")), action("evaluate", text="63")]
                solver = cls(self.client, answer_mode="direct")
                result = solver(Task("context", question), store=source,
                                attachments=[ArtifactReference(document.id, role="question", required=True)])
                self.assertEqual(result.answer, "63")
                self.assertEqual([name for name, _ in self.requests[:2]], ["Plan", "Plan"])
                self.assertEqual(len(self.requests), 3)
                reading, = self.requests[1][1]["evidence"]
                self.assertIn("Units returned", reading["text"])
                self.assertIn("How many units were accepted", reading["text"])
                self.assertIn("Return just the integer.", reading["text"])
                self.assertEqual(reading["files"], [document.id])
                self.assertTrue(reading["provenance"]["extracted_text"])

    def test_scoped_computation_is_only_an_intermediate_finding(self):
        target = dict(id="subtotal", target="First box", depends_on=[], success_criteria="Count first box only")
        assignment = dict(scope="subgoal", target=target["target"], subgoal_id=target["id"])
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                self.workspace.run.return_value = json.dumps(dict(answer="6", facts={"box": 6}))
                self.replies = [plan(subgoals=[target]), action("compute", text="First box", assignment=assignment),
                                program("return answer(2 * 3, facts={'box': 2 * 3})"), check(),
                                action("evaluate", text="9")]
                solver = cls(self.client, answer_mode="direct")
                result = solver(Task("boxes", "Two rows of three in box A, three in B. How many in both?"))
                self.assertEqual(result.answer, "9")
                self.assertEqual(result.metadata["status"], "unreviewed")
                self.assertFalse(self.replies)
                self.assertEqual(self.requests[2][1]["assignment"], assignment)
                self.assertEqual(solver.last_run["memory"].get_observations(subgoal_id="subtotal")[0].text, "6")
                self.assertNotIn("Assessment", [role for role, _ in self.requests])

    def test_need_resumes_same_program_with_new_authorized_input(self):
        store = EvidenceStore()
        item = store.put("bins.txt", "8")
        question = "Which number is on the label?"
        pending = dict(request=dict(action="read_file", source=item.id))
        solved = dict(answer="8", evidence=["e1"], facts={"label": 8})
        code = (f'if not inputs["observations"]:\n    return need("read_file", source="{item.id}")\n'
                'row = inputs["observations"][0]\nreturn answer(row["text"], [row["id"]], {"label": int(row["text"])})')
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                self.workspace.run.side_effect = [json.dumps(pending), json.dumps(solved)]
                self.replies = [plan(), action("compute", text=question,
                                               assignment=dict(scope="question", target=question)),
                                program(code), check(), action("evaluate", text="8"), assessment(ids=["e1", "e2"] if cls is LLMAgent else ["e1"])]
                solver = cls(self.client, answer_mode="review")
                result = solver(Task("label", question), store=store, file_id=item.id)
                self.assertTrue(result.metadata["verified"])
                self.assertEqual(result.answer, "8")
                run = solver.last_run
                self.assertEqual(len(run["programs"]), 1)
                self.assertEqual([entry["version"] for entry in run["executions"]], [1, 1])
                self.assertEqual([entry["bound_observations"] for entry in run["executions"]], [[], ["e1"]])
                self.assertEqual(run["calls_by_role"]["code_writer"], 1)
                self.assertEqual(run["calls_by_role"]["answer_evaluator"], 1)
                self.assertEqual(run["calls_by_role"]["program_reviewer"], 1)
                self.assertFalse(self.replies)

    def test_repeated_need_returns_to_writer_and_can_recover_after_a_window(self):
        question = "What is two plus three?"
        request = json.dumps(dict(request=dict(action="list_artifacts")))
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                self.workspace.run.side_effect = [request, request, '{"answer":"5"}']
                self.replies = [plan(), action("compute", text=question,
                                               assignment=dict(scope="question", target=question)),
                                program('return need("list_artifacts")', stage="collect"),
                                program("return answer(2 + 3)"), check(), action("evaluate", text="5")]
                profile = BudgetProfile(max_calls=None, timeout=None, window_steps=10, reassess_at=4)
                solver = cls(self.client, profile=profile, answer_mode="direct")
                result = solver(Task("sum", question))
                self.assertEqual(result.answer, "5")
                self.assertFalse(self.replies)
                self.assertIn("Reassess", self.requests[3][1]["correction"])
                self.assertEqual([e["version"] for e in solver.last_run["executions"]], [1, 1, 2])
                events = solver.last_run["memory"].events
                self.assertEqual(sum(event.operation == "list_artifacts" for event in events), 1)
                self.assertGreater(solver.last_run["windows"], 0)

    def test_new_finding_permits_a_fresh_catalog_request_for_one_program(self):
        store = EvidenceStore()
        file = store.put("bins.txt", "8")
        question = "Which number is on the label?"
        catalog = json.dumps(dict(request=dict(action="list_artifacts")))
        read_label = json.dumps(dict(request=dict(action="read_file", source=file.id)))
        answer = json.dumps(dict(answer="8", evidence=["e2"], facts={"label": 8}))
        code = ('if not inputs.get("operation") or inputs["operation"]["tool"] == "read_file":\n'
                '    return need("list_artifacts")\n'
                'if not inputs["observations"]:\n    return need("read_file", source=inputs["attachment"]["id"])\n'
                'row = inputs["observations"][0]\nreturn answer(row["text"], [row["id"]])')
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.workspace.run.side_effect = [catalog, read_label, catalog, answer]
                self.replies = [plan(), action("compute", text=question,
                                               assignment=dict(scope="question", target=question)),
                                program(code), check(), action("evaluate", text="8")]
                solver = cls(self.client, profile="persistent", answer_mode="direct")
                result = solver(Task("label", question), store=store, file_id=file.id)
                self.assertEqual(result.answer, "8")
                self.assertFalse(self.replies)
                self.assertEqual(len(solver.last_run["programs"]), 1)
                self.assertEqual(len(solver.last_run["executions"]), 4)

    def test_unchanged_program_input_requests_reach_the_configured_blocker(self):
        question = "What is two plus three?"
        request = json.dumps(dict(request=dict(action="list_artifacts")))
        for cls in AGENTS:
            for threshold in (3, 5):
                with self.subTest(agent=cls.__name__, blocker_threshold=threshold):
                    self.requests.clear()
                    self.workspace.run.side_effect = [request] * threshold
                    draft = program('return need("list_artifacts")', stage="collect")
                    self.replies = [plan(), action("compute", text=question,
                                                   assignment=dict(scope="question", target=question)),
                                    *([draft] * (threshold - 1))]
                    # The parent can still choose an independently supported alternative.
                    self.replies.append(action("evaluate", text="5") if cls is LLMAgent else dict(answer="5"))
                    profile = BudgetProfile(max_calls=None, timeout=None, window_steps=10, reassess_at=4,
                                            stall_threshold=2, blocker_threshold=threshold)
                    solver = cls(self.client, profile=profile, answer_mode="direct")
                    result = solver(Task("sum", question))
                    self.assertEqual(result.answer, "5")
                    self.assertFalse(self.replies)
                    self.assertEqual(len(solver.last_run["executions"]), threshold)
                    self.assertIn("Repeated input request", str(self.requests[-1][1]))
                    self.assertFalse(result.metadata["verified"])

    def test_denied_mandatory_url_blocks_fallback_across_both_graphs(self):
        url = "https://example.org/records.txt"
        with patch("gaia_agent.tools.sources.fetch_url", side_effect=ToolFailure("access_denied", "Denied")):
            for cls in AGENTS:
                with self.subTest(agent=cls.__name__):
                    self.replies = [plan(), read(url)]
                    solver = cls(self.client, answer_mode="review", max_calls=4)
                    result = solver(Task("denied", f"Use {url} to find the depot name."))
                    self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                    self.assertRegex(result.metadata["gaps"], "Required source.*records.txt")
                    self.assertFalse(solver.last_run["verified"])
                    self.assertFalse(self.replies)

    def test_acquired_input_at_stall_boundary_can_still_be_read(self):
        url = "https://example.org/depot"
        def use_cached_input():
            evidence = self.requests[-1][1]["evidence"]
            last = next(r for r in evidence if r["tool"] == "retrieve_webpage")
            self.assertEqual(last["error"]["code"], "format_mismatch")
            file_id, = last["files"]
            return read(file_id)

        for cls in AGENTS:
            with self.subTest(agent=cls.__name__), patch(
                    "gaia_agent.tools.sources.fetch_url",
                    return_value=(b"depot,gate\nSouth,Hart\n", "locations.csv", "text/csv")) as fetch:
                self.requests.clear()
                self.replies = [plan(), *(read(f"file_missing{i}") for i in range(3)),
                                action("retrieve_webpage", source=url, text="Identify the gate"),
                                use_cached_input, action("evaluate", text="Hart"),
                                dict(decision="keep", answer="Hart", basis="Gate in the South row.")]
                solver = cls(self.client, answer_mode="final")
                result = solver(Task("gate", f"Use {url} to find the gate for South depot."))
                self.assertEqual(result.answer, "Hart")
                memory = solver.last_run["memory"]
                failed, inspected = memory.events[-2:]
                self.assertEqual(failed.status, "failure")
                self.assertFalse(failed.observation_ids)
                self.assertEqual(inspected.input_refs, failed.artifact_ids)
                self.assertTrue(inspected.observation_ids)
                fetch.assert_called_once_with(url)

    def test_optional_source_failure_allows_local_alternative(self):
        store = EvidenceStore()
        item = store.put("schedule.txt", "Destination Perth")
        url = "https://example.org/oceania.txt"
        with patch("gaia_agent.tools.sources.fetch_url", side_effect=ToolFailure("access_denied", "Denied")):
            for cls in AGENTS:
                with self.subTest(agent=cls.__name__):
                    self.replies = [plan(), read(url), read(item.id), action("evaluate", text="Perth"),
                                    assessment(ids=["e2"])]
                    solver = cls(self.client, answer_mode="review")
                    result = solver(Task("destination", f"What is the destination? Optional reference {url}"),
                                    store=store, file_id=item.id)
                    self.assertEqual(result.answer, "Perth")
                    self.assertTrue(result.metadata["verified"])
                    self.assertEqual(solver.last_run["memory"].events[0].failure["code"], "access_denied")
                    self.assertEqual(solver.last_run["reviews"][0]["shown"], ["e2"])

    def test_reassessment_after_duplicate_lookups_still_allows_focused_recovery(self):
        store = EvidenceStore()
        one, two = store.put("a.txt", "See second notice."), store.put("b.txt", "Opening time noon.")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                self.replies = [plan(), read(one.id), read(one.id), read(one.id), read(two.id),
                                action("evaluate", text="noon"), assessment(ids=["e4"])]
                solver = cls(self.client, answer_mode="review", profile="persistent")
                result = solver(Task("opening", "When does the office open?"), store=store, attachments=[one, two])
                self.assertEqual(result.answer, "noon")
                self.assertTrue(result.metadata["verified"])
                self.assertIn("Reassess", str(self.requests[4][1]))
                self.assertEqual(solver.last_run["stalled"], 0)

    def test_audited_opened_input_can_satisfy_hard_attachment_requirement(self):
        store = EvidenceStore()
        item = store.put("code.txt", "rose")
        mandate = ArtifactReference(item.id, required=True)
        for cls in AGENTS:
            for opened in (False, True):
                with self.subTest(agent=cls.__name__, opened=opened):
                    def sandbox(_code, files):
                        manifest = json.loads(files["inputs.json"])
                        path = manifest["files"][item.id]
                        self.workspace.opened_inputs = {path} if opened else set()
                        return json.dumps(dict(answer="rose", facts={"label": "rose"}))

                    self.workspace.run.side_effect = sandbox
                    question = "What is the label?"
                    self.replies = [plan(), action("compute", text=question,
                                                   assignment=dict(scope="question", target=question)),
                                    program('value = open(next(iter(inputs["files"].values()))).read()\n'
                                            'return answer(value, facts={"label": value})'), check(), action("evaluate", text="rose")]
                    solver = cls(self.client, max_calls=6, answer_mode="direct")
                    if opened:
                        result = solver(Task("label", question), store=store, attachments=[mandate])
                        self.assertEqual(result.answer, "rose")
                    else:
                        result = solver(Task("label", question), store=store, attachments=[mandate])
                        self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                        self.assertIn(item.id, result.metadata["gaps"])
                    self.assertFalse(self.replies)

    def test_injected_search_is_fresh_and_outage_blocks_submission(self):
        from unittest.mock import Mock

        from gaia_agent.tools.failures import ToolUnavailable
        from tests.search_fixture import single_lookup

        for cls in AGENTS:
            services = []

            def factory(models):
                service = Mock()
                service.search.return_value = ("Elm", ["https://example.org/elm"])
                if services:
                    service.search.side_effect = ToolUnavailable("web_search", "http_503", 3)
                services.append((service, models.budget))
                return service

            with self.subTest(agent=cls.__name__), single_lookup(page_text="Elm"):
                solver = cls(self.client, answer_mode="review", search_factory=factory)
                self.replies = [plan(), action("web_search", text="forest inventory"),
                                action("evaluate", text="elm"), assessment(ids=["e1"])]
                task = Task("forest", "Search the web. Which tree appears in the inventory?")
                result = solver(task)
                self.assertEqual(result.answer, "elm")
                self.assertTrue(result.metadata["verified"])
                self.replies = [plan(), action("web_search", text="forest inventory")]
                with self.assertRaises(ToolUnavailable):
                    solver(task)
                self.assertIsNone(solver.last_run)
                self.assertIsNot(services[0][1], services[1][1])
                for service, budget in services:
                    service.search.assert_called_once_with("forest inventory", technical=False)
                    self.assertGreaterEqual(budget.calls, 2)
