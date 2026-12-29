"""Exercise the CodeAgent graph with synthetic model replies and sandbox output."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import httpx
from openai import OpenAI

from tests.workflow_requests import action_names
from gaia_agent import CodeAgent, LLMAgent, Prediction
from gaia_agent.agents.code.state import InputConflict
from gaia_agent.agents.research import Result, WebResearch
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import EvidenceStore
from gaia_agent.tools.failures import ToolFailure


QUESTION = Task("sum", "What is 40 plus 2?")
SUM = 'return answer(40 + 2, facts={"total": 40 + 2})'
TOTAL = json.dumps(dict(answer="42", evidence=[], facts={"total": 42}))


def plan(approach="compute", *, first_lookup=None, goal="Calculate the sum"):
    """The real planning schema separates task interpretation from investigation."""
    task = dict(domains=["Arithmetic" if approach == "compute" else "Records"], goal=goal,
                terms=[], constraints=[], missing=[])
    return dict(understanding=task, approach=approach, count_label=None, difficulty="simple",
                objective=goal, actions=5, first_lookup=first_lookup)


def action(name, text="", source=""):
    """Both the planner and the researcher can request a scoped lookup."""
    return dict(action=name, text=text, source=source, offset=0, video=None)


def program(body=SUM, *, packages=(), stage="compute"):
    """Keep the Python visible in the model transcript without executing it locally."""
    code = "def solve(inputs):\n    " + body.replace("\n", "\n    ")
    return dict(objective="Calculate the requested sum", stage=stage,
                packages=list(packages), code=code)


def check(issue="", blocker="wrong_input"):
    """Only a concrete input or answer-origin defect blocks an executed result."""
    return dict(blocker=blocker if issue else "none", detail=issue)


def assessment(gap="", *, ids=()):
    """The independent evaluator assesses the computed answer after execution."""
    return dict(sufficient=not gap, support="Check the sum", gaps=gap, contradictions="",
                confidence="low" if gap else "high", supporting_evidence=list(ids), concerns=[])


class CodeAgentTests(unittest.TestCase):
    """Use the real graph, model schemas, evidence tools and request budgets."""

    def setUp(self):
        self.enterContext(patch.dict(os.environ, SPACE_ID=""))
        workspace = self.enterContext(patch("gaia_agent.agents.code.controller.PythonWorkspace"))
        self.ws = workspace.return_value
        self.ws.wheels = {}
        self.ws.install.return_value = []
        self.ws.run.return_value = TOTAL
        self.requests = []
        self.replies = []
        self.client = self.enterContext(OpenAI(
            api_key="test", base_url="https://mock.invalid/v1", max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(self.respond)),
        ))

    def respond(self, request):
        """Record the exact inputs received by each isolated model call."""
        self.assertEqual(request.url.host, "mock.invalid")
        self.requests.append(json.loads(request.content))
        self.assertTrue(self.replies, "Unexpected extra model call")
        content = [dict(type="output_text", text=json.dumps(self.replies.pop(0)), annotations=[])]
        output = [dict(type="message", role="assistant", id="msg_1", content=content)]
        return httpx.Response(200, json=dict(
            object="response", id="resp_1", status="completed", model="fixture", output=output,
        ))

    def roles(self):
        """Identify the call by its response schema, independently of the model name."""
        return [r["text"]["format"]["name"] for r in self.requests]

    def test_workspace_controls_reach_both_model_contracts_and_share_the_reviewed_runtime(self):
        """Check the wire schema and the actual host actions through both graphs."""
        controls = {"inspect_environment", "install_packages", "reset_environment", "compute"}
        evidence = {"web_search", "retrieve_webpage", "list_artifacts", "read_file",
                    "read_document", "analyze_spreadsheet", "analyze_image", "analyze_video", "analyze_audio"}
        self.ws.inspect.return_value = {"modules": {"example_lib": False}}
        self.ws.install.return_value = ["example-lib==2"]
        for cls in (LLMAgent, CodeAgent):
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                self.ws.reset_mock()
                self.replies = [
                    plan("inspect"),
                    dict(action("inspect_environment"), modules=["example_lib"], commands=["sort"]),
                    dict(action("install_packages"), packages=["example-lib"]),
                    action("compute", "Sum the numbers"), program(packages=["example-lib"]),
                    check(), action("evaluate", "42"), assessment(ids=["e3"] if cls is LLMAgent else []),
                ]
                agent = cls(self.client, answer_mode="review")
                self.assertEqual(agent(QUESTION).answer, "42")
                self.assertFalse(self.replies)
                for request in self.requests[:4]:
                    for tool in controls | evidence:
                        self.assertIn(tool, request["instructions"])
                permitted = action_names(self.requests[1])
                self.assertTrue((controls | evidence).issubset(permitted))
                shapes = self.requests[1]["text"]["format"]["schema"]["$defs"]
                self.assertIn("modules", shapes["Use_inspect_environment"]["properties"])
                self.assertNotIn("packages", shapes["Use_inspect_environment"]["properties"])
                self.assertIn("packages", shapes["Use_install_packages"]["properties"])
                self.assertEqual("execute_python" in permitted, cls is LLMAgent)
                self.assertIn("example-lib==2", self.requests[3]["input"])
                self.assertNotIn("example-lib", self.requests[-1]["input"])
                self.assertNotIn("install_packages", self.requests[-1]["instructions"])
                self.ws.inspect.assert_called_once_with(modules=["example_lib"], commands=["sort"])
                self.ws.install.assert_called_once_with(["example-lib"])
                self.ws.run.assert_called_once()
                self.ws.close.assert_called_once()
                self.assertEqual(agent.last_run["replay_data"].steps[0]["setup"], [["example-lib==2"]])
                self.assertTrue(all(not row.evidence for row in agent.last_run["memory"].entries[:2]))

    def test_planner_catalog_reflects_available_actions(self):
        from typing import get_args
        from gaia_agent.agents.planning import planner_instructions
        from gaia_agent.tools.capabilities import CapabilityRegistry
        from gaia_agent.tools.contracts import EvidenceTool, ResearchStep

        basic = planner_instructions(CapabilityRegistry(Mock(allow_code=False, disabled_features=(), models=None)))
        enabled = planner_instructions(CapabilityRegistry(Mock(allow_code=True, disabled_features=(), models=None)))
        for action in get_args(EvidenceTool):
            self.assertIn(f"- {action} (", basic)
        self.assertNotIn("install_packages", basic)
        self.assertIn("install_packages", enabled)
        self.assertNotIn("codec keyframe", enabled)
        step = ResearchStep(action="analyze_spreadsheet", source="file_x", text="sum it", offset=0, video=None)
        self.assertEqual(step.with_question("What is the total?").text, "")

    def test_computation_is_reviewed_and_inspectable(self):
        """Planning is visible before compilation and absent from neutral review."""
        initial = dict(plan(), deliverable="One integer", verification="Check by subtraction")
        self.replies = [initial, program(), check(), action("evaluate", "42"), assessment()]
        agent = CodeAgent(self.client, answer_mode="review", trace=True)
        output = io.StringIO()
        with redirect_stdout(output):
            result = agent(QUESTION)
        self.assertEqual(result, Prediction("42"))
        self.assertEqual(result.metadata, dict(
            status="supported", verified=True, confidence="high", gaps="", stopped="Independent review passed",
            semantic_status="supported", format_status="valid",
        ))
        self.assertEqual(agent.last_run["answer_metadata"], result.metadata)
        self.assertEqual(self.roles(), ["Plan", "Program", "ExecutionAudit", "Research", "Assessment"])
        trace = output.getvalue()
        self.assertLess(trace.index("Goal →"), trace.index("Plan → revision 1"))
        self.assertLess(trace.index("Plan → revision 1"), trace.index("Program →"))
        self.assertIn("Program check → approved", trace)
        self.assertIn("Answer assembler → supported", trace)
        saved, = agent.last_run["plans"]
        self.assertEqual(json.loads(self.requests[1]["input"])["plan"], saved)
        for request in (self.requests[-3], self.requests[-1]):
            self.assertNotIn("plan", json.loads(request["input"]))
        self.assertTrue(agent.last_run["verified"])
        self.assertEqual(agent.last_run["programs"][0]["code"], program()["code"])
        self.assertEqual(len(agent.last_run["executions"]), 1)
        self.assertIn("total", self.requests[-1]["input"])
        self.ws.install.assert_not_called()
        self.ws.run.assert_called_once()
        self.ws.close.assert_called_once()

    def test_list_processing_uses_the_reviewed_program(self):
        """List-shaped text follows the same route as any other computation."""
        task = Task("words", "Which words have four letters?\nred, table, blue, gold\n"
                    "Return an alphabetical comma-separated list.")
        code = ('words = inputs["question"].splitlines()[1].split(", ")\n'
                'return answer(", ".join(sorted(word for word in words if len(word) == 4)))')
        self.ws.run.return_value = json.dumps(dict(answer="blue, gold"))
        self.replies = [plan("reason", goal="Find four-letter words"), program(code), check(), action("evaluate", "blue, gold"), assessment()]
        agent = CodeAgent(self.client, answer_mode="review")
        self.assertEqual(agent(task), Prediction("blue, gold"))
        self.assertEqual(self.roles(), ["Plan", "Program", "ExecutionAudit", "Research", "Assessment"])
        review, = agent.last_run["reviews"]
        self.assertEqual(review["question"], task.question)
        self.assertEqual(review["candidate"], "blue, gold")
        self.assertEqual(review["code"], program(code)["code"])
        self.assertNotIn("plan", review)
        self.assertTrue(agent.last_run["verified"])
        self.ws.run.assert_called_once()

    def test_shadowed_helper_is_repaired_before_the_first_execution(self):
        broken = program("def answer(value): return {'value': value}\nreturn answer(40 + 2)")
        self.replies = [plan(), broken, program(), check(), action("evaluate", "42"), assessment()]
        agent = CodeAgent(self.client, answer_mode="review")
        self.assertEqual(agent(QUESTION), Prediction("42"))
        self.assertEqual(self.roles(), ["Plan", "Program", "Program", "ExecutionAudit", "Research", "Assessment"])
        self.assertIn("redefines the supplied answer", self.requests[2]["input"])
        self.ws.run.assert_called_once()
        self.assertNotIn(broken["code"], self.ws.run.call_args.args[0])

    def test_lookup_precedes_processing_when_requested(self):
        """The planner can request the original source for a list of labels."""
        store = EvidenceStore()
        file = store.put("results.txt", "Selected entries are blue and green.")
        task = Task("results", "Which entries are in the results?\nred, blue, green\n"
                    "Alphabetize the comma-separated list.")
        initial = plan("research", first_lookup=action("read_file", source=file.id))
        initial["sort_order"] = "alphabetical"
        initial["understanding"]["missing"] = ["Published results"]
        self.replies = [initial, action("evaluate", "green, blue"), assessment(ids=["e1"])]
        agent = CodeAgent(self.client, answer_mode="review")
        self.assertEqual(agent(task, store=store, file_id=file.id), Prediction("blue, green"))
        self.assertEqual(self.roles(), ["Plan", "Research", "Assessment"])
        self.ws.run.assert_not_called()

    def test_spreadsheet_totals_use_a_reviewed_program(self):
        """Only the executing program gets the table contents."""
        store = EvidenceStore()
        data = b"Item,Quantity\nA,40\nB,2\nC,0\n"
        file = store.put("shop.csv", data)
        task = Task("sales", "Give the total quantity.", file.name)
        code = ('import csv\n'
                'path = inputs["files"][inputs["attachment"]["id"]]\n'
                'rows = csv.DictReader(open(path))\n'
                'return answer(sum(int(row["Quantity"]) for row in rows))')
        self.replies = [plan(), program(code), check(), action("evaluate", "42"), assessment()]
        agent = CodeAgent(self.client, answer_mode="review")
        self.assertEqual(agent(task, store=store, file_id=file.id), Prediction("42"))
        self.assertEqual(self.roles(), ["Plan", "Program", "ExecutionAudit", "Research", "Assessment"])
        for request in self.requests[:3]:
            self.assertNotIn("layout", json.loads(request["input"]))
            self.assertNotIn("A,40", request["input"])
            self.assertNotIn("A | 40", request["input"])
        script, files = self.ws.run.call_args.args
        self.assertIn(program(code)["code"], script)
        self.assertEqual(files[json.loads(files["inputs.json"])["files"][file.id]], data)
        self.assertTrue(agent.last_run["verified"])

    def test_attachment_bytes_are_task_local(self):
        """A new task using the same solver starts with no prior files or observations."""
        store = EvidenceStore()
        file = store.put("numbers.txt", b"40 2")
        code = ('path = inputs["files"][inputs["attachment"]["id"]]\n'
                'return answer(sum(map(int, open(path).read().split())))')
        self.replies = [plan(), program(code), check(), action("evaluate", "42"), assessment(), plan(), program(), check(), action("evaluate", "42"), assessment()]
        agent = CodeAgent(self.client, answer_mode="review")
        def sandbox(script, files):
            self.ws.opened_inputs = set(json.loads(files["inputs.json"])["files"].values())
            return TOTAL

        self.ws.run.side_effect = sandbox
        task = Task("numbers", "Sum the numbers in the attachment.", "numbers.txt")
        self.assertEqual(agent(task, store=store, file_id=file.id), Prediction("42"))
        files = self.ws.run.call_args.args[1]
        inputs = json.loads(files["inputs.json"])
        self.assertEqual(files[inputs["files"][file.id]], b"40 2")
        agent(QUESTION)
        files = self.ws.run.call_args.args[1]
        self.assertEqual(set(files), {"inputs.json"})
        self.assertEqual(json.loads(files["inputs.json"])["observations"], [])
        self.assertEqual(self.ws.close.call_count, 2)

    def test_direct_fact_is_researched_and_reviewed_without_python(self):
        """A direct lookup suffices. The reviewer sees the exact full name being scored."""
        store = EvidenceStore()
        file = store.put("notice.txt", b"The meeting will be held in West Harbor.")
        task = Task("city", "Which city hosts the meeting? Give the full name.", file.name)
        self.replies = [
            plan("inspect", goal="Identify the meeting city"), action("read_file", source=file.name),
            action("evaluate", "West Harbor"), assessment(ids=["e1"]),
        ]
        agent = CodeAgent(self.client, answer_mode="review")
        self.assertEqual(agent(task, store=store, file_id=file.id), Prediction("West Harbor"))
        self.assertEqual(self.roles(), ["Plan", "Research", "Research", "Assessment"])
        self.assertIn("West Harbor", self.requests[2]["input"])
        review, = agent.last_run["reviews"]
        self.assertEqual(review["candidate"], "West Harbor")
        self.assertEqual(review["evidence"][0]["id"], "e1")
        self.assertNotIn("code", review)
        self.assertTrue(agent.last_run["verified"])
        self.assertIsNone(agent.last_run["explanation"]["last_computed"])
        self.ws.install.assert_not_called()
        self.ws.run.assert_not_called()

    @patch.object(WebResearch, "run")
    @patch("gaia_agent.tools.sources.fetch_url")
    def test_content_requires_a_read_before_an_answer_is_offered(self, fetch, search):
        """The researcher may delegate work to Python, but a snippet cannot unlock evaluation."""
        url = "https://example.org/notice.txt"
        search.return_value = Result(summary="Last year's meeting was in East Harbor.", pages=[], links=[url])
        fetch.return_value = (b"This year the meeting is in West Harbor.", "notice.txt", "text/plain")
        self.replies = [
            dict(plan("research", goal="Identify the meeting city"), evidence_need="content"),
            action("web_search", "meeting location"), action("read_file", source=url),
            action("evaluate", "West Harbor"), assessment(ids=["e2"]),
        ]
        result = CodeAgent(self.client, answer_mode="review")(Task("city", "Which city hosts the meeting this year?"))
        self.assertEqual(search.call_args.args, ("meeting location",))
        fetch.assert_called_once_with(url)
        self.assertEqual(result.answer, "West Harbor")
        self.assertTrue(result.metadata["verified"])
        for request in self.requests[1:3]:  # Before discovery and after the snippet.
            choices = action_names(request)
            self.assertTrue({"web_search", "read_file", "compute"} <= set(choices))
            self.assertFalse({"evaluate", "finish", "done"}.intersection(choices))

    def test_receipt_requires_inspection_before_a_content_answer_can_pass(self):
        """A premature approval sends the researcher back to the cached bytes."""
        store = EvidenceStore()
        file = store.put("label.txt", "The label says amber.")
        index = store.put("index.txt", "See the enclosed label.")
        initial = dict(plan("inspect", first_lookup=action("acquire_resource", source=file.id)),
                       evidence_need="content", verification="Check the printed label.")
        self.replies = [
            initial, action("read_file", source=index.id),
            action("evaluate", "gold"), assessment(ids=["e1"]),
            action("read_file", source=file.id), action("evaluate", "amber"), assessment(ids=["e3"]),
        ]
        agent = CodeAgent(self.client, answer_mode="review")
        result = agent(Task("label", "What does the label say?"), store=store, attachments=[file.id, index.id])
        self.assertEqual(result.answer, "amber")
        self.assertTrue(result.metadata["verified"])
        self.assertEqual(self.roles(), ["Plan", "Collect", "Research", "Assessment",
                                        "Research", "Research", "Assessment"])
        # A researcher cannot send the graph straight to the best-effort finalizer.
        choices = action_names(self.requests[2])
        self.assertNotIn("done", choices)
        first, last = agent.last_run["attempts"]
        self.assertFalse(first["assessment"]["sufficient"])
        self.assertEqual(first["assessment"]["objection"], "input")
        self.assertIn("receipt", self.requests[4]["input"])
        self.assertTrue(last["assessment"]["sufficient"])
        self.assertNotIn("gold", self.requests[-1]["input"])
        self.assertNotIn("verification", self.requests[-1]["input"])

    def test_program_can_inspect_the_download_directly(self):
        """A computation can measure a supplied file without a second reader."""
        store = EvidenceStore()
        file = store.put("counts.txt", "3 5")
        code = ('path = inputs["files"][inputs["attachments"][0]["id"]]\n'
                'values = list(map(int, open(path).read().split()))\n'
                'return answer(sum(values), [], {"values": values})')
        def sandbox(script, files):
            self.ws.opened_inputs = set(json.loads(files["inputs.json"])["files"].values())
            return json.dumps(dict(answer="8", evidence=[], facts={"values": [3, 5]}))

        self.ws.run.side_effect = sandbox
        self.replies = [
            dict(plan("inspect", first_lookup=action("acquire_resource", source=file.id)), evidence_need="content"),
            action("compute"), program(code), check(), action("evaluate", "8"), assessment(),
        ]
        agent = CodeAgent(self.client, answer_mode="review")
        result = agent(Task("total", "Sum the counts in the file."), store=store, file_id=file.id)
        self.assertTrue(result.metadata["verified"])
        self.assertEqual(agent.last_run["reviews"][0]["available_files"], [file.id])

    def test_first_lookup_reaches_research_code_writer_and_python(self):
        """An attachment named in the plan is read once before research requests a sum."""
        store = EvidenceStore()
        file = store.put("input.txt", b"40 2")
        task = Task("lookup", "Sum the numbers in the attachment.", file.name)
        lookup = action("read_file", source=file.name)
        code = ('row = inputs["observations"][0]\n'
                'return answer(sum(map(int, row["text"].split())), evidence=[row["id"]])')
        self.ws.run.return_value = json.dumps(dict(answer="42", evidence=["e1"]))
        self.replies = [
            plan("inspect", first_lookup=lookup), action("compute", "Sum the two entries"),
            program(code), check(), action("evaluate", "42"), assessment(ids=["e1"]),
        ]
        agent = CodeAgent(self.client, answer_mode="review")
        self.assertEqual(agent(task, store=store, file_id=file.id), Prediction("42"))
        self.assertEqual(self.roles(), ["Plan", "Research", "Program", "ExecutionAudit", "Research", "Assessment"])
        self.assertIn("40 2", self.requests[1]["input"])
        writer_input = json.loads(self.requests[2]["input"])
        self.assertEqual(writer_input["correction"], "Sum the two entries")
        self.assertNotIn("first_lookup", writer_input["plan"])
        self.assertEqual(writer_input["observations"][0]["tool"], "read_file")
        observation, = writer_input["observations"]
        self.assertEqual(observation["text"], "40 2")
        self.assertEqual(observation["files"], [file.id])
        row, = json.loads(self.ws.run.call_args.args[1]["inputs.json"])["observations"]
        self.assertEqual((row["id"], row["text"]), ("e1", "40 2"))
        self.assertEqual(agent.last_run["reviews"][0]["references"], ["e1"])
        self.assertTrue(agent.last_run["attempts"][0]["computed"])
        self.ws.run.assert_called_once()

    def test_no_evidence_status_as_an_answer_on_a_short_budget(self):
        """The final tool-free call supplies a guess when research could not verify a fact."""
        self.replies = [
            plan("research", goal="Determine the city"), action("evaluate", "Insufficient evidence"),
            dict(answer="Cannot determine", best_guess="West Harbor"),
        ]
        agent = CodeAgent(self.client, answer_mode="review", max_calls=4)
        task = Task("choice", "Which city hosted the event? Give its full name.")
        result = agent(task)
        self.assertEqual(result, Prediction("West Harbor"))
        self.assertEqual(result.metadata["status"], "best_effort")
        self.assertIsNone(result.metadata["confidence"])
        self.assertIn("budget", result.metadata["stopped"].lower())
        self.assertEqual(self.roles(), ["Plan", "Research", "Selection"])
        self.assertEqual(agent.last_run["calls_by_role"], dict(planner=1, researcher=1, final_decision=1))
        self.assertFalse(self.requests[-1].get("tools"))
        self.assertEqual(agent.last_run["decision_context"]["plans"], agent.last_run["plans"])
        self.assertFalse(agent.last_run["verified"])
        self.ws.run.assert_not_called()

    def test_new_final_answer_does_not_inherit_the_rejected_candidates_review(self):
        """A last-minute choice has no reviewer confidence of its own."""
        self.replies = [
            plan("research"), action("evaluate", "North"), assessment("Unconfirmed northern site."),
            dict(answer="South", best_guess="South", basis="Northern site is unconfirmed. South is a guess."),
        ]
        result = CodeAgent(self.client, answer_mode="review", max_calls=4)(Task("site", "Which site?"))
        self.assertEqual(result.answer, "South")
        self.assertIsNone(result.metadata["confidence"])
        self.assertEqual(result.metadata["gaps"], "")
        self.assertFalse(result.metadata["verified"])

    def test_replanning_can_switch_to_computation(self):
        """An explicit change of approach can lead from research to a reviewed program."""
        self.replies = [
            plan("research"), action("replan", "The operands are in the question."),
            plan("compute"), program(), check(), action("evaluate", "42"), assessment(),
        ]
        agent = CodeAgent(self.client, answer_mode="review")
        self.assertEqual(agent(QUESTION), Prediction("42"))
        self.assertEqual(self.roles(), ["Plan", "Research", "Plan", "Program", "ExecutionAudit", "Research", "Assessment"])
        self.assertEqual(agent.last_run["plan_revision"], 2)
        self.assertNotIn("approach", agent.last_run["plans"][1])
        self.assertIn("The operands are in the question.", self.requests[2]["input"])
        self.ws.run.assert_called_once()

    def test_second_replan_without_progress_uses_one_tool_free_decision(self):
        """A reworded objective alone cannot spend the rest of the model budget."""
        self.replies = [
            plan("research"), action("replan", "Try another source."),
            plan("research"), action("replan", "Use a different strategy."),
            dict(answer="42"),
        ]
        agent = CodeAgent(self.client, answer_mode="review", max_calls=6)
        result = agent(QUESTION)
        self.assertEqual(self.roles(), ["Plan", "Research", "Plan", "Research", "Selection"])
        self.assertFalse(self.requests[-1].get("tools"))
        self.assertFalse(result.metadata["verified"])
        self.assertIn("Repeated replan", result.metadata["stopped"])
        self.assertEqual(len(agent.last_run["decision_context"]["plans"]), 1)
        self.ws.run.assert_not_called()

    def test_new_observation_allows_a_second_replan(self):
        store = EvidenceStore()
        file = store.put("total.txt", "Total 42.")
        self.replies = [
            plan("research"), action("replan"), plan("research"),
            action("read_file", source=file.id), action("replan"), plan("research"),
            action("evaluate", "42"), assessment(ids=["e1"]),
        ]
        agent = CodeAgent(self.client, answer_mode="review")
        self.assertTrue(agent(QUESTION, store=store, file_id=file.id).metadata["verified"])
        self.assertEqual(self.roles().count("Plan"), 3)
        self.assertEqual(self.roles()[-1], "Assessment")

    def test_blocked_duplicate_does_not_reset_replanning(self):
        store = EvidenceStore()
        file = store.put("total.txt", "Total 42.")
        initial = plan("research", first_lookup=action("read_file", source=file.id))
        self.replies = [initial, action("replan"), initial, action("replan"), dict(answer="42")]
        agent = CodeAgent(self.client, answer_mode="review", max_calls=6)
        agent(QUESTION, store=store, file_id=file.id)
        context = agent.last_run["decision_context"]
        self.assertIn("Repeated replan", context["stopped"])
        self.assertEqual(context["evidence"][-1]["error"]["code"], "duplicate")
        self.assertEqual(self.roles().count("Plan"), 2)

    def test_planner_cannot_authorize_python_as_a_lookup(self):
        """A lookup cannot supply code in place of the code writer."""
        lookup = action("execute_python", "print(42)")
        self.replies = [plan(first_lookup=lookup), program(), check(), action("evaluate", "42"), assessment()]
        with patch("gaia_agent.tools.toolbox.execute_python") as legacy:
            self.assertEqual(CodeAgent(self.client, answer_mode="review")(QUESTION), Prediction("42"))
        legacy.assert_not_called()
        self.assertEqual(self.roles(), ["Plan", "Program", "ExecutionAudit", "Research", "Assessment"])
        self.assertNotIn("print(42)", self.ws.run.call_args.args[0])

    def test_mismatched_input_is_rejected_after_execution(self):
        """The code writer sees the requested correction before writing new code."""
        conflict = dict(source="question", observed="2", used="3")
        self.replies = [
            plan(), program("return answer(40 + 3)"),
            dict(check("Second operand was 3 instead of 2"), conflict=conflict),
            program(), check(), action("evaluate", "42"), assessment(),
        ]
        self.assertEqual(CodeAgent(self.client, answer_mode="review")(QUESTION), Prediction("42"))
        self.assertEqual(self.roles(), ["Plan", "Program", "ExecutionAudit", "Program",
                                        "ExecutionAudit", "Research", "Assessment"])
        self.assertIn("Second operand was 3", self.requests[3]["input"])
        self.assertNotIn("Second operand was 3", self.requests[4]["input"])
        self.assertEqual(self.ws.run.call_count, 2)
        self.assertEqual(json.loads(self.requests[2]["input"])["result"]["answer"], "42")

    def test_code_writer_can_defend_a_correct_program_within_review_budget(self):
        defense = "Both supplied operands occur in the sum."
        objection = dict(check("The first operand should be 2, not 40."),
                         conflict=dict(source="question", observed="2", used="40"))
        self.replies = [plan(), program(), objection, dict(program(), response_to_review=defense),
                        check(), action("evaluate", "42"), assessment()]
        self.assertEqual(CodeAgent(self.client, answer_mode="review")(QUESTION).answer, "42")
        retry = json.loads(self.requests[4]["input"])
        self.assertEqual(retry["objections"], [objection["detail"]])
        self.assertEqual(retry["response"], defense)
        self.assertEqual(self.ws.run.call_count, 2)

    def test_input_conflict_needs_an_observed_value_and_a_distinct_program_literal(self):
        context = dict(question="Find the total.", program=program("return answer(40 + 3)"),
                       evidence=[dict(id="e1", text="Quantity 2", provenance={})])
        conflict = InputConflict(source="e1", observed="2", used="3")
        self.assertTrue(conflict.grounded(context))
        for change in (dict(source="e2"), dict(observed="8"), dict(used="4"), dict(used="2.0")):
            self.assertFalse(conflict.model_copy(update=change).grounded(context))
        for body in ("return answer(2)  # 3", "return answer(3.5)", "return answer(-3)",
                     "return answer('use 3')", "return answer(2.0)"):
            context["program"] = program(body)
            self.assertFalse(conflict.grounded(context))
        self.assertFalse(conflict.model_copy(update={"used": "2.0"}).grounded(context))
        context["program"] = program("return answer(3)")
        for value in ("12", "2.5", "-2", "0.2"):
            context["evidence"][0]["text"] = "Quantity " + value
            self.assertFalse(conflict.grounded(context))
        context["evidence"][0]["text"] = "Quantity 2"
        context["evidence"][0]["provenance"]["provisional"] = True
        self.assertFalse(conflict.grounded(context))

    def test_ambiguous_interpretations_go_to_the_answer_reviewer_on_both_paths(self):
        task = Task("timing", "A shift lasts 40 minutes with 2 minutes for handover. How long in total?")
        concern = "Does the duration include the handover?"
        for agent_class in (LLMAgent, CodeAgent):
            for audit in (check(concern, "none"), check(concern),
                          dict(check(concern), conflict=dict(source="question", observed="38", used="40"))):
                with self.subTest(agent=agent_class.__name__, audit=audit):
                    self.requests.clear()
                    self.ws.reset_mock()
                    self.replies = [plan("inspect"), action("compute", "Add durations"), program(),
                                    audit, action("evaluate", "42"), assessment(ids=["e1"] if agent_class is LLMAgent else [])]
                    agent = agent_class(self.client, answer_mode="review")
                    self.assertTrue(agent(task).metadata["verified"])
                    self.ws.run.assert_called_once()
                    decision = "Research" if agent_class is CodeAgent else "Action"
                    self.assertEqual(self.roles()[-3:], ["ExecutionAudit", decision, "Assessment"])
                    snapshot = json.loads(self.requests[-1]["input"])
                    proof = (snapshot if agent_class is CodeAgent else
                             snapshot["evidence"][-1]["provenance"]["computation"])
                    self.assertEqual(proof["interpretation_to_check"], concern)
                    self.assertEqual(proof["facts"], {"total": 42})
                    self.assertEqual(agent.last_run["programs"][0]["review"]["blocker"], "none")

    def test_discarded_answer_is_repaired_before_execution(self):
        self.replies = [plan(), program("answer(40 + 2)"), program(), check(), action("evaluate", "42"), assessment()]
        self.assertEqual(CodeAgent(self.client, answer_mode="review")(QUESTION).answer, "42")
        self.assertIn("no return", self.requests[2]["input"])
        self.assertEqual(self.roles().count("ExecutionAudit"), 1)
        self.ws.run.assert_called_once()

    def test_execution_failure_requires_new_review(self):
        """A failed execution returns to the code writer without spending a review call."""
        self.ws.run.side_effect = [ToolFailure("execution_failed", "KeyError at line 2."), TOTAL]
        self.replies = [
            plan(), program("return answer(inputs['missing'])"),
            program(), check(), action("evaluate", "42"), assessment(),
        ]
        self.assertEqual(CodeAgent(self.client, answer_mode="review")(QUESTION), Prediction("42"))
        self.assertEqual(self.roles().count("ExecutionAudit"), 1)
        self.assertIn("KeyError", self.requests[2]["input"])
        self.assertEqual(self.ws.run.call_count, 2)
        self.ws.close.assert_called_once()

    def test_different_programs_cannot_repeat_the_same_failure_forever(self):
        self.ws.run.return_value = json.dumps(dict(problem="Missing solver"))
        self.replies = [plan()]
        for i in range(4):
            self.replies.append(program(f"# attempt {i}\nreturn revise('Missing solver')"))
        self.replies.extend([action("evaluate", text="42"), assessment()])
        agent = CodeAgent(self.client, answer_mode="review", max_calls=20)
        agent(QUESTION)
        self.assertEqual(self.ws.run.call_count, 4)
        self.assertIn("Repeated execution failure", self.requests[-2]["input"])
        self.assertTrue(agent.last_run["verified"])

    def test_executable_check_applies_only_to_external_solvers(self):
        from gaia_agent.agents.code.capabilities import solver_path

        for name in ("python", "python3", "python3.12", "native-solver"):
            path = "/bin/" + name
            report = [dict(name=name, path=path)]
            self.assertEqual(solver_path(dict(solver_command=name), report),
                             path if name == "native-solver" else None)

    def test_output_errors_distinguish_missing_and_wrong_return_values(self):
        from gaia_agent.agents.code.execution import parse_output

        for output, hint in [('null', 'None'), ('"total"', 'plain string'),
                             ('{"code":"total"}', 'program description')]:
            with self.assertRaisesRegex(ToolFailure, hint):
                parse_output(output)

    def test_explicit_revision_preserves_measurements(self):
        """A program can ask the code writer to reconsider a measured intermediate result."""
        self.ws.run.side_effect = [
            json.dumps(dict(problem="Check missing operand", facts={"subtotal": 40})), TOTAL,
        ]
        self.replies = [
            plan(), program('return revise("Check missing operand", facts={"subtotal": 40})'),
            program(), check(), action("evaluate", "42"), assessment(),
        ]
        self.assertEqual(CodeAgent(self.client, answer_mode="review")(QUESTION), Prediction("42"))
        self.assertEqual(self.roles().count("ExecutionAudit"), 1)
        self.assertIn("Check missing operand", self.requests[2]["input"])
        self.assertIn("subtotal", self.requests[2]["input"])

    def test_program_can_request_a_library_after_an_import_failure(self):
        """Missing dependencies return directly to compilation and isolated installation."""
        body = "import numpy\nreturn answer(int(numpy.sum([40, 2])))"
        self.ws.run.side_effect = [ToolFailure("module_missing", "Missing numpy."), TOTAL]
        self.ws.install.return_value = ["numpy==2.3.1"]
        self.replies = [
            plan(), program(body), program(body, packages=["numpy"]), check(), action("evaluate", "42"), assessment(),
        ]
        self.assertEqual(CodeAgent(self.client, answer_mode="review")(QUESTION), Prediction("42"))
        self.ws.install.assert_called_once_with(["numpy"])
        self.assertEqual(self.roles().count("ExecutionAudit"), 1)

    def test_successful_request_resumes_the_same_program(self):
        """A tool call changes the available inputs without another compilation."""
        lookup = 'if not inputs.get("observations"):\n    return need("calculate", text="40 + 2")\n'
        self.replies = [plan(), program(lookup + SUM), check(), action("evaluate", "42"), assessment()]
        self.ws.run.side_effect = [json.dumps({"request": {"action": "calculate", "text": "40 + 2"}}), TOTAL]
        agent = CodeAgent(self.client, answer_mode="review")
        self.assertEqual(agent(QUESTION), Prediction("42"))
        self.assertEqual(self.roles(), ["Plan", "Program", "ExecutionAudit", "Research", "Assessment"])
        self.assertEqual(self.ws.run.call_count, 2)
        self.assertEqual(len(agent.last_run["programs"]), 1)
        self.assertEqual(len(agent.last_run["executions"]), 2)
        first, second = self.ws.run.call_args_list
        self.assertEqual(first.args[0], second.args[0])
        self.assertEqual(json.loads(first.args[1]["inputs.json"])["observations"], [])
        self.assertEqual(json.loads(second.args[1]["inputs.json"])["observations"][0]["id"], "e1")
        item, = agent.last_run["memory"].entries
        self.assertEqual(item.tool, "calculate")
        self.assertFalse(item.failed)

    @patch("gaia_agent.tools.sources.fetch_url")
    def test_failed_request_triggers_revision_without_refetching(self, fetch):
        """The program sees the first failure. Repeating it must not download again."""
        url = "https://example.org/numbers.txt"
        fetch.side_effect = ToolFailure("not_found", "Unavailable data file")
        request = json.dumps(dict(request=dict(action="acquire_resource", source=url)))
        self.ws.run.side_effect = [request, TOTAL]
        self.replies = [
            plan(), program(f'return need("acquire_resource", "{url}")', stage="collect"),
            program(), check(), action("evaluate", "42"), assessment(),
        ]
        agent = CodeAgent(self.client, answer_mode="review")
        self.assertEqual(agent(QUESTION), Prediction("42"))
        fetch.assert_called_once_with(url)
        self.assertEqual(self.roles().count("Program"), 2)
        self.assertEqual(self.ws.run.call_count, 2)
        errors = [item.error["code"] for item in agent.last_run["memory"].entries if item.failed]
        self.assertIn("not_found", errors)
        self.assertIn("input request failed", self.requests[2]["input"].lower())
        self.assertNotIn("Unavailable data file", self.requests[-1]["input"])

    def test_assessment_is_blind_to_previous_attempts(self):
        """The code writer can learn from a failed assessment without priming the next one."""
        self.replies = [
            plan(), program("return answer('old candidate')"), check(), action("evaluate", "old candidate"), assessment("Old feedback"),
            program(), check(), action("evaluate", "42"), assessment(),
        ]
        old = json.dumps(dict(answer="old candidate", evidence=[], facts={"old fact": 1}))
        self.ws.run.side_effect = [old, TOTAL]
        agent = CodeAgent(self.client, answer_mode="review")
        self.assertEqual(agent(QUESTION), Prediction("42"))
        self.assertEqual(self.roles().count("Assessment"), 2)
        self.assertIn("Old feedback", self.requests[5]["input"])
        for marker in ("old candidate", "old fact", "Old feedback"):
            self.assertNotIn(marker, self.requests[-3]["input"])
            self.assertNotIn(marker, self.requests[-1]["input"])
        self.assertEqual(len(agent.last_run["reviews"]), 2)

    def test_duplicate_proposal_skips_only_the_redundant_assessment(self):
        """The final choice still receives the rejected proposal and its blocker."""
        self.replies = [
            plan("research"), action("evaluate", "41"), assessment("Unsupported value."),
            action("evaluate", "41"), dict(answer="42", basis="Adding the two supplied operands yields 42."),
        ]
        agent = CodeAgent(self.client, answer_mode="review", max_calls=6)
        result = agent(QUESTION)
        self.assertEqual(result.answer, "42")
        self.assertEqual(self.roles(), ["Plan", "Research", "Assessment", "Research", "Selection"])
        self.assertFalse(self.requests[-1].get("tools"))
        self.assertFalse(result.metadata["verified"])
        self.assertIsNone(result.metadata["confidence"])
        self.assertEqual(len(agent.last_run["reviews"]), 1)
        context = agent.last_run["decision_context"]
        self.assertIn("Repeated unsupported answer", context["stopped"])
        self.assertEqual(context["attempts"][0]["assessment"]["gaps"], "Unsupported value.")

    def test_same_proposal_with_new_evidence_gets_a_fresh_blind_review(self):
        store = EvidenceStore()
        file = store.put("total.txt", "Total 42.")
        self.replies = [
            plan("research"), action("evaluate", "42"), assessment("Need independent support."),
            action("read_file", source=file.id), action("evaluate", "42"), assessment(ids=["e1"]),
        ]
        agent = CodeAgent(self.client, answer_mode="review")
        self.assertTrue(agent(QUESTION, store=store, file_id=file.id).metadata["verified"])
        self.assertEqual(self.roles().count("Assessment"), 2)
        self.assertNotIn("Need independent support.", self.requests[-1]["input"])

    def test_changed_facts_or_computation_can_support_the_same_candidate(self):
        """A second inconclusive proof need not prevent checking a corrected one."""
        improved = json.dumps(dict(answer="42", facts={"operands": [40, 2], "total": 42}))
        self.ws.run.side_effect = [TOTAL, improved, improved]
        self.replies = [
            plan(), program(), check(), action("evaluate", "42"), assessment("Missing operands."),
            program(), check(), action("evaluate", "42"), assessment("Check the operation independently."),
            program("return answer(sum([40, 2]))"), check(), action("evaluate", "42"), assessment(),
        ]
        agent = CodeAgent(self.client, answer_mode="review")
        self.assertTrue(agent(QUESTION).metadata["verified"])
        self.assertEqual(self.roles().count("Assessment"), 3)
        first, second, third = agent.last_run["reviews"]
        self.assertNotEqual(first["facts"], second["facts"])
        self.assertNotEqual(second["code"], third["code"])
        self.assertNotIn("Missing operands.", str(second))
        self.assertNotIn("Check the operation independently.", str(third))

    def test_repeated_computation_in_strict_mode_cannot_skip_verification(self):
        self.replies = [plan(), program(), check(), action("evaluate", "42"), assessment("Missing proof."), program(), check(), action("evaluate", "42")]
        agent = CodeAgent(self.client, answer_mode="review", force_best_answer=False, max_calls=9)
        with self.assertRaisesRegex(ValueError, "No verified candidate"):
            agent(QUESTION)
        self.assertEqual(self.roles().count("Assessment"), 1)
        self.assertNotIn("Selection", self.roles())
        self.ws.close.assert_called_once()

    def test_short_budget_prevents_an_unreviewable_program_before_dispatch(self):
        """Even when a review no longer fits, preserve the computed answer for selection."""
        self.replies = [plan(), dict(answer="42", basis="Addition from the question.")]
        agent = CodeAgent(self.client, answer_mode="review", max_calls=4)
        self.assertEqual(agent(QUESTION), Prediction("42"))
        self.assertEqual(self.roles(), ["Plan", "Selection"])
        self.assertFalse(self.requests[-1].get("tools"))
        context = json.loads(self.requests[-1]["input"])
        self.assertEqual(context["question"], QUESTION.question)
        self.assertEqual(context["unevaluated"], [])
        self.assertTrue(context["stopped"])
        self.assertEqual(agent.last_run["decision_context"], context | {"selection_basis": "Addition from the question."})
        self.assertFalse(agent.last_run["verified"])
        self.ws.run.assert_not_called()

    def test_repeated_rejections_still_reach_the_final_decision(self):
        """Repeated fixed answers are blocked even after successful execution."""
        self.replies = [plan()] + [program("return answer(5)"), check("Unsupported constant", "hardcoded_answer")] * 4
        self.replies.append(dict(answer="42"))
        agent = CodeAgent(self.client, answer_mode="review", max_calls=20)
        self.assertEqual(agent(QUESTION), Prediction("42"))
        self.assertEqual(self.roles()[-1], "Selection")
        self.assertEqual(self.roles().count("Selection"), 1)
        self.assertEqual(agent.last_run["decision_context"]["programs"], [])
        self.assertEqual(self.ws.run.call_count, 4)
        self.assertFalse(agent.last_run["attempts"])
        self.ws.close.assert_called_once()

    def test_invalid_evidence_cannot_be_approved(self):
        """Reject a fabricated evidence handle locally before any model assessment."""
        self.replies = [plan(), program('return answer(42, evidence=["e999"])'), dict(answer="42")]
        self.ws.run.return_value = json.dumps(dict(answer="42", evidence=["e999"]))
        agent = CodeAgent(self.client, answer_mode="review", max_calls=6)
        self.assertEqual(agent(QUESTION), Prediction("42"))
        self.assertEqual(self.roles(), ["Plan", "Program", "Selection"])
        self.assertFalse(agent.last_run["attempts"])
        self.assertIn("unavailable evidence", agent.last_run["executions"][0]["result"]["problem"])
        self.assertFalse(agent.last_run["verified"])

    def test_strict_budget_never_returns_an_unchecked_answer(self):
        """The explicit opt-out still closes the workspace after a failed run."""
        self.replies = [plan(), program(), check(), action("evaluate", "42"), assessment("The inputs are unverified.")]
        agent = CodeAgent(self.client, answer_mode="review", max_calls=5, force_best_answer=False)
        with self.assertRaises(ValueError):
            agent(QUESTION)
        self.assertEqual(self.roles(), ["Plan", "Program", "ExecutionAudit", "Research", "Assessment"])
        self.ws.close.assert_called_once()
