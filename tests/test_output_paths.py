"""Exercise both graphs' review, replan and final decision paths entirely offline."""

import json
import os
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI

from gaia_agent import CodeAgent, LLMAgent
from gaia_agent.benchmark.course import Task


AMOUNT = dict(kind="decimal", decimal_places=2, unit="$", include_unit=False)
APPROVAL = dict(supporting_evidence=[], support="Matches the supplied data.", concerns=[],
                gaps="", contradictions="", confidence="high", sufficient=True)


def plan(spec, **options):
    task = dict(domains=["Inventory"], goal="Read the requested field", terms=[], constraints=[], missing=[])
    return dict(understanding=task, approach="research", objective=task["goal"], difficulty="simple",
                actions=4, output_format=spec, **options)


def propose(agent, value):
    """Request immediate review with the action supported by each controller."""
    return dict(action="finish" if agent is LLMAgent else "evaluate", text=value, source="", offset=0, video=None)


class OutputPathTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"PYTHON_DOTENV_DISABLED": "1"}, clear=True))
        self.workspace = self.enterContext(patch("gaia_agent.agents.code.controller.PythonWorkspace")).return_value
        self.workspace.wheels = {}

    def solve(self, agent_class, question, *responses, expected_valid=True, **options):
        """Use real schema parsing and call budgets without consulting project credentials."""
        requests, remaining = [], list(responses)

        def reply(request):
            self.assertEqual(request.url.host, "fixture.invalid")
            requests.append(json.loads(request.content))
            self.assertTrue(remaining, "Unexpected model call during formatting")
            content = [dict(type="output_text", text=json.dumps(remaining.pop(0)), annotations=[])]
            message = dict(type="message", role="assistant", id="msg_1", content=content)
            return httpx.Response(200, json=dict(object="response", id="resp_1", status="completed",
                                                 model="fixture", output=[message]))

        with OpenAI(api_key="synthetic", base_url="https://fixture.invalid/v1", max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(reply))) as client:
            agent = agent_class(client, **options)
            result = agent(Task("inventory", question))
        self.assertFalse(remaining)
        self.assertEqual(agent.last_run["calls"], len(requests))
        self.assertEqual(agent.last_run["output_validation"]["valid"], expected_valid)
        return result, agent.last_run, requests

    def test_same_text_can_be_a_word_or_a_literal(self):
        """A sentence stop can be incidental in a word or required in a literal."""
        for cls in (LLMAgent, CodeAgent):
            for kind, expected in (("word", "Ready"), ("literal", "Ready.")):
                with self.subTest(agent=cls.__name__, kind=kind):
                    result, run, _ = self.solve(
                        cls, f"Report the {kind} on the label.", plan(dict(kind=kind)),
                        propose(cls, "Ready."), APPROVAL, answer_mode="review",
                    )
                    self.assertEqual(run["reviews"][0]["candidate"], expected)
                    self.assertEqual(result.answer, expected)
                    self.assertTrue(result.metadata["verified"])

    def test_skip_only_answer_review_with_identical_prior_requests(self):
        for cls in (LLMAgent, CodeAgent):
            with self.subTest(agent=cls.__name__):
                args = (cls, "Give the total with two decimals.", plan(AMOUNT), propose(cls, "$3.5"))
                _, normal, before = self.solve(*args, APPROVAL, answer_mode="review")
                result, run, after = self.solve(*args, answer_mode="direct")
                self.assertEqual(before[:-1], after)
                self.assertEqual(normal["reviews"][0]["candidate"], result.answer)
                self.assertEqual(result.answer, "3.50")
                self.assertFalse(result.metadata["verified"])
                self.assertEqual(result.metadata["status"], "unreviewed")
                self.assertFalse(run["attempts"] or run["reviews"] or run["decision_context"])
                self.assertNotIn("answer_evaluator", run["calls_by_role"])
                self.assertEqual(run["answer_mode"], "direct")
                with self.assertRaisesRegex(ValueError, "verified answer"):
                    cls(answer_mode="direct", force_best_answer=False)

    def test_unreviewed_answer_still_gets_format_check_and_budget_fallback(self):
        for cls in (LLMAgent, CodeAgent):
            with self.subTest(agent=cls.__name__):
                result, run, _ = self.solve(
                    cls, "Provide one word.", plan(dict(kind="word")), propose(cls, "two words"),
                    answer_mode="direct", expected_valid=False)
                self.assertTrue(result.metadata["format_issue"])
                self.assertEqual(run["route"], "answer_assembler")
                result, run, _ = self.solve(
                    cls, "Give the color.", plan(dict(kind="word")), propose(cls, "Insufficient evidence"),
                    dict(answer="Cyan"), max_calls=3, answer_mode="direct")
                self.assertEqual(result.answer, "Cyan")
                self.assertEqual(run["calls_by_role"]["final_decision"], 1)
                self.assertEqual(result.metadata["status"], "best_effort")

    def test_default_final_mode_spends_one_call_on_the_same_proposal(self):
        """A draft can include context. The last call selects the requested value."""
        for cls in (LLMAgent, CodeAgent):
            with self.subTest(agent=cls.__name__):
                draft = "Report the catalogue title North (Live) printed alongside a preview link."
                args = (cls, "Give the exact recording title.", plan(dict(kind="text")), propose(cls, draft))
                direct, _, prefix = self.solve(*args, answer_mode="direct")
                final, run, calls = self.solve(*args, dict(
                    answer="North (Live)", basis="Extract the title from the draft.",
                    reference="question", quote="Give the exact recording title."))
                self.assertEqual(direct.answer, draft)
                self.assertEqual(calls[:-1], prefix)
                self.assertEqual(final.answer, "North (Live)")
                self.assertEqual(run["decision_context"]["proposal"], draft)
                self.assertEqual(run["calls_by_role"]["final_decision"], 1)
                self.assertEqual(run["answer_mode"], "final")
                self.assertEqual(final.metadata["status"], "unreviewed")
                self.assertFalse(run["attempts"] or run["reviews"] or final.metadata["verified"])
                self.assertFalse(calls[-1].get("tools"))
                self.assertEqual(calls[-1]["text"]["format"]["name"], "Selection")
                self.assertNotIn("answer_evaluator", run["calls_by_role"])
                # If the first choice is empty, the concrete alternative is
                # preferable to the unedited draft. Never spend a second call.
                recovered, _, _ = self.solve(
                    *args, dict(answer="", best_guess="North (Live)", basis="Extract the title.",
                                 reference="question", quote="Give the exact recording title."), answer_mode="final")
                self.assertEqual(recovered.answer, final.answer)

    def test_final_mode_keeps_a_proposal_when_change_has_no_basis(self):
        for cls in (LLMAgent, CodeAgent):
            result, _, _ = self.solve(
                cls, "Give the color.", plan(dict(kind="word")), propose(cls, "Blue"),
                dict(answer="Red", best_guess="Red", basis="I prefer this color."), answer_mode="final")
            self.assertEqual(result.answer, "Blue")

    def test_final_mode_preserves_formatting_and_fallback(self):
        for cls in (LLMAgent, CodeAgent):
            with self.subTest(agent=cls.__name__):
                for draft in ("$3", "Insufficient evidence"):
                    result, run, _ = self.solve(
                        cls, "Give the amount with two decimals.", plan(AMOUNT), propose(cls, draft),
                        dict(answer="$3.5", basis="The recorded total includes the extra half unit."), answer_mode="final", max_calls=3)
                    # Only the fallback has no usable proposal. A reason alone cannot replace $3.
                    expected = "3.00" if draft == "$3" else "3.50"
                    self.assertEqual(result.answer, expected)
                    if draft == "$3":
                        self.assertFalse(run["decision_context"]["correction"]["accepted"])
                    self.assertEqual(run["calls_by_role"]["final_decision"], 1)
                    self.assertEqual(run["calls"], 3)
                    self.assertFalse(run["attempts"])
                with self.assertRaisesRegex(TypeError, "verify_answer"):
                    cls(verify_answer=True, answer_mode="final")
                with self.assertRaisesRegex(ValueError, "verified answer"):
                    cls(force_best_answer=False, answer_mode="final")
                with self.assertRaisesRegex(ValueError, "answer_mode"):
                    cls(answer_mode="typo")

    def test_exact_reviewed_value_survives_replanning(self):
        """A revised strategy must not replace the original precision or add a copy call."""
        rejected = dict(APPROVAL, sufficient=False, gaps="Check the final amount.")
        for cls in (LLMAgent, CodeAgent):
            with self.subTest(agent=cls.__name__):
                result, run, _ = self.solve(
                    cls, "Deposit $500. Final charge $1,204.5. Give the final charge to two decimals, no symbol.",
                    plan(AMOUNT), propose(cls, "$500"), rejected,
                    dict(propose(cls, "Check the final charge."), action="replan"),
                    plan(dict(kind="literal")), propose(cls, "$1,204.5"), APPROVAL, answer_mode="review",
                )
                self.assertEqual(result.answer, "1204.50")
                self.assertTrue(result.metadata["verified"])
                self.assertEqual(run["plans"][0]["output_contract"], run["plans"][1]["output_contract"])
                self.assertEqual([r["candidate"] for r in run["reviews"]], ["500.00", "1204.50"])
                self.assertNotIn("attempts", run["reviews"][-1])

    def test_deferred_computation_cannot_finish_on_a_guess_or_empty_proof(self):
        """Both controllers must run the solver and request facts even in Direct mode."""
        initial = plan(AMOUNT, evidence_need="givens",
                       derivation=dict(kind="formal_solver", defer_solver=True, expected="sum with operands"))
        method = dict(inputs="Amounts", algorithm="Sum amounts", validation="Subtract", capabilities=[])
        tools = dict(executable=None, debian_package=None, import_name=None, distribution=None)
        review = dict(blocker="none", detail="")
        for cls in (LLMAgent, CodeAgent):
            with self.subTest(agent=cls.__name__):
                self.workspace.run.side_effect = [
                    json.dumps(dict(answer="3.5")),
                    json.dumps(dict(answer="3.5", facts={"parts": [1.5, 2]})),
                ]
                draft = dict(objective="Add", packages=[], code="def solve(inputs): return answer(1.5 + 2)")
                fixed = dict(draft, code='def solve(inputs): return answer(1.5 + 2, facts={"parts": [1.5, 2]})')
                result, run, _ = self.solve(
                    cls, "Sum 1.50 and 2, with two decimals.", initial, method, tools,
                    propose(cls, "7"), draft, fixed, review, propose(cls, "3.50"), answer_mode="direct")
                self.assertEqual(result.answer, "3.50")
                first, second = run["executions"]
                self.assertEqual(first["status"], "revision_required")
                self.assertEqual(second["result"]["facts"]["parts"], [1.5, 2])

    def test_prose_citations_go_back_to_code_writer_in_both_agents(self):
        initial = plan(AMOUNT, evidence_need="givens", derivation="formal_solver", defer_solver=True)
        method = dict(inputs="Amounts", algorithm="Sum amounts", validation="Subtract", capabilities=[])
        tools = dict(executable=None, debian_package=None, import_name=None, distribution=None)
        review = dict(blocker="none", detail="")
        for cls in (LLMAgent, CodeAgent):
            with self.subTest(agent=cls.__name__):
                self.workspace.run.side_effect = [
                    json.dumps(dict(answer="3.5", evidence=["I calculated the total."], facts={"sum": 3.5})),
                    json.dumps(dict(answer="3.5", facts={"sum": 3.5})),
                ]
                draft = dict(objective="Add", packages=[], code="def solve(inputs): return answer(1.5 + 2)")
                result, run, calls = self.solve(
                    cls, "Sum 1.50 and 2, with two decimals.", initial, method, tools,
                    propose(cls, "7"), draft, draft, review, propose(cls, "3.50"), answer_mode="direct")
                self.assertEqual(result.answer, "3.50")
                self.assertIn("Cite only supplied observation IDs", calls[-3]["input"])
                self.assertIn("record the calculation in facts", calls[-3]["input"])
                self.assertEqual(run["executions"][0]["status"], "revision_required")

    def test_direct_and_delegated_programs_keep_original_proof(self):
        """Only the candidate changes spelling. The recorded execution stays replayable."""
        initial = dict(plan(AMOUNT), approach="compute", derivation="formal_solver", evidence_need="givens")
        method = dict(inputs="Amounts", algorithm="Sum amounts", validation="Subtract", capabilities=[])
        tools = dict(executable=None, debian_package=None, import_name=None, distribution=None)
        code = 'def solve(inputs):\n    return answer(1.5 + 2, facts={"parts": [1.5, 2]})'
        self.workspace.run.return_value = json.dumps(dict(answer="3.5", facts={"parts": [1.5, 2]}))
        for cls in (LLMAgent, CodeAgent):
            with self.subTest(agent=cls.__name__):
                verdict = dict(APPROVAL, supporting_evidence=["e1"] if cls is LLMAgent else [])
                result, run, _ = self.solve(
                    cls, "Sum $1.50 and $2. Give the amount with two decimals, no symbol.",
                    initial, method, tools, dict(objective="Sum amounts", packages=[], code=code),
                    dict(blocker="none", detail=""), propose(cls, "3.50"), verdict, answer_mode="review",
                )
                self.assertEqual(result.answer, "3.50")
                self.assertTrue(result.metadata["verified"])
                self.assertEqual(run["reviews"][0]["candidate"], "3.50")
                self.assertEqual(run["executions"][0]["result"]["answer"], "3.5")
                # The delegated solver must still return its proof to the LLM controller.
                direct, audit, _ = self.solve(
                    cls, "Sum $1.50 and $2. Give the amount with two decimals, no symbol.",
                    initial, method, tools, dict(objective="Sum amounts", packages=[], code=code),
                    dict(blocker="none", detail=""), propose(cls, "3.50"), answer_mode="direct",
                )
                self.assertEqual(direct.answer, result.answer)
                self.assertEqual(audit["programs"][0]["review"], run["programs"][0]["review"])
                self.assertEqual(audit["executions"][0]["result"]["facts"], {"parts": [1.5, 2]})
                self.assertFalse(audit["reviews"])
                final, audit, _ = self.solve(
                    cls, "Sum $1.50 and $2. Give the amount with two decimals, no symbol.",
                    initial, method, tools, dict(objective="Sum amounts", packages=[], code=code),
                    dict(blocker="none", detail=""), propose(cls, "3.50"), dict(answer="3.5"), answer_mode="final",
                )
                self.assertEqual(final.answer, result.answer)
                context = audit["decision_context"]
                proof = (context["calculation"] if cls is CodeAgent else
                         context["evidence"][-1]["provenance"]["computation"])
                self.assertEqual(proof["facts"], {"parts": [1.5, 2]})
                self.assertFalse(audit["reviews"])

    def test_reserved_call_formats_unreviewed_list_without_side_effects(self):
        """Formatting a guess cannot grant approval or spend another call."""
        for cls in (LLMAgent, CodeAgent):
            with self.subTest(agent=cls.__name__):
                result, _, requests = self.solve(
                    cls, "List the colors alphabetically, including repeats.",
                    plan(dict(kind="list", separator=", "), sort_order="alphabetical"),
                    propose(cls, "Insufficient evidence"), dict(answer="Cyan,Amber,Amber"),
                    answer_mode="review", max_calls=4,
                )
                self.assertEqual(result.answer, "Amber, Amber, Cyan")
                self.assertFalse(result.metadata["verified"])
                self.assertFalse(requests[-1].get("tools"))

    def test_mistaken_format_cannot_erase_the_only_concrete_answer(self):
        """One short label can contain punctuation even if planned as a word."""
        for cls in (LLMAgent, CodeAgent):
            with self.subTest(agent=cls.__name__):
                result, run, requests = self.solve(
                    cls, "Give just the language name.", plan(dict(kind="word")),
                    propose(cls, "Unknown"), dict(answer="C++", best_guess="Unknown"),
                    answer_mode="review", max_calls=4, expected_valid=False,
                )
                self.assertEqual(result.answer, "C++")
                self.assertFalse(result.metadata["verified"])
                self.assertEqual(result.metadata["format_issue"], run["output_validation"]["issue"])
                self.assertTrue(result.metadata["format_issue"])
                self.assertFalse(requests[-1].get("tools"))

    def test_wrong_shape_cannot_win_by_approval_or_by_repetition(self):
        """An explicit precision rule must stop a range before it can receive approval."""
        for cls in (LLMAgent, CodeAgent):
            with self.subTest(agent=cls.__name__):
                result, run, _ = self.solve(
                    cls, "Give the exact discount to two decimal places without the currency symbol.",
                    plan(AMOUNT), propose(cls, "15 or 20"), propose(cls, "15 or 20"),
                    answer_mode="review", max_calls=5, expected_valid=False,
                )
                self.assertEqual([item["candidate"] for item in run["format_rejections"]], ["15 or 20"] * 2)
                self.assertFalse(run["attempts"])
                self.assertEqual(result.answer, "")
                self.assertEqual(result.metadata["status"], "unresolved")
                self.assertFalse(result.metadata["verified"])

    def test_explicit_program_cannot_be_waived_by_disabled_execution(self):
        from tests.test_planning_revisions import task_plan

        question = "Use Python to calculate the area of a 2 by 3 rectangle."
        response = dict(outcome=dict(kind="plan_ready", plan=task_plan().model_dump()))
        for cls in (LLMAgent, CodeAgent):
            for mode in ("direct", "final", "review"):
                with self.subTest(agent=cls.__name__, mode=mode), self.assertRaisesRegex(
                        ValueError, "requires (?:a program|local Docker execution)"):
                    self.solve(cls, question, response, answer_mode=mode, allow_code=False)
        self.workspace.run.assert_not_called()

    def test_audited_program_result_cannot_be_replaced_by_a_different_number(self):
        from tests.test_planning_revisions import task_plan

        question = "Use Python to calculate the area of a 2 by 3 rectangle."
        response = dict(outcome=dict(kind="plan_ready", plan=task_plan().model_dump()))
        program = dict(objective="Compute area", packages=[],
                       code="def solve(inputs): return answer(2 * 3, facts={'sides':[2, 3]})")
        self.workspace.run.return_value = json.dumps(dict(answer="6", facts=dict(sides=[2, 3])))
        for cls in (LLMAgent, CodeAgent):
            for mode in ("direct", "final", "review"):
                with self.subTest(agent=cls.__name__, mode=mode):
                    replies = [response]
                    if cls is LLMAgent:
                        replies.append(propose(cls, "99"))
                    replies.extend([program, dict(blocker="none", detail=""), propose(cls, "6")])
                    if mode == "final":
                        replies.append(dict(answer="2", reference="question", quote="2 by 3", basis="Copy a side."))
                    if mode == "review":
                        replies.append(dict(APPROVAL, supporting_evidence=["e1"] if cls is LLMAgent else [],
                                            grade="proven", operands_verified=True, calculation_verified=True))
                    result, run, _ = self.solve(cls, question, *replies, answer_mode=mode)
                    self.assertEqual(result.answer, "6")
                    self.assertEqual(result.metadata["verified"], mode == "review")
                    self.assertEqual(run["calls_by_role"]["program_reviewer"], 1)
                    if mode == "final":
                        self.assertFalse(run["decision_context"]["correction"]["accepted"])
