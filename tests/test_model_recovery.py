"""Replay incomplete Responses API turns offline with the real SDK's structured schema."""

import json
import os
import unittest
from unittest.mock import call, patch

import httpx
from openai import OpenAI

from gaia_agent.agents.answer_selection import Selection, decide
from gaia_agent.models import BudgetExhausted, Models, model_errors
from gaia_agent.tools.failures import ToolFailure, ToolUnavailable
from gaia_agent.tools.retrieval import retrieve


def reply(text=None, *, status="completed", reason=None, refusal=False):
    """Create an API envelope with a full answer, interrupted JSON, or refusal."""
    data = dict(id="resp_test", object="response", status=status, output=[])
    if reason:
        data["incomplete_details"] = {"reason": reason}
    if text is not None or refusal:
        block = (dict(type="refusal", refusal="private refusal") if refusal else
                 dict(type="output_text", text=text, annotations=[]))
        data["output"] = [dict(id="msg_test", type="message", role="assistant", content=[block])]
    return data


class RecoveryTests(unittest.TestCase):
    """Each attempted request must use a budget slot and its own response."""

    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"PYTHON_DOTENV_DISABLED": "1"}, clear=True))
        self.requests = []
        self.replies = []
        self.reads = []
        client = self.enterContext(OpenAI(
            api_key="test", base_url="https://mock.invalid/v1",
            http_client=httpx.Client(transport=httpx.MockTransport(self.respond)),
        ))
        self.models = Models(client, "test-model", {}, native=True, max_calls=10, timeout=60)

    def respond(self, request):
        self.requests.append(json.loads(request.content))
        body = self.replies.pop(0)
        if callable(body):
            return body(request)
        if isinstance(body, httpx.Response):
            return body
        response = httpx.Response(200, json=body)
        self.reads.append(self.enterContext(patch.object(response, "json", wraps=response.json)))
        return response

    def choose(self, *, final=False):
        role = "final_decision" if final else "director"
        return self.models.structured(role, "Select an answer.", {"task": "Example"}, Selection, final=final)

    @staticmethod
    def overloaded(**headers):
        return httpx.Response(503, headers=headers,
                              json={"error": {"code": "server_is_overloaded", "message": "private"}})

    @patch("gaia_agent.models.sleep")
    def test_planner_retries_only_the_rejected_request(self, sleep):
        self.replies = [self.overloaded(**{"Retry-After": "6"}), reply('{"answer":"ok"}')]
        result = self.models.structured("planner", "Choose.", {}, Selection)
        self.assertEqual(result.answer, "ok")
        sleep.assert_called_once_with(6)
        self.assertEqual(self.requests[0], self.requests[1])
        self.assertEqual((self.models.calls, self.models.retries), (2, ["planner"]))
        self.assertEqual(model_errors(self.models.usage), [dict(role="planner", status=503)])
        self.assertNotIn("private", str(self.models.usage) + str(self.requests))

    @patch("gaia_agent.models.sleep")
    def test_unavailable_director_stops_before_reserved_final_slot(self, sleep):
        self.models.max_calls = 2
        self.replies = [self.overloaded()]
        with self.assertRaises(ToolUnavailable) as stopped:
            self.choose()
        self.assertEqual(stopped.exception.attempts, 1)
        self.assertTrue(self.models.available(reserve=0))
        sleep.assert_not_called()

    @patch("gaia_agent.models.sleep")
    def test_never_retry_against_provider_instruction_or_past_deadline(self, sleep):
        for headers in ({"x-should-retry": "false"}, {"Retry-After": "59"}, {"retry-after-ms": "59000"}):
            self.replies = [self.overloaded(**headers)]
            with self.assertRaises(ToolUnavailable):
                self.choose()
        self.assertEqual(self.models.calls, 3)
        sleep.assert_not_called()

    @patch("gaia_agent.models.sleep")
    def test_millisecond_cooldown_takes_precedence_over_seconds(self, sleep):
        self.replies = [self.overloaded(**{"Retry-After": "100", "retry-after-ms": "2500"}),
                        reply('{"answer":"ok"}')]
        self.assertEqual(self.choose().answer, "ok")
        sleep.assert_called_once_with(2.5)

    @patch("gaia_agent.models.sleep")
    def test_http_retry_keeps_larger_output_allowance(self, sleep):
        self.replies = [reply(status="incomplete", reason="max_output_tokens"),
                        self.overloaded(), reply('{"answer":"done"}')]
        self.assertEqual(self.choose().answer, "done")
        self.assertEqual([r["max_output_tokens"] for r in self.requests], [4096, 8192, 8192])
        sleep.assert_called_once()

    @patch("gaia_agent.models.sleep")
    def test_final_overload_can_recover_only_one_selection(self, sleep):
        self.replies = [self.overloaded(), reply('{"answer":"done"}')]
        self.assertEqual(self.choose(final=True).answer, "done")
        self.assertEqual(self.requests[0], self.requests[1])
        self.assertNotIn("tools", self.requests[1])
        with self.assertRaises(BudgetExhausted):
            self.choose(final=True)
        sleep.assert_called_once()

    @patch("gaia_agent.models.random", return_value=0.25)
    @patch("gaia_agent.models.sleep")
    def test_persistent_final_outage_never_scores_a_guess(self, sleep, jitter):
        self.replies = [self.overloaded() for _ in range(3)]
        with self.assertRaises(ToolUnavailable) as stopped:
            decide(self.models, {"question": "Which city?"}, fallback="Lisbon")
        self.assertEqual(sleep.call_args_list, [call(1.25), call(2.25)])
        self.assertEqual((len(self.requests), self.models.calls), (3, 3))
        problem = stopped.exception
        self.assertEqual((problem.tool, problem.code, problem.attempts), ("final_decision", "http_503", 3))
        self.assertNotIn("private", str(problem))

    def test_reasoning_tokens_can_consume_the_entire_first_allowance(self):
        """Only the output limit changes. No first-attempt text goes to the retry."""
        first = reply(status="incomplete", reason="max_output_tokens")
        first["output"] = [dict(type="reasoning", id="rs_test", summary=[], encrypted_content="private")]
        first["usage"] = dict(output_tokens=4096, output_tokens_details={"reasoning_tokens": 4096})
        self.replies = [first, reply('{"answer":"Lisbon"}')]
        self.assertEqual(self.choose().answer, "Lisbon")
        before, after = self.requests
        self.assertEqual(before["max_output_tokens"], 4096)
        self.assertEqual(after, dict(before, max_output_tokens=8192))
        self.assertNotIn("private", str(after))
        self.assertEqual(self.models.calls, 2)
        self.assertEqual(self.models.retries, ["director"])
        self.assertEqual([reader.call_count for reader in self.reads], [1, 1])
        failed, recovered = self.models.usage
        self.assertEqual(failed["reasoning_tokens"], 4096)
        self.assertEqual(failed["incomplete_reason"], "max_output_tokens")
        self.assertEqual(recovered["status"], "completed")
        self.assertNotIn("private", str(self.models.usage))

    def test_usage_keeps_public_summaries_only_after_completion(self):
        """Usage must not retain private reasoning, partial messages or inputs."""
        complete = reply('{"answer":"Lisbon"}')
        complete["usage"] = dict(input_tokens=1850, input_tokens_details={"cached_tokens": 1024},
                                 output_tokens=120, output_tokens_details={"reasoning_tokens": 100})
        complete["output"].insert(0, dict(
            type="reasoning", encrypted_content="private", content=[dict(type="reasoning_text", text="private")],
            summary=[dict(type="summary_text", text="Checking names. sk-example"),
                     dict(type="reasoning_text", text="private")],
        ))
        self.replies = [dict(complete, status="incomplete"), complete, complete]
        self.choose()
        self.assertEqual(self.models.usage[0]["summaries"], [])
        self.assertEqual(self.models.usage[1], dict(
            model_role="director", model="test-model", reasoning_effort="low", verbosity=None,
            role="director", input_tokens=1850, cached_tokens=1024, output_tokens=120,
            reasoning_tokens=100, status="completed", incomplete_reason=None, max_output_tokens=8192,
            summaries=["Checking names. [redacted]"],
        ))
        self.models.reasoning = {"effort": "none"}
        self.choose()
        self.assertEqual(self.models.usage[2]["summaries"], [])
        self.assertEqual(self.requests[-1]["max_output_tokens"], 4096)
        for value in ("private", "sk-example", "Lisbon", "Example"):
            self.assertNotIn(value, str(self.models.usage))

    @patch("gaia_agent.tools.retrieval.sleep")
    def test_truncation_and_http_errors_share_the_reader_attempt_limit(self, sleep):
        partial = reply("partial", status="incomplete", reason="max_output_tokens")
        self.replies = [partial, self.overloaded(), partial, self.overloaded()]

        def read():
            return self.models.ask("read_document", "City?", "catalog", [])

        with self.assertRaises(ToolUnavailable) as stopped:
            retrieve("read_document", read, models=self.models)
        self.assertEqual(stopped.exception.attempts, 3)
        self.assertEqual(self.models.calls, 3)
        sleep.assert_called_once()
        # The next logical read has its own retry allowance and can recover.
        self.replies = [self.overloaded(), partial, reply("Lisbon")]
        self.assertEqual(retrieve("read_document", read, models=self.models), "Lisbon")
        self.assertEqual(self.models.calls, 6)

    @patch("gaia_agent.models.sleep")
    @patch("gaia_agent.tools.retrieval.sleep")
    def test_transport_and_nested_model_share_one_wait_allowance(self, transport_wait, model_wait):
        self.models.deadline = None
        self.replies = [self.overloaded(**{"Retry-After": "36"})]
        first = True

        def lookup():
            nonlocal first
            if first:
                first = False
                raise ToolFailure("rate_limited", "Deferred", retry_after=40)
            return self.choose()

        with self.assertRaises(ToolUnavailable) as stopped:
            retrieve("read_document", lookup, models=self.models)
        self.assertEqual(stopped.exception.attempts, 2)
        transport_wait.assert_called_once_with(40)
        model_wait.assert_not_called()
        self.assertEqual(self.models.calls, 1)

    @patch("gaia_agent.models.sleep")
    @patch("gaia_agent.tools.retrieval.sleep")
    def test_terminal_quota_never_retries_or_reaches_another_search_provider(self, tool_wait, model_wait):
        self.models.search_provider = "auto"
        with patch("gaia_agent.search_service.brave_key") as backup:
            for code, expected, operation in (
                ("insufficient_quota", "insufficient_quota", lambda: self.models.ask("read_document", "City?", "", [])),
                ("billing_hard_limit_reached", "insufficient_quota", self.choose),
                ("api_key_spend_limit_exceeded", "key_spend_limit",
                 lambda: self.models.search_batch(["catalog pages", "museum hours"])),
            ):
                with self.subTest(code=code):
                    before = self.models.calls
                    self.replies = [httpx.Response(429, json={"error": {"code": code, "message": "private"}})]
                    with self.assertRaises(ToolUnavailable) as stopped:
                        retrieve("read_document", operation, models=self.models)
                    self.assertEqual(stopped.exception.code, expected)
                    self.assertEqual(self.models.calls - before, 1)
                    self.assertNotIn("private", str(stopped.exception))
            self.assertEqual(self.models.search_events[-1]["outcome"], "model_quota")
            backup.assert_not_called()
        tool_wait.assert_not_called()
        model_wait.assert_not_called()

    @patch("gaia_agent.tools.retrieval.sleep")
    def test_temporary_reader_throttle_can_recover(self, sleep):
        self.replies = [httpx.Response(429, headers={"Retry-After": "8"},
                                       json={"error": {"code": "rate_limit_exceeded", "message": "busy"}}),
                        reply("Lisbon")]
        result = retrieve("read_document", lambda: self.models.ask("read_document", "City?", "", []),
                          models=self.models)
        self.assertEqual((result, self.models.calls), ("Lisbon", 2))
        sleep.assert_called_once_with(8)

    @patch("gaia_agent.models.sleep")
    def test_video_batch_honors_temporary_throttle_delay(self, sleep):
        from gaia_agent.tools.video import VideoProgress

        self.replies = [httpx.Response(429, headers={"Retry-After": "9"},
                                       json={"error": {"code": "rate_limit_exceeded", "message": "busy"}}),
                        reply("Blue")]
        progress = VideoProgress("Color?")
        result = retrieve("analyze_video", lambda: progress.read(
            self.models, (0, 0), reader=lambda query: self.models.ask("analyze_video", query, "", [])),
            models=self.models)
        self.assertEqual((result, self.models.calls), ("Blue", 2))
        sleep.assert_called_once_with(9)

    def test_reader_and_search_retry_truncation_only(self):
        """Only the larger allowance changes in a fresh read or hosted search."""
        partial = reply("partial", status="incomplete", reason="max_output_tokens")
        self.replies = [partial, reply("Lisbon"), partial, reply("Lisbon")]
        self.assertEqual(self.models.ask("read_document", "City?", "catalog", []), "Lisbon")
        self.assertIn("Lisbon", self.models.search("city")[0])
        self.assertEqual(self.models.retries, ["read_document", "web_search"])
        for idx in (0, 2):
            self.assertEqual(self.requests[idx + 1], dict(self.requests[idx], max_output_tokens=8192))
        self.assertNotIn("partial", str(self.models.usage) + str(self.requests))
        for case in (reply(status="incomplete"), reply(refusal=True),
                     reply("partial", status="incomplete", reason="content_filter")):
            self.replies = [case]
            with self.assertRaises(ValueError):
                self.models.search("city")
        self.assertEqual(self.models.calls, 7)

    def test_search_provider_outage_is_distinct_from_an_empty_response(self):
        from openai import InternalServerError
        self.replies = [httpx.Response(503, json={"error": {"message": "private"}})]
        with self.assertRaises(InternalServerError):
            self.models.search("city")
        self.assertEqual(model_errors(self.models.usage), [dict(role="web_search", status=503)])
        self.assertEqual(self.models.search_events, [
            dict(provider="openai", status=503, outcome="model_error", kept=0)])
        self.assertNotIn("private", str(self.models.usage))

    def test_isolated_search_can_report_truncation_without_a_retry_slot(self):
        """A missing retry slot must not abort the basic agent or leak a fragment."""
        self.models.max_calls = 2
        self.replies = [reply("partial", status="incomplete", reason="max_output_tokens")]
        with self.assertRaisesRegex(ValueError, "output allowance"):
            self.models.search("city")
        self.assertEqual(self.models.retries, [])
        self.assertNotIn("partial", str(self.models.usage))
        self.assertTrue(self.models.available(reserve=0))

    def test_partial_json_is_discarded_and_retry_is_bounded(self):
        partial = reply('{"answer":"private', status="incomplete", reason="max_output_tokens")
        self.replies = [partial, partial]
        with self.assertRaises(BudgetExhausted) as error:
            self.choose()
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.models.retries, ["director"])
        self.assertNotIn("private", str(error.exception) + str(self.requests))

    def test_incomplete_status_without_details_can_recover(self):
        """A missing stop reason still permits a single budgeted fresh request."""
        self.replies = [reply(status="incomplete"), reply('{"answer":"ok"}')]
        self.assertEqual(self.choose().answer, "ok")
        self.assertEqual(self.models.retries, ["director"])

    def test_only_the_last_assistant_message_can_supply_the_decision(self):
        """A valid draft, commentary or an earlier refusal must never become an action."""
        first = reply('{"answer":"old"}')["output"][0]
        final = reply('{"answer":"new"}')["output"][0]
        self.replies = [
            dict(reply(), output=[dict(first, phase="commentary"), final]),
            dict(reply(), output=[first, final]),
            dict(reply(), output=[first, dict(final, phase="commentary")]),
            dict(reply(), output=[first, dict(final, status="incomplete")]),
            dict(reply(), output=[*reply(refusal=True)["output"], final]),
        ]
        self.assertEqual(self.choose().answer, "new")
        for _ in range(4):
            with self.assertRaises(ValueError):
                self.choose()
        self.assertEqual(self.models.retries, [])

    def test_reserved_call_survives_an_incomplete_turn(self):
        self.models.max_calls = 2
        self.replies = [reply(status="incomplete", reason="max_output_tokens"), reply('{"answer":"A"}')]
        with self.assertRaises(BudgetExhausted):
            self.choose()
        self.assertEqual(self.models.calls, 1)
        self.assertEqual(self.models.retries, [])
        self.assertEqual(self.choose(final=True).answer, "A")
        self.assertEqual(self.models.calls, 2)

    def test_retry_respects_deadline(self):
        self.replies = [reply(status="incomplete", reason="max_output_tokens")]
        self.models.deadline = 16  # Six seconds reserved for the final decision.
        with patch("gaia_agent.models.monotonic", side_effect=[1, 1, 11]):
            with self.assertRaises(BudgetExhausted):
                self.choose()
        self.assertEqual(self.models.calls, 1)
        self.assertEqual(self.models.retries, [])

    @patch("gaia_agent.models.sleep")
    def test_local_deadline_is_not_a_provider_outage(self, sleep):
        now = [0]
        self.models.budget.clock = lambda: now[0]
        self.models.deadline = 21

        def delayed(request):
            self.assertEqual(request.extensions["timeout"]["read"], 15)
            now[0] = 15
            raise httpx.ReadTimeout("Too late", request=request)

        self.replies = [delayed, reply('{"answer":"ok"}')]
        with self.assertRaisesRegex(BudgetExhausted, "local stage deadline"):
            self.choose()
        self.assertTrue(self.models.usage[-1]["local_deadline"])
        self.assertEqual(self.choose(final=True).answer, "ok")
        self.assertEqual(self.models.calls, 2)
        sleep.assert_not_called()

    @patch("gaia_agent.models.sleep")
    def test_early_network_timeout_still_retries(self, sleep):
        def interrupted(request):
            raise httpx.ReadTimeout("Temporary interruption", request=request)

        self.replies = [interrupted, reply('{"answer":"ok"}')]
        self.assertEqual(self.choose().answer, "ok")
        self.assertEqual(self.models.calls, 2)
        self.assertNotIn("local_deadline", self.models.usage[0])
        sleep.assert_called_once()

    def test_rejections_and_malformed_completed_answers_are_sanitized(self):
        """Neither an invalid completed answer nor a blocked response should be retried."""
        for case in (
            reply(refusal=True),
            reply(refusal=True, status="incomplete", reason="max_output_tokens"),
            reply("private", status="incomplete", reason="content_filter"),
            dict(reply(status="failed"), error={"message": "private"}),
            reply('{"answer":"private'),
            reply('{"wrong_field":"private"}'),
        ):
            self.replies = [case]
            before = self.models.calls
            with self.subTest(call=before), self.assertRaises(ValueError) as error:
                self.choose()
            self.assertNotIn("private", str(error.exception))
            self.assertIsNone(error.exception.__context__)
            self.assertEqual(self.models.calls, before + 1)
            self.assertEqual(self.models.retries, [])

    def test_expired_deadline_blocks_even_the_final_call(self):
        """An overrun consumes any remaining finalization time."""
        self.models.deadline = 0
        self.replies = [reply('{"answer":"42"}')]
        with self.assertRaises(BudgetExhausted):
            self.choose()
        with self.assertRaises(BudgetExhausted):
            self.choose(final=True)
        self.assertEqual(len(self.requests), 0)

    def test_incomplete_final_choice_respects_explicit_output_cap(self):
        self.models.role_options["final_decision"] = {"max_output_tokens": 8192}
        self.replies = [reply(status="incomplete", reason="max_output_tokens")]
        with self.assertRaises(BudgetExhausted):
            self.choose(final=True)
        self.assertEqual(len(self.requests), 1)
        self.assertFalse(self.models.retries)
