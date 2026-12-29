"""Verify notebook HTTP logging against synthetic, in-memory OpenAI responses."""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import httpx
from openai import OpenAI

from gaia_agent import BasicAgent
from gaia_agent.benchmark.course import Task
from gaia_agent.tracing.llm_io import LLMLog


def message(message_id, text):
    """Build a plain Responses API message for the reader or the main agent."""
    return {
        "type": "message",
        "role": "assistant",
        "id": message_id,
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


class LLMLogTests(unittest.TestCase):
    """Exercise hooks through HTTPX without making network calls."""

    def test_usage_view_works_without_logging_or_replay(self):
        log = LLMLog(enabled=False)
        row = dict(role="assistant", input_tokens=1534, cached_tokens=0, output_tokens=4096,
                   max_output_tokens=4096, reasoning_tokens=3750, status="incomplete",
                   incomplete_reason="max_output_tokens", summaries=[])
        log.usage = [row, dict(row, model_role="director", incomplete_reason=None, status="completed",
                               max_output_tokens=8192, summaries=["Public summary."])]
        for show in (False, True):
            output = io.StringIO()
            with redirect_stdout(output):
                log.show_usage(summaries=show)
            self.assertIn("1,534", output.getvalue())
            self.assertIn("max_output_tokens", output.getvalue())
            self.assertIn("8,192", output.getvalue())
            self.assertIn("director", output.getvalue())
            self.assertIn("assistant", output.getvalue())  # Earlier receipts only have role.
            self.assertEqual("Public summary." in output.getvalue(), show)
            self.assertEqual(log.calls, [])

    def read_page(self, enabled):
        """Script the main agent's tool request, the reader's reply and the final answer."""
        requests = []
        log = LLMLog(enabled=enabled)
        printed = io.StringIO()
        outputs = [
            {
                "type": "function_call",
                "name": "retrieve_webpage",
                "id": "fc_1",
                "call_id": "call_1",
                "arguments": json.dumps({
                    "url": "https://example.org/city", "query": "What is the city?"
                }),
            },
            message("msg_1", "Lisbon"),
            message("msg_2", "<answer>Lisbon</answer>"),
        ]

        def respond(request):
            """Use unread bytes so the hook and SDK both need the response body."""
            requests.append(json.loads(request.content))
            body = {
                "object": "response", "id": f"resp_{len(requests)}",
                "status": "completed", "output": [outputs.pop(0)],
            }
            return httpx.Response(
                200, headers={"content-type": "application/json", "x-test": "private-header"},
                stream=httpx.ByteStream(json.dumps(body).encode()),
            )

        http = httpx.Client(transport=httpx.MockTransport(respond), event_hooks=log.hooks)
        with redirect_stdout(printed), OpenAI(
            api_key="test", base_url="https://mock.invalid/v1", http_client=http,
        ) as client:
            with patch("gaia_agent.tools.webpage.fetch_page", return_value="The city is Lisbon."):
                agent = BasicAgent(client=client, instructions="Use the retrieve_webpage tool.")
                result = agent(Task("id", "Name the city at https://example.org/city."))
                self.assertEqual(result.answer, "Lisbon")
        return requests, log.calls, printed.getvalue()

    def test_logging_observes_three_turns_without_changing_them(self):
        """The log includes the isolated page reader and both main agent turns."""
        original, calls, text = self.read_page(enabled=False)
        self.assertEqual((calls, text), ([], ""))
        requests, calls, text = self.read_page(enabled=True)
        self.assertEqual(requests, original)
        self.assertEqual([call["request"] for call in calls], requests)
        first, reader, final = calls
        self.assertEqual(first["request"]["instructions"], "Use the retrieve_webpage tool.")
        self.assertEqual(first["response"]["output"][0]["name"], "retrieve_webpage")
        page_input = json.dumps(reader["request"]["input"])
        self.assertIn("The city is Lisbon.", page_input)
        self.assertIn("What is the city?", page_input)
        self.assertNotIn("Name the city at", page_input)
        self.assertEqual(reader["response"]["output"][0]["content"][0]["text"], "Lisbon")
        tool = final["request"]["input"][-1]
        self.assertEqual(tool["type"], "function_call_output")
        self.assertIn("Lisbon", tool["output"])
        raw = "<answer>Lisbon</answer>"
        self.assertEqual(final["response"]["output"][0]["content"][0]["text"], raw)
        self.assertIn("Use the retrieve_webpage tool.", text)
        self.assertIn("The city is Lisbon.", text)
        self.assertIn("function_call_output", text)
        self.assertIn(raw, text)
        self.assertNotIn("Bearer test", text + json.dumps(calls))
        self.assertNotIn("private-header", text + json.dumps(calls))

    def test_sensitive_data_and_audio_stay_out_of_logs(self):
        """Check redaction on both sides, including server errors and audio uploads."""
        reasoning = {
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "Public summary."}],
            "encrypted_content": "private-encrypted",
            "content": [{"type": "reasoning_text", "text": "private-raw"}],
        }
        image = {"type": "input_image", "image_url": "data:image/png;base64,YWJj"}
        body = {
            "input": [{"role": "user", "content": [image]}, reasoning],
            "metadata": {"tag": "private-input"},
        }
        reply = {"output": [reasoning], "metadata": {"tag": "private-output"}}
        responses = [
            httpx.Response(200, json=reply),
            httpx.Response(400, json={"error": {"message": "private-error"}}),
            httpx.Response(200, json={"text": "private-transcript"}),
        ]
        log = LLMLog(enabled=True)
        printed = io.StringIO()
        transport = httpx.MockTransport(lambda request: responses.pop(0))
        with redirect_stdout(printed), httpx.Client(
            transport=transport, event_hooks=log.hooks, base_url="https://mock.invalid/v1/"
        ) as client:
            client.post("responses", json=body)
            client.post("responses", json={"input": "Bearer private-token"})
            before_audio = len(log.calls)
            audio = {"file": ("sample.mp3", b"private-audio")}
            client.post("audio/transcriptions", files=audio)
        self.assertEqual(before_audio, 2)
        self.assertEqual(len(log.calls), before_audio)
        recorded = printed.getvalue() + json.dumps(log.calls)
        self.assertIn("Public summary.", recorded)
        self.assertNotIn("private-", recorded)
        self.assertNotIn("YWJj", recorded)
