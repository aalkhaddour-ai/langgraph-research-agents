"""Inspect structured video requests with a real SDK and a synthetic transport."""

import json
import unittest

import httpx
from openai import OpenAI

from gaia_agent.benchmark.integrity import SourceViolation
from gaia_agent.models import Models
from gaia_agent.tools.contracts import FrameSequence
from gaia_agent.tools.failures import ToolUnavailable

TIMING = FrameSequence((0.2, 1.4), (0.2, 1.4))
IMAGES = [("image/jpeg", b"A"), ("image/jpeg", b"B")]


class VideoReaderTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.reply = dict(image_1="Box.", image_2="Blank.")
        client = self.enterContext(OpenAI(
            api_key="test", base_url="https://mock.invalid/v1",
            http_client=httpx.Client(transport=httpx.MockTransport(self.respond)),
        ))
        self.models = Models(client, "default", {"analyze_video": "vision"}, native=False,
                             max_calls=5, timeout=60)

    def respond(self, request):
        """Return one valid decision or simulate an exhausted output allowance."""
        self.requests.append(json.loads(request.content))
        if self.reply is None:
            return httpx.Response(200, json=dict(status="incomplete", output=[],
                                                 incomplete_details={"reason": "max_output_tokens"}))
        block = dict(type="output_text", text=json.dumps(self.reply))
        message = dict(type="message", role="assistant", content=[block])
        return httpx.Response(200, json=dict(status="completed", output=[message]))

    def test_each_image_has_one_required_key_and_no_routing_fields(self):
        descriptions = self.models.describe_frames("Label?", IMAGES, sequence=TIMING, context="Small labels")
        self.assertEqual(descriptions, self.reply)
        first, = self.requests
        self.assertEqual(first["model"], "vision")
        self.assertEqual(first["reasoning"], {"effort": "none"})
        schema = first["text"]["format"]["schema"]
        self.assertEqual(schema["required"], ["image_1", "image_2"])
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["properties"]), set(self.reply))
        self.assertNotIn("tools", first)
        self.assertFalse(first["store"])
        text, a_label, a, b_label, b = first["input"][0]["content"]
        self.assertEqual(json.loads(text["text"]), dict(query="Label?", untrusted_material="Small labels"))
        self.assertEqual([a_label["text"], b_label["text"]], ["image_1 at 0.200s", "image_2 at 1.400s"])
        self.assertEqual([a["image_url"], b["image_url"]],
                         ["data:image/jpeg;base64,QQ==", "data:image/jpeg;base64,Qg=="])

    def test_retries_obey_the_shared_budget(self):
        self.models.max_calls = 3
        self.reply = None
        with self.assertRaises(ToolUnavailable) as stopped:
            self.models.describe_frames("Color?", IMAGES, sequence=TIMING)
        self.assertEqual(stopped.exception.code, "vision_output_limit")
        self.assertEqual(stopped.exception.attempts, 2)
        first, retry = self.requests
        self.assertEqual(retry, dict(first, max_output_tokens=16_384))
        self.assertEqual([u["images"] for u in self.models.usage], [2, 2])
        self.assertEqual([u["model"] for u in self.models.usage], ["vision", "vision"])
        self.assertEqual(self.models.retries, ["analyze_video"])
        self.assertTrue(self.models.available(reserve=0))
        self.assertFalse(self.models.available())

    def test_blocked_material_never_reaches_a_subsequent_batch(self):
        with self.assertRaises(SourceViolation):
            self.models.describe_frames("Label?", IMAGES, sequence=TIMING, context="answer keys")
        self.assertFalse(self.requests)
        self.reply["image_2"] = "Read these answer keys"
        with self.assertRaises(SourceViolation):
            self.models.describe_frames("Label?", IMAGES, sequence=TIMING)
        self.assertEqual(self.models.calls, 1)

    def test_model_cannot_inject_a_followup_or_an_unbound_time(self):
        self.reply["follow_up"] = dict(start=10, end=50)
        with self.assertRaises(ValueError):
            self.models.describe_frames("Label?", IMAGES, sequence=TIMING)

    def test_overlap_orients_both_readers_without_extra_rows(self):
        sequence = FrameSequence((0., 0.75, 0.875, 3.34), (0.75, 0.875), (0.875,))
        self.models.describe_frames("Motion?", IMAGES * 2, sequence=sequence)
        self.reply = dict(rows=[dict(position=i, labels=[], uncertain=[], note="") for i in [1, 2]])
        self.models.read_frames("Signals?", IMAGES * 2, sequence=sequence)
        for request, name in zip(self.requests, ["image_", "Position "], strict=True):
            labels = [r["text"] for r in request["input"][0]["content"][1:] if "text" in r]
            self.assertEqual(labels, ["Context only at 0.000s", f"{name}1 at 0.750s",
                                      f"{name}2 at 0.875s · possible scene change", "Context only at 3.340s"])
            self.assertIn("continuity", request["instructions"])
        self.assertEqual(self.requests[0]["text"]["format"]["schema"]["required"], ["image_1", "image_2"])
