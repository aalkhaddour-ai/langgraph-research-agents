"""Exercise video checkpoints through the actual toolbox and a synthetic transport."""

import json
import tempfile
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI

from gaia_agent.memory import EvidenceStore
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.models import Models
from gaia_agent.tools.contracts import ResearchStep
from gaia_agent.tools.toolbox import Toolbox
from gaia_agent.tools.video_sampling import VideoSample


def sample(store, artifact, *, detail, timestamps=None, **options):
    """Stand in for the decoder so interruption tests can run without FFmpeg."""
    # The real decoder emits the requested timestamps in playback order.
    times = sorted(timestamps) if timestamps else [0, 1, 2, 3]
    stats = dict(detail=detail, individual=True, start=0, end=4, cuts=0,
                 sampled=len(times), images=len(times), decoded=4, max_gap=1,
                 strategy="recheck" if timestamps else "uniform")
    frames = {t: bytes([int(t)]) for t in times}
    return VideoSample(frames, [("image/jpeg", data) for data in frames.values()], "Coverage.", stats)


class VideoResumeTests(unittest.TestCase):
    def setUp(self):
        self.sleep = self.enterContext(patch("gaia_agent.models.sleep"))
        self.enterContext(patch("gaia_agent.tools.video.sample_video", sample))
        self.enterContext(patch("gaia_agent.tools.video.DESCRIPTION_BATCH_SIZE", 2))
        self.requests = []
        self.replies = [dict(image_1="Early.", image_2="Square."),
                        dict(image_1="Circle.", image_2="Late.")]
        client = self.enterContext(OpenAI(
            api_key="test", base_url="https://mock.invalid/v1",
            http_client=httpx.Client(transport=httpx.MockTransport(self.respond)),
        ))
        self.models = Models(client, "test", {}, native=False, max_calls=20, timeout=60)
        store = EvidenceStore(self.enterContext(tempfile.TemporaryDirectory()))
        self.tools = Toolbox(store, self.models, allow_code=False)
        self.memory = WorkingMemory()
        self.action = ResearchStep(
            action="analyze_video", source=store.put("clip.mp4", b"video").id, offset=0,
            text="Which shapes?", video=dict(start=0, end=None, fps=1, mode="visual",
                                             comparison="fine_distinctions"),
        )

    def respond(self, request):
        self.requests.append(json.loads(request.content))
        reply = self.replies.pop(0)
        if isinstance(reply, int):
            return httpx.Response(reply, json={"error": {"message": "raw diagnostic"}})
        block = dict(type="output_text", text=json.dumps(reply))
        message = dict(type="message", role="assistant", content=[block])
        return httpx.Response(200, json=dict(status="completed", output=[message]))

    def test_only_the_interrupted_batch_is_retried(self):
        self.replies.insert(1, 503)
        item = self.tools.run(self.action, self.memory)
        self.assertEqual(self.requests[1], self.requests[2])
        self.sleep.assert_called_once()
        self.assertGreaterEqual(self.models.usage[1]["retry_wait_seconds"], 1)
        self.assertEqual(self.models.calls, 3)
        self.assertEqual(self.models.retries, ["analyze_video"])
        self.assertNotIn("provisional", item.provenance)
        self.assertEqual([f["seconds"] for f in self.memory.frames(item.id)], [0, 1, 2, 3])

    def test_every_reading_can_be_recalled_without_resampling(self):
        item = self.tools.run(self.action, self.memory)
        rows = self.memory.frames(item.id)
        self.assertEqual([r["description"] for r in rows], ["Early.", "Square.", "Circle.", "Late."])
        self.assertEqual(self.memory.frames(item.id, query="circle"), [rows[2]])
        self.assertEqual(self.memory.frames(item.id, rows[1]["frame_id"]), [rows[1]])
        self.assertEqual(len(self.requests), 2)
        self.assertIn("Inspected 4/4", item.text)

    def test_empty_description_retries_only_the_missing_frame(self):
        self.replies[0]["image_1"] = " "
        self.replies.append(dict(image_1="Recovered."))
        item = self.tools.run(self.action, self.memory)
        self.assertEqual(self.memory.frames(item.id)[0]["description"], "Recovered.")
        self.assertEqual([r["images"] for r in self.models.usage], [3, 3, 1])
        self.assertFalse(item.provenance.get("provisional"))

    def test_missing_frame_remains_addressable_and_explicit(self):
        self.replies[0]["image_2"] = " "
        self.replies.append(dict(image_1=" "))
        item = self.tools.run(self.action, self.memory)
        self.assertTrue(item.provenance["provisional"])
        self.assertEqual(item.provenance["video_passes"][0]["missing"], [1])
        self.assertIn("Inspected 3/4", item.text)
        self.assertIsNone(self.memory.frames(item.id)[1]["description"])

    def test_resume_reuses_verified_frames_and_restores_duplicate_guard(self):
        self.replies[1:1] = [503, 503]
        first = self.tools.run(self.action, self.memory)
        self.assertTrue(first.provenance["provisional"])
        self.assertTrue(first.provenance["resumable"])
        self.assertNotIn("raw diagnostic", first.text)
        self.assertIn("Early.", first.text)
        self.assertIn("Inspected 2/4", first.text)
        resumed = self.tools.run(self.action, self.memory)
        self.assertEqual(self.requests[-1], self.requests[-2])
        self.assertEqual(len(self.requests), 4)
        self.assertIn("Inspected 4/4", resumed.text)
        self.assertNotIn("provisional", resumed.provenance)
        self.assertNotIn("resumable", resumed.provenance)
        self.assertEqual(self.tools.run(self.action, self.memory).error["code"], "duplicate")

    def test_rewording_resumes_original_scope_only_once(self):
        self.replies[1:] = [503, 503, 503]
        first = self.tools.run(self.action, self.memory)
        self.assertIn("Early.", first.text)
        self.action.text = "Try once more."
        last = self.tools.run(self.action, self.memory)
        self.assertIn("Early.", last.text)
        self.assertNotIn("resumable", last.provenance)
        self.assertEqual(self.requests[-1], self.requests[-2])
        self.action.text = "Try a third time."
        self.assertEqual(self.tools.run(self.action, self.memory).error["code"], "duplicate")
        self.assertEqual(self.models.calls, 4)

    def test_no_retry_can_spend_reserved_calls(self):
        self.models.max_calls = 5
        self.replies[1:] = [503]
        item = self.tools.run(self.action, self.memory)
        self.assertTrue(item.provenance["provisional"])
        self.assertNotIn("resumable", item.provenance)
        self.assertEqual(self.models.max_calls - self.models.calls, 3)
        self.assertFalse(self.models.retries)

    def test_permanent_failure_keeps_finished_inventory_without_retrying(self):
        self.replies[1:] = [400]
        item = self.tools.run(self.action, self.memory)
        self.assertTrue(item.provenance["provisional"])
        self.assertIn("Inspected 2/4", item.text)
        self.assertNotIn("raw diagnostic", item.text)
        self.assertNotIn("resumable", item.provenance)
        self.assertFalse(self.models.retries)

    def test_requested_detail_obeys_the_explicit_timestamp_list(self):
        self.tools.run(self.action, self.memory)
        self.replies.append(dict(image_1="Outlined circle."))
        self.action.video.detail = "detail"
        self.action.video.timestamps = [2]
        detail = self.tools.run(self.action, self.memory)
        self.assertEqual([r["seconds"] for r in self.memory.frames(detail.id)], [2])
        self.assertEqual(self.models.calls, 3)

    def test_repeated_timing_but_different_timestamps_is_a_new_action(self):
        self.action.video.timestamps = [0, 1]
        self.tools.run(self.action, self.memory)
        self.action.video.timestamps = [2, 3]
        second = self.tools.run(self.action, self.memory)
        self.assertIn("Late.", second.text)
        self.action.video.timestamps = [3, 2]
        self.assertEqual(self.tools.run(self.action, self.memory).error["code"], "duplicate")

    def test_measurement_does_not_change_the_next_request_into_a_calculation(self):
        from gaia_agent.agents.llm.state import Action

        tools = Toolbox(self.tools.store, self.models, allow_code=True)
        schema = tools.capabilities.schema(Action)
        request = dict(action="analyze_video", text="Inspect", source=self.action.source,
                       video=self.action.video)
        measured = schema(step=dict(request, measurement=dict(
            unit="shapes", grouping="by outline", aggregate="total", sampling="requested")))
        with patch("gaia_agent.tools.toolbox.collect_frames", return_value="No usable rows.") as collect:
            tools.run(measured, self.memory)
            collect.assert_called_once()
            result = tools.run(schema(step=dict(request, measurement=None)), self.memory)
            self.assertIn("Inspected 4/4", result.text)
            collect.assert_called_once()
