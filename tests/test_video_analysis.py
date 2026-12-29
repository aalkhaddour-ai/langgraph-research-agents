"""Run the video specialist on real pixels with a scripted, offline model."""

import shutil
import subprocess
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from gaia_agent.budget import BudgetProfile, RunBudget
from gaia_agent.memory import EvidenceStore
from gaia_agent.models import BudgetExhausted
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.video import analyze_video, inspection_limits


@unittest.skipUnless(all(shutil.which(x) for x in ("ffmpeg", "ffprobe", "prlimit")),
                     "Requires FFmpeg and prlimit.")
class VideoAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Generate an eight-second clip with a brief flash between whole seconds."""
        with tempfile.TemporaryDirectory() as root:
            subprocess.run(
                ["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                 "color=black:s=128x72:r=10:d=8,"
                 "drawbox=w=iw:h=ih:c=white:t=fill:enable='between(n,23,24)'",
                 "-threads:v", "1", "-c:v", "mpeg4", "clip.mp4"],
                cwd=root, env={"PATH": "/usr/local/bin:/usr/bin:/bin"}, check=True, timeout=15,
            )
            cls.data = Path(root, "clip.mp4").read_bytes()

    def setUp(self):
        self.store = EvidenceStore(self.enterContext(tempfile.TemporaryDirectory()))
        self.clip = self.store.put("clip.mp4", self.data)
        self.models = Mock()
        self.models.max_calls, self.models.calls = 20, 0
        self.models.available.return_value = True
        self.rounds = []
        self.passes = []

        def inspect(query, images, *, context, sequence):
            self.rounds.append(images)
            colors = []
            for t, (mime, data) in zip(sequence.times, images, strict=True):
                if t not in sequence.targets:
                    continue
                self.assertEqual(mime, "image/jpeg")
                with Image.open(BytesIO(data)) as image:
                    self.assertLessEqual(image.width / image.height, 2)
                    colors.append("White" if image.getpixel((1, 1))[0] > 128 else "Black")
            return {f"image_{i}": color for i, color in enumerate(colors, 1)}

        self.models.describe_frames.side_effect = inspect
        self.visited = set()

    def investigate(self, query="When is the flash?", **options):
        return analyze_video(self.store, self.clip, query, self.models, visited=self.visited,
                             passes=self.passes, **options)

    def test_entire_grid_is_bound_to_descriptions_and_reusable_images(self):
        text = self.investigate(fps=10, strategy="uniform")
        view, = self.passes
        self.assertIn("Inspected 80/80", text)
        self.assertIn("2.300s–2.400s (2 samples): White", text)
        self.assertEqual([len(group) for group in self.rounds], [17, 18, 18, 18, 17])
        self.assertFalse(view["provisional"])
        self.assertEqual([r["seconds"] for r in view["samples"] if r["visible"] == "White"], [2.3, 2.4])
        self.assertEqual(len(set(r["frame_id"] for r in view["samples"])), 80)
        self.assertEqual([self.store.read(r["image_id"]) for r in view["samples"]],
                         [image for call in self.models.describe_frames.call_args_list
                          for t, (_, image) in zip(call.kwargs["sequence"].times, call.args[1], strict=True)
                          if t in call.kwargs["sequence"].targets])

    def test_one_instant_at_the_end_is_not_discarded(self):
        text = self.investigate(fps=10, strategy="uniform", end=2.4)
        self.assertIn("2.300s: White", text)
        self.assertIn("24/24", text)
        self.assertEqual(self.passes[0]["samples"][-1]["visible"], "White")

    def test_empty_and_repeated_scenes_keep_every_frame(self):
        text = self.investigate(strategy="uniform")
        self.assertNotIn("White", text)
        self.assertIn("8 samples", text)
        self.assertEqual(len(self.passes[0]["samples"]), 8)

    def test_comparison_is_context_only_and_does_not_trigger_more_views(self):
        for comparison in ("fine_distinctions", "across_scenes", "none", None):
            with self.subTest(comparison=comparison):
                self.visited.clear()
                self.passes.clear()
                self.rounds.clear()
                self.investigate(comparison=comparison, strategy="uniform")
                self.assertEqual(len(self.passes), 1)
                self.assertEqual(len(self.rounds), 1)
                self.assertEqual(self.passes[0]["detail"], "360p")

    def test_only_caller_can_choose_a_new_window(self):
        first = self.investigate(strategy="uniform")
        self.assertNotIn("White", first)
        second = self.investigate(start=2, end=3, fps=10, detail="detail", strategy="uniform")
        self.assertIn("White", second)
        self.assertEqual([s["sampled"] for s in self.passes], [8, 10])
        self.assertEqual([s["detail"] for s in self.passes], ["360p", "detail"])

    def test_caller_can_bind_exact_times_at_another_resolution(self):
        self.investigate(strategy="uniform", fps=10)
        text = self.investigate(detail="detail", timestamps=[2.4, 2.2])
        self.assertEqual([s["seconds"] for s in self.passes[-1]["samples"]], [2.2, 2.4])
        self.assertIn("2.400s: White", text)
        self.assertEqual(self.passes[-1]["strategy"], "recheck")

    def test_nonexistent_time_does_not_silently_substitute_a_neighbor(self):
        with self.assertRaises(ValueError):
            self.investigate(timestamps=[2.333])
        self.assertFalse(self.rounds)

    def test_duplicate_view_does_not_call_reader_again(self):
        self.investigate()
        with self.assertRaises(ToolFailure) as error:
            self.investigate(query="Look again")
        self.assertEqual(error.exception.code, "duplicate")
        self.assertEqual(self.models.describe_frames.call_count, 1)

    def test_identical_timestamps_at_different_scales_allow_explicit_reinspection(self):
        for detail in ("preview", "360p", "detail"):
            self.investigate(detail=detail, timestamps=[2.3])
        self.assertEqual(len(self.rounds), 3)
        self.assertEqual({view["samples"][0]["visible"] for view in self.passes}, {"White"})

    def test_validation_retains_measurement_limits(self):
        for options in (dict(mode="other"), dict(start=4, end=2), dict(detail="detail", timestamps=[
                t / 10 for t in range(81)])):
            with self.assertRaises(ValueError):
                self.investigate(**options)
        self.assertFalse(self.rounds)

    def test_partial_readings_are_explicit_when_budget_expires(self):
        self.models.available.side_effect = [True, False]
        text = self.investigate(fps=10, strategy="uniform")
        self.assertIn("16/80", text)
        self.assertIn("64 unread", text)
        self.assertIn("budget", text.lower())
        self.assertTrue(self.passes[0]["budget_limited"])
        self.assertGreater(self.passes[0]["max_uninspected_gap"], 5)
        self.assertTrue(self.passes[0]["provisional"])
        self.assertEqual(len(self.passes[0]["missing"]), 64)

    def test_long_read_distinguishes_time_from_calls_without_dropping_samples(self):
        inspect = self.models.describe_frames.side_effect

        def delayed_reader(*args, **kwargs):
            budget.charge_model_request("reader")
            now[0] += 20
            return inspect(*args, **kwargs)

        self.models.describe_frames.side_effect = delayed_reader
        for timeout, calls, reason in [(300, 50, "time"), (900, 4, "model_calls"), (900, 50, None)]:
            with self.subTest(timeout=timeout, calls=calls):
                self.visited.clear()
                now = [0]
                budget = RunBudget(BudgetProfile(timeout=timeout, max_calls=calls), clock=lambda: now[0])
                self.models.budget = budget
                self.models.available.side_effect = budget.can_start_operation
                now[0] = 247  # Prior run work leaves time for just one request on the short profile.
                self.investigate(fps=10, strategy="uniform")
                view = self.passes[-1]
                coverage, _ = inspection_limits(dict(video_passes=[view], provisional=view["provisional"]))
                self.assertEqual(coverage["sampled"], 80)
                self.assertEqual(coverage["inspected"], 16 if reason else 80)
                self.assertEqual(coverage.get("budget_reason"), reason)
                self.assertEqual(view["provisional"], bool(reason))
                self.assertEqual(view["budget_limited"], bool(reason))
                self.assertTrue(budget.can_start_operation(final=True))

    def test_expired_request_never_invents_a_description(self):
        self.models.describe_frames.side_effect = BudgetExhausted
        text = self.investigate(strategy="uniform")
        self.assertIn("0/8", text)
        self.assertTrue(self.passes[0]["provisional"])
        self.assertTrue(all(s["visible"] is None for s in self.passes[0]["samples"]))

    def test_no_audio_does_not_force_another_visual_pass(self):
        text = self.investigate(mode="both", strategy="uniform")
        self.assertIn("No audio", text)
        self.assertEqual(len(self.rounds), 1)

    @patch("gaia_agent.tools.video.read_media")
    def test_audio_only_skips_vision(self, read):
        read.return_value = "Spoken."
        self.assertEqual(self.investigate(mode="audio"), "Spoken.")
        self.assertFalse(self.rounds)

    @patch("gaia_agent.tools.video.speech_context", return_value="Speech transcript.")
    def test_mixed_mode_reuses_one_transcript_across_batches(self, speech):
        text = self.investigate(mode="both", strategy="uniform", fps=10)
        speech.assert_called_once()
        self.assertEqual(text.count("Speech transcript."), 1)
        for call in self.models.describe_frames.call_args_list:
            self.assertIn("Speech transcript.", call.kwargs["context"])

    def test_resolution_does_not_limit_temporal_coverage(self):
        for detail in ("preview", "360p", "detail"):
            self.investigate(detail=detail, strategy="uniform", fps=10)
        self.assertEqual([view["inspected"] for view in self.passes], [80, 80, 80])

    def test_temporal_context_does_not_duplicate_a_brief_flash_at_a_boundary(self):
        with patch("gaia_agent.tools.video.DESCRIPTION_BATCH_SIZE", 8):
            self.investigate(fps=10, strategy="uniform")
        seq = [c.kwargs["sequence"] for c in self.models.describe_frames.call_args_list]
        self.assertEqual(seq[2].times[-2:], (2.3, 2.4))
        self.assertEqual(seq[3].times[:2], (2.3, 2.4))
        self.assertEqual(seq[2].targets[-1], 2.3)
        self.assertEqual(seq[3].targets[0], 2.4)
        self.assertEqual([r["seconds"] for r in self.passes[0]["samples"] if r["visible"] == "White"], [2.3, 2.4])

    def test_motion_across_a_batch_boundary_keeps_an_occlusion_empty(self):
        """Decode a moving square and use a pixel reader, without a model or network."""
        with tempfile.TemporaryDirectory() as root:
            subprocess.run(
                ["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                 "color=black:s=128x72:r=8:d=2[base];color=white:s=12x12:r=8:d=2[obj];"
                 "[base][obj]overlay=x='6*n':y=24:enable='not(between(n,7,8))'",
                 "-threads:v", "1", "-c:v", "mpeg4", "motion.mp4"],
                cwd=root, env={"PATH": "/usr/local/bin:/usr/bin:/bin"}, check=True, timeout=15)
            self.clip = self.store.put("motion.mp4", Path(root, "motion.mp4").read_bytes())

        def describe(query, images, *, context, sequence):
            readings = {}
            for t, (_, jpeg) in zip(sequence.times, images, strict=True):
                with Image.open(BytesIO(jpeg)) as image:
                    row = image.convert("L").crop((0, 30, 128, 31))
                    x = next((i for i in range(128) if row.getpixel((i, 0)) > 200), None)
                    readings[t] = "occluded" if x is None else str(x)
            return {f"image_{i}": readings[t] for i, t in enumerate(sequence.targets, 1)}

        self.models.describe_frames.side_effect = describe
        with patch("gaia_agent.tools.video.DESCRIPTION_BATCH_SIZE", 8):
            self.investigate("Track the moving square", strategy="uniform", fps=8)
        readings = [s["visible"] for s in self.passes[0]["samples"]]
        self.assertEqual(len(readings), 16)
        self.assertEqual(readings[7:9], ["occluded", "occluded"])
        self.assertLess(int(readings[6]), int(readings[9]))
        self.assertEqual(self.models.describe_frames.call_count, 2)
