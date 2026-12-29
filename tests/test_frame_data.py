"""Verify sampling, one-to-one binding and recovery without downloading a video."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from gaia_agent.models import BudgetExhausted
from gaia_agent.tools.contracts import FrameBatch
from gaia_agent.tools.frame_data import collect_frames
from gaia_agent.tools.video import VideoProgress


def readings(*positions):
    """Include explicit empty frames and repeat labels. Neither is missing data."""
    return FrameBatch(rows=[dict(position=i, labels=[] if i == 1 else ["x", "x"],
                                  uncertain=[], note="") for i in positions])


class FrameDataTests(unittest.TestCase):
    def setUp(self):
        self.models = Mock(max_calls=20, calls=0)
        self.models.available.return_value = True
        self.clip = SimpleNamespace(id="clip")
        self.grids = {"adaptive": range(156), "shots": range(155, 180)}
        self.enterContext(patch("gaia_agent.tools.frame_data.sample_video", self.sample))

    def sample(self, store, clip, *, strategy, detail, **options):
        """One overlapping time permits checking which image reached the reader."""
        frames = {t: f"{detail}/{t}".encode() for t in self.grids[strategy]}
        return SimpleNamespace(frames=frames, stats=dict(strategy=strategy, detail=detail,
                               duration=200, start=0, end=200, decoded=500, keyframes=20, cuts=24, bundle=detail))

    def collect(self, **kwargs):
        frames, passes = [], []
        brief = dict(unit="marking", grouping="by shape", sampling="combined")
        collect_frames(None, self.clip, self.models, brief, progress=VideoProgress("Markings"),
                       frames=frames, passes=passes, visited=set(), **kwargs)
        return dict(frames=frames, video_passes=passes)

    def test_all_selected_images_get_a_row_even_when_the_reader_reorders_replies(self):
        def reverse(query, images, *, sequence):
            return readings(*range(len(sequence.targets), 0, -1))

        self.models.read_frames.side_effect = reverse
        data = self.collect(detail="detail")  # Can't override the planner's combined grid.
        view, = data["video_passes"]
        self.assertEqual(view["sources"], {"adaptive": 156, "shots": 25})
        self.assertEqual(view["selected"], list(range(180)))
        self.assertEqual(view["batches"], 10)
        self.assertFalse(view["provisional"])
        self.assertEqual([row["seconds"] for row in data["frames"]], list(range(180)))
        images = [image for call in self.models.read_frames.call_args_list for t, (_, image) in
                  zip(call.kwargs["sequence"].times, call.args[1], strict=True) if t in call.kwargs["sequence"].targets]
        self.assertEqual(len(images), 180)
        self.assertEqual(images[155], b"detail/155")
        self.assertEqual(data["frames"][0]["labels"], [])
        self.assertEqual(data["frames"][1]["labels"], ["x", "x"])

    def test_long_survey_leaves_room_for_identification_repair_and_review(self):
        self.models.calls = 2
        self.models.read_frames.side_effect = lambda query, images, sequence: readings(*range(1, len(sequence.targets) + 1))
        data = self.collect()
        self.assertEqual(len(data["frames"]), 180)
        self.assertEqual(self.models.read_frames.call_count, 8)

    @patch("gaia_agent.tools.frame_data.speech_context", return_value="\nSpoken clue")
    def test_guide_can_use_requested_speech_but_cannot_supply_missing_observations(self, speech):
        self.grids = {"adaptive": [1], "shots": [2]}
        guide = [dict(mention="amber", label="gold", markers="gold finish")]
        self.models.frame_guide.return_value = guide
        self.models.read_frames.return_value = readings(1, 2)
        data = self.collect(excerpt="amber", mode="both", audio_artifact="audio")
        speech.assert_called_once_with(None, "audio", self.models, 0, 200)
        self.models.frame_guide.assert_called_once_with("Markings", "amber\nSpoken clue")
        self.assertEqual(self.models.read_frames.call_args.kwargs["guide"], guide)
        self.assertEqual(data["frames"][0]["labels"], [])
        self.assertEqual(data["frames"][1]["labels"], ["x", "x"])

    def test_missing_and_duplicate_positions_are_retried_without_repeating_good_images(self):
        self.grids = {"adaptive": [0, 1, 2], "shots": [3]}
        self.models.read_frames.side_effect = [readings(1, 2, 2, 4, 9), readings(1, 2)]
        capture = Mock()
        data = self.collect(on_batch=capture)
        # Observe both original replies before the invalid positions are discarded.
        original, repair = capture.call_args_list
        self.assertEqual(original.args, ("clip", "Markings", [0, 1, 2, 3], readings(1, 2, 2, 4, 9)))
        self.assertEqual(repair.args, ("clip", "Markings", [1, 2], readings(1, 2)))
        self.assertEqual(self.models.read_frames.call_args.args[1],
                         [("image/jpeg", b"360p/1"), ("image/jpeg", b"360p/2")])
        self.assertEqual(len(data["frames"]), 4)
        self.assertFalse(data["video_passes"][0]["missing"])

    def test_trace_does_not_repeat_a_cached_response_on_resume(self):
        self.grids = {"adaptive": [1], "shots": [2]}
        progress = VideoProgress("Markings", replies={(0, 0): readings(2, 1)})
        capture = Mock()
        collect_frames(None, self.clip, self.models, dict(unit="marking", grouping="shape", sampling="combined"),
                       progress=progress, frames=[], passes=[], visited=set(), on_batch=capture)
        self.models.read_frames.assert_not_called()
        capture.assert_not_called()

    def test_bad_reply_then_incomplete_repair_leaves_explicit_gaps(self):
        self.grids = {"adaptive": [1], "shots": [2]}
        self.models.read_frames.side_effect = [ValueError("Invalid response"), readings(2)]
        data = self.collect()
        self.assertEqual(data["video_passes"][0]["missing"], [1])
        self.assertTrue(data["video_passes"][0]["provisional"])
        self.assertEqual([f["seconds"] for f in data["frames"]], [2])

    def test_limited_budget_leaves_room_for_review_and_does_not_invent_zeroes(self):
        self.models.available.return_value = False
        data = self.collect()
        self.models.read_frames.assert_not_called()
        self.assertTrue(data["video_passes"][0]["provisional"])
        self.assertEqual(data["frames"], [])
        self.assertTrue(data["video_passes"][0]["budget_limited"])
        self.assertEqual(data["video_passes"][0]["missing"], list(range(180)))
        self.assertEqual(data["video_passes"][0]["max_uninspected_gap"], 200)

    def test_refined_view_extends_previous_rows_and_updates_only_revisited_instants(self):
        self.grids = {"adaptive": [1], "shots": [2], "uniform": [2, 3]}
        self.models.read_frames.side_effect = [readings(1, 2), readings(1, 2)]
        first = self.collect()
        later = self.collect(previous=first, strategy="uniform", detail="detail")
        self.assertEqual([v["strategy"] for v in later["video_passes"]], ["combined", "uniform"])
        self.assertEqual([r["seconds"] for r in later["frames"]], [1, 2, 3])
        self.assertEqual(first["frames"][1]["labels"], ["x", "x"])
        self.assertEqual(later["frames"][1]["labels"], [])

    def test_followup_without_enough_budget_preserves_the_original_survey(self):
        self.models.available.return_value = False
        with self.assertRaises(BudgetExhausted):
            self.collect(previous=dict(frames=[{"seconds": 0}]), detail="detail")
        self.models.read_frames.assert_not_called()

    def test_explicit_followup_preserves_requested_resolution_and_new_readings(self):
        self.grids = {"adaptive": [1], "shots": [2], "uniform": [2, 3]}
        self.models.read_frames.side_effect = [readings(1, 2), readings(1, 2)]
        first = self.collect()
        later = self.collect(previous=first, strategy="uniform", detail="360p")
        self.assertEqual(self.models.read_frames.call_args.args[1], [("image/jpeg", b"360p/2"),
                                                                  ("image/jpeg", b"360p/3")])
        self.assertEqual(later["frames"][1]["labels"], [])
        self.assertEqual(first["frames"][1]["labels"], ["x", "x"])
