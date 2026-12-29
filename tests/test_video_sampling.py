"""Check timing, coverage and cache behavior on synthetic recordings only."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gaia_agent.memory import EvidenceStore
from gaia_agent.tools import video_sampling as video
from gaia_agent.tools.failures import ToolFailure


class SelectionTests(unittest.TestCase):
    def test_stratified_random_is_repeatable_and_spans_the_clip(self):
        rows = [(i * 100, False, 0, 0) for i in range(1200)]
        def indices(seed):
            return video._choose(rows, 0, 120, 1, "random", 160, seed)
        first = indices(8)
        self.assertEqual(first, indices(8))
        self.assertNotEqual(first, indices(9))
        self.assertLessEqual(first[0], 10)
        self.assertGreaterEqual(first[-1], 1190)
        self.assertEqual(first, sorted(set(first)))

    def test_irregular_source_timestamps_and_sampling_caps(self):
        rows = [(ms, False, 0, 0) for ms in (0, 20, 999, 1120, 1800, 2010)]
        self.assertEqual(video._choose(rows, 0, 3, 1, "uniform", 160, 0), [0, 3, 5])
        with self.assertRaises(ToolFailure):
            video._choose(rows, 0, 3, 1, "keyframes", 160, 0)
        busy = [(i * 40, True, 12, 12) for i in range(3000)]
        for strategy in video.STRATEGIES:
            picks = video._choose(busy, 0, 120, 30, strategy, 48, 0)
            self.assertLessEqual(len(picks), 48)
            self.assertGreater(picks[-1], 2900)

    def test_change_peak_between_cuts_and_encoded_anchors(self):
        rows = [(i * 40, i % 25 == 0, 0, 5 if i == 42 else 0) for i in range(100)]
        selected = video._choose(rows, 0, 4, 1, "adaptive", 160, 0)
        self.assertTrue({0, 25, 42, 50, 75, 99}.issubset(selected))

    def test_motion_and_task_shape_the_automatic_density(self):
        static = [(i * 50, False, 0, 0) for i in range(400)]
        busy = [(i * 50, False, 0, 4) for i in range(400)]
        quiet = video._automatic_rate(static, 20, None)
        active = video._automatic_rate(busy, 20, None)
        comparison = video._automatic_rate(busy, 20, "across_scenes")
        self.assertLess(quiet, active)
        self.assertGreater(comparison, active)
        self.assertLess(len(video._choose(static, 0, 20, quiet, "adaptive", 200, 0)),
                        len(video._choose(busy, 0, 20, active, "adaptive", 200, 0)))

    def test_transitions_have_neighbors_on_both_sides_without_displacing_a_grid(self):
        rows = [(i * 50, False, 12 if i == 47 else 0, 0) for i in range(120)]
        grid = set(video._choose(rows, 0, 6, 1, "uniform", 20, 0))
        picks = video._choose(rows, 0, 6, 1, "adaptive", 20, 0)
        self.assertTrue(grid.issubset(picks))
        self.assertTrue({37, 47, 57}.issubset(picks))

    def test_short_event_in_a_quiet_shot_survives_motion_elsewhere(self):
        rows = [(i * 50, False, 0, 6 if i < 80 or i == 135 else 0) for i in range(160)]
        picks = video._choose(rows, 0, 8, 1, "adaptive", 30, 0)
        self.assertIn(135, picks)
        self.assertIn(10, picks)
        self.assertTrue(set(range(0, 160, 20)).issubset(picks))

    def test_onset_and_motion_peak_provide_distinct_context(self):
        # A local transition can be below the shot threshold. The return
        # occurs nearer the middle of the gap, on top of continuing movement.
        rows = [(i * 20, False, 0, 1) for i in range(150)]
        for i in (4, 25):
            rows[i] = (i * 20, False, 4, 5)
        selected = video._choose(rows, 0, 3, 1, "adaptive", len(rows), 0)
        self.assertTrue({0, 4, 25, 50}.issubset(selected))

    def test_spread_under_tight_capacity_reports_a_reduced_grid(self):
        rows = [(i * 125, False, 0, 0) for i in range(160)]
        info = {}
        selected = video._choose(rows, 0, 20, 2, "adaptive", 5, 0, report=info)
        self.assertTrue(info["budget_limited"])
        self.assertEqual((info["baseline"], info["baseline_kept"]), (40, 5))
        self.assertEqual((selected[0], selected[-1]), (0, 156))

    def test_long_view_keeps_all_selected_times_unless_caller_requests_a_cap(self):
        rows = [(i * 50, False, 0, 0) for i in range(1600)]
        with patch.object(video, "_window", return_value=(b"", {}, 80, 0, 80)), \
                patch.object(video, "_timeline", return_value=([], rows)), \
                patch.object(video, "_sample_images") as decode:
            decode.side_effect = lambda *a: ({rows[i][0] / 1000: b"" for i in a[5]}, {})
            full = video.sample_video(None, None, individual=True, strategy="uniform", fps=20)
            self.assertEqual(len(full.frames), len(rows))
            self.assertFalse(full.stats["budget_limited"])
            limited = video.sample_video(None, None, individual=True, strategy="uniform", fps=20, image_budget=11)
            self.assertEqual(limited.stats["selected_before_limit"], len(rows))
            self.assertTrue(limited.stats["budget_limited"])
            self.assertEqual(len(limited.frames), 11)

    def test_explicit_limit_balances_time_coverage_and_local_changes(self):
        rows = [(i * 40, False, 0, 7 if i in (27, 194) else 0) for i in range(240)]
        picks = video._limited_survey(rows, list(range(len(rows))), 4)
        self.assertEqual(picks, [0, 27, 194, 239])
        self.assertEqual(len(video._limited_survey(rows, list(range(len(rows))), 1)), 1)


@unittest.skipUnless(all(shutil.which(x) for x in ("ffmpeg", "ffprobe", "prlimit")),
                     "Requires FFmpeg and prlimit.")
class TimelineTests(unittest.TestCase):
    def setUp(self):
        """The white flash happens between the 1 fps survey's regular sample times."""
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.store = EvidenceStore(root)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=128x72:r=10:d=6,"
             "drawbox=w=iw:h=ih:c=white:t=fill:enable='between(n,23,24)'",
             "-threads:v", "1", "-c:v", "mpeg4", "-g", "15", "test.mp4"],
            cwd=root, env={"PATH": "/usr/bin:/bin:/usr/local/bin"}, timeout=15, check=True,
        )
        self.clip = self.store.put("test.mp4", Path(root, "test.mp4").read_bytes())

    def test_equal_brightness_chroma_changes_and_small_interior_events(self):
        # Generate directly in YUV so the luma plane is identical for every frame.
        for width, duration in [(128, 1), (128, 13), (16, 5), (0, 0)]:
            with self.subTest(width=width, duration=duration):
                root = self.enterContext(tempfile.TemporaryDirectory())
                source = bytearray()
                for index in range(72):
                    source.extend(bytes([105]) * (128 * 72))
                    plane = bytearray([85]) * (64 * 36)
                    if 19 <= index < 19 + duration:
                        for y in range(min(36, width // 2)):
                            plane[y * 64:y * 64 + width // 2] = bytes([208]) * (width // 2)
                    source.extend(plane)
                    source.extend(bytes([154]) * (64 * 36))
                subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-s", "128x72", "-r", "12",
                                "-pix_fmt", "yuv420p", "-i", "pipe:0", "-threads", "1", "-c:v", "ffv1",
                                "indicator.mkv"], input=source, cwd=root, check=True, timeout=15)
                asset = self.store.put("indicator.mkv", Path(root, "indicator.mkv").read_bytes())
                view = video.sample_video(self.store, asset, individual=True)
                selected = {round(s * 12) for s in view.frames}
                if width:
                    self.assertTrue(selected.intersection(range(19, 19 + duration)), selected)
                    self.assertTrue(any(i < 19 for i in selected))
                    self.assertTrue(any(i >= 19 + duration for i in selected))
                else:
                    self.assertEqual(view.stats["cuts"], 0)
                    self.assertLess(len(selected), 12)

    def test_frame_index_reused_across_all_strategies(self):
        uniform = video.sample_video(self.store, self.clip, strategy="uniform")
        self.assertEqual(list(uniform.frames), [0, 1, 2, 3, 4, 5])
        self.assertEqual(uniform.stats["decoded"], 60)
        with patch.object(video, "_scan", side_effect=AssertionError("Rescanned")):
            adaptive = video.sample_video(self.store, self.clip)
            self.assertIn(2.3, adaptive.frames)
            self.assertEqual(adaptive.stats["cuts_shown"], 2)
            keys = video.sample_video(self.store, self.clip, strategy="keyframes")
            self.assertEqual(keys.stats["keyframes"], len(keys.frames))
            self.assertTrue(set(keys.frames).issubset({i / 10 for i in range(60)}))
            shots = video.sample_video(self.store, self.clip, strategy="shots", detail="360p")
            self.assertEqual(len(shots.frames), 3)
            self.assertIn(2.4, shots.frames)
            with patch.object(video, "_sample", side_effect=AssertionError("Resampled")):
                cache = video.sample_video(EvidenceStore(self.store.root), self.clip)
                self.assertEqual(cache.frames, adaptive.frames)

    def test_frames_are_independent_images_reusable_in_another_selection(self):
        first = video.sample_video(self.store, self.clip, strategy="uniform")
        for timestamp, ref in first.image_ids.items():
            saved = self.store.get(ref)
            self.assertEqual((saved.parent_id, saved.mime), (self.clip.id, "image/jpeg"))
            self.assertEqual(self.store.read(ref), first.frames[timestamp])
        with patch.object(video, "_sample", side_effect=AssertionError("Decoded an existing sample")):
            subset = video.sample_video(self.store, self.clip, timestamps=[1, 4], detail="preview")
        self.assertEqual(subset.image_ids, {t: first.image_ids[t] for t in (1, 4)})
        detail = video.sample_video(self.store, self.clip, timestamps=[1], detail="detail")
        self.assertNotEqual(first.image_ids[1], detail.image_ids[1])

    def test_segment_boundaries_and_off_grid_seeks(self):
        with patch.object(video, "CHUNK", 2):
            sample = video.sample_video(self.store, self.clip, strategy="uniform", fps=2)
            self.assertEqual(list(sample.frames), [i / 2 for i in range(12)])
            self.assertEqual(sample.stats["decoded"], 60)
        focused = video.sample_video(self.store, self.clip, strategy="uniform",
                                     start=2.21, end=2.51, fps=10, detail="detail")
        self.assertEqual(list(focused.frames), [2.3, 2.4, 2.5])

    def test_exact_revisits_share_the_frame_budget_and_never_round_to_a_neighbor(self):
        sample = video.sample_video(self.store, self.clip, start=1, end=5, strategy="uniform",
                                    fps=10, detail="detail", image_budget=11, priority_times=[0, 2.3, 2.301, 2.4, 5])
        self.assertEqual(len(sample.frames), 11)
        self.assertEqual(sample.stats["revisited"], [2.3, 2.4])
        self.assertEqual(sample.stats["missing_revisits"], [2.301])
        self.assertTrue(all(1 <= time < 5 for time in sample.frames))
        self.assertEqual(sample.stats["images"], len(sample.frames))

    def test_automatic_density_is_auditable_and_scale_independent(self):
        results = [video.sample_video(self.store, self.clip, detail=detail, individual=True)
                   for detail in ("preview", "360p", "detail")]
        self.assertTrue(all(list(r.frames) == list(results[0].frames) for r in results))
        self.assertTrue(all(r.stats["requested_fps"] is None for r in results))
        self.assertEqual(results[0].stats["cut_before"], [2.3, 2.5])
        self.assertIn(2.4, results[0].frames)
        self.assertLess(len(results[0].frames), results[0].stats["decoded"])

    def test_exact_view_explains_the_exclusive_end_and_accepts_an_open_end(self):
        with self.assertRaisesRegex(ValueError, "strictly before end"):
            video.sample_video(self.store, self.clip, start=1.5, end=2, timestamps=[1.5, 2])
        selected = video.sample_video(self.store, self.clip, start=1.5, end=None, timestamps=[1.5, 2])
        self.assertEqual(list(selected.frames), [1.5, 2])

    def test_no_silent_exact_timestamp_substitution_when_budget_is_tight(self):
        with self.assertRaises(ValueError):
            video.sample_video(self.store, self.clip, timestamps=[0, 1, 2], image_budget=2)

    def test_incomplete_decoder_output_is_never_certified(self):
        with patch.object(video, "_sample", return_value={0: b"first"}):
            with self.assertRaisesRegex(ToolFailure, "selected presentation times"):
                video.sample_video(self.store, self.clip, timestamps=[0, 1])
