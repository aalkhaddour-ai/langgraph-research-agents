"""Use real encoders, temporary artifacts and fake model callbacks. No network needed."""

import shutil
import subprocess
import tempfile
import unittest
import wave
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from gaia_agent.memory import EvidenceStore
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.media import MAX_FRAMES, analyze_audio, analyze_image, analyze_video, extract_frames
from gaia_agent.tools.metadata import inspect_metadata


class MediaTests(unittest.TestCase):
    """Only derived source material should persist between different questions."""

    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.store = EvidenceStore(root)
        self.ask = Mock(return_value="Brief finding.")
        self.speech = Mock(return_value="A synthetic transcript.")
        self.speech.model_name = "fake-transcriber"

    def test_image_preview_reused_but_questions_independent(self):
        """Check model-ready PNG pixels, size, and isolation from earlier questions."""
        file = BytesIO()
        Image.new("RGB", (1920, 960), "red").save(file, format="JPEG")
        image = self.store.put("photo.jpg", file.getvalue())
        for question in ("What color?", "What shape?"):
            self.assertEqual(analyze_image(self.store, image, question, self.ask), "Brief finding.")
            prompt, _, ((mime, data),) = self.ask.call_args.args
            self.assertEqual((prompt, mime), (question, "image/png"))
            with Image.open(BytesIO(data)) as preview:
                self.assertEqual(preview.size, (1600, 800))
                self.assertGreater(preview.getpixel((0, 0))[0], 240)
        self.assertEqual(self.ask.call_count, 2)
        self.assertEqual(len(self.store.list_artifacts(image.id)), 1)

    def test_bad_image_or_unsafe_video_parameters_stop_before_inference(self):
        bad = self.store.put("broken.png", b"invalid")
        with self.assertRaises(ValueError):
            analyze_image(self.store, bad, "Color?", self.ask)
        for options in (dict(start=-1), dict(fps=float("nan")), dict(start=2, end=2),
                        dict(end=float("inf")), dict(fps="1,evil"), dict(mode="unknown"),
                        dict(strategy="custom filter")):
            with self.subTest(options=options), self.assertRaises(ValueError):
                analyze_video(self.store, bad, "Color?", self.ask, self.speech, **options)
        self.ask.assert_not_called()
        self.speech.assert_not_called()

    def test_missing_binaries_are_reported_before_launch(self):
        """Report a safe dependency name without exposing OS diagnostics."""
        from gaia_agent.tools.media import _run

        for missing in ("ffprobe", "ffmpeg", "prlimit"):
            with (
                self.subTest(program=missing),
                patch("gaia_agent.tools.media.shutil.which",
                      side_effect=lambda name, path: None if name == missing else name),
                patch("gaia_agent.tools.media.subprocess.run") as run,
                self.assertRaises(ToolFailure) as failure,
            ):
                _run(b"", str(self.store.root), [] if missing == "ffmpeg" else None, duration=1)
            self.assertEqual(failure.exception.code, f"missing_{missing}")
            self.assertFalse(failure.exception.retryable)
            run.assert_not_called()

    def test_extract_frames_validates_before_running_ffmpeg(self):
        """A notebook preview follows the same parameter limits as the agent."""
        clip = self.store.put("bad.mp4", b"unreadable")
        with patch("gaia_agent.tools.media.subprocess.run") as run:
            for options in (dict(start=3, end=2), dict(fps=float("nan")), dict(strategy="custom")):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    extract_frames(self.store, clip, **options)
            run.assert_not_called()


@unittest.skipUnless(all(shutil.which(x) for x in ("ffmpeg", "ffprobe", "prlimit")),
                     "Install FFmpeg and prlimit for audio/video integration tests.")
class ClipTests(unittest.TestCase):
    """Use a tiny five-frame-per-second MP4 with or without a synthesized audio track."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.store = EvidenceStore(self.root / "artifacts")
        self.ask = Mock(return_value="Brief finding.")
        self.speech = Mock(return_value="A synthetic transcript.")
        self.speech.model_name = "fake-transcriber"

    def clip(self, audio=True, video="testsrc2=s=128x72:r=5:d=5"):
        """The index is at the end of the MP4, so the reader must support seeking."""
        inputs = ["-f", "lavfi", "-i", "sine=440:duration=5"] if audio else []
        subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-filter_threads", "1",
             "-f", "lavfi", "-i", video, *inputs,
             "-c:v", "mpeg4", "-threads:v", "1", "-c:a", "aac", "clip.mp4"],
            cwd=self.root, env={"PATH": "/usr/local/bin:/usr/bin:/bin"}, check=True, timeout=15,
        )
        return self.store.put("clip.mp4", (self.root / "clip.mp4").read_bytes())

    def test_scene_overview_and_focused_followup(self):
        """A hard cut off the uniform grid is visible at its actual presentation time."""
        clip = self.clip(False, "color=black:s=128x72:r=5:d=5,"
                                "drawbox=w=iw:h=ih:c=white:t=fill:enable='gte(t,1.4)'")
        args = (self.store, clip, "Color?", self.ask, self.speech)
        uniform = analyze_video(*args, fps=1)
        self.assertNotIn("1.400s", uniform)
        overview = analyze_video(*args, fps=1, strategy="scenes")
        self.assertIn("Possible scene changes at 1.400s", overview)
        self.assertIn("Largest gap", overview)
        frames = self.ask.call_args.args[2]
        self.assertEqual(len(frames), 5)
        with Image.open(BytesIO(frames[0][1])) as dark, Image.open(BytesIO(frames[-1][1])) as light:
            self.assertLess(dark.getpixel((0, 0))[0], 10)
            self.assertGreater(light.getpixel((0, 0))[0], 240)
        with patch("gaia_agent.tools.media._sample") as sample:
            self.assertEqual(analyze_video(*args, fps=1, strategy="scenes"), overview)
            sample.assert_not_called()
        focus = analyze_video(*args, start=1.1, end=1.7, fps=5)
        self.assertIn("1.200s, 1.400s, 1.600s", focus)
        self.assertEqual(len(self.store.list_artifacts(clip.id)), 3)

    def test_local_preview_and_agent_share_timestamped_jpegs(self):
        """Seek between frames and reuse the exact same evidence after reopening the store."""
        clip = self.clip(audio=False)
        frames = extract_frames(self.store, clip, start=1.1, end=1.8, fps=5)
        self.assertEqual(list(frames), [1.2, 1.4, 1.6])
        for jpeg in frames.values():
            with Image.open(BytesIO(jpeg)) as image:
                self.assertEqual((image.format, image.size), ("JPEG", (128, 72)))
        reopened = EvidenceStore(self.store.root)
        with patch("gaia_agent.tools.media._sample") as sample:
            answer = analyze_video(reopened, clip, "Color?", self.ask, self.speech,
                                   start=1.1, end=1.8, fps=5.0)
            sample.assert_not_called()
        self.assertIn("1.200s, 1.400s, 1.600s", answer)
        self.assertEqual(self.ask.call_args.args[2], [("image/jpeg", jpeg) for jpeg in frames.values()])
        self.speech.assert_not_called()

    def test_no_cuts_falls_back_to_bounded_uniform_frames(self):
        clip = self.clip(False, "color=black:s=128x72:r=5:d=5")
        args = (self.store, clip, "Color?", self.ask, self.speech)
        uniform = analyze_video(*args, fps=30)
        self.assertEqual(analyze_video(*args, fps=30, strategy="scenes"), uniform)
        self.assertEqual(len(self.ask.call_args.args[2]), MAX_FRAMES)

    def test_separate_soundtrack_and_audio_only_share_a_clipped_window(self):
        """The transcript belongs to the audio input and covers only its available time."""
        clip = self.clip(audio=False)
        wav = BytesIO()
        with wave.open(wav, "wb") as track:
            track.setparams((1, 2, 16000, 0, "NONE", ""))
            track.writeframes(b"\x00\x00" * 48_000)
        audio = self.store.put("track.wav", wav.getvalue())
        readers = ("Speech?", self.ask, self.speech)
        combined = analyze_video(self.store, clip, *readers, start=1.1, end=4, mode="both",
                                 audio_artifact=audio)
        self.assertIn("Video interval 1.100–4.000s", combined)
        self.assertIn("Audio interval 1.100–3.000s", combined)
        self.assertTrue(self.ask.call_args.args[2])
        with wave.open(BytesIO(self.speech.call_args.args[0])) as speech:
            self.assertAlmostEqual(speech.getnframes() / speech.getframerate(), 1.9, places=2)
        analyze_video(self.store, audio, *readers, start=1.1, mode="audio")
        self.speech.assert_called_once()
        self.assertEqual(self.ask.call_args.args[2], [])
        self.assertEqual(self.store.list_artifacts(audio.id)[0].operation, "transcribe")
        self.assertEqual(self.store.list_artifacts(clip.id)[0].operation, "video_frames")
        with self.assertRaises(ToolFailure) as failure:
            analyze_video(self.store, audio, *readers, start=4, mode="audio")
        self.assertEqual(failure.exception.code, "invalid_window")
        with self.assertRaises(ToolFailure) as failure:
            analyze_video(self.store, audio, *readers, mode="visual")
        self.assertEqual(failure.exception.code, "no_video")
        with patch("gaia_agent.tools.media.MAX_SPEECH", 1), self.assertRaises(ToolFailure):
            analyze_video(self.store, audio, *readers, mode="audio")
        self.speech.assert_called_once()

    def test_real_frame_timestamps_and_matching_audio_window(self):
        """An off-grid seek at 1.1s selects the 1.2s frame, not an imaginary 1.1s frame."""
        clip = self.clip()
        options = dict(mode="both", start=1.1, end=3.2, fps=2)
        answer = analyze_video(self.store, clip, "What happened?", self.ask, self.speech, **options)
        question, text, images = self.ask.call_args.args
        self.assertEqual(question, "What happened?")
        self.assertIn("1.200s, 1.600s, 2.200s, 2.600s", text)
        self.assertIn("A synthetic transcript.", text)
        self.assertNotIn("A synthetic transcript.", answer)
        self.assertIn("1.200s", answer)
        self.assertIn("Samples can miss events", answer)
        self.assertEqual(len(images), 4)
        for mime, data in images:
            self.assertEqual(mime, "image/jpeg")
            with Image.open(BytesIO(data)) as frame:
                self.assertEqual(frame.size, (128, 72))
        data, filename = self.speech.call_args.args
        self.assertEqual(filename, "speech.wav")
        with wave.open(BytesIO(data)) as speech:
            self.assertEqual((speech.getnchannels(), speech.getframerate()), (1, 16_000))
            self.assertAlmostEqual(speech.getnframes() / speech.getframerate(), 2.1, places=2)
        analyze_video(self.store, clip, "Next question?", self.ask, self.speech, **options)
        self.assertEqual(self.ask.call_count, 2)
        self.speech.assert_called_once()
        derived = self.store.list_artifacts(clip.id)
        self.assertEqual(sorted(item.operation for item in derived), ["transcribe", "video_frames"])

    def test_metadata_reports_clip_duration_without_sampling_frames(self):
        """FFprobe alone reads a stored video. The tool creates no frame bundle."""
        clip = self.clip()
        facts, original = inspect_metadata(self.store, clip.id)
        self.assertEqual(original, clip)
        self.assertEqual(facts["duration_seconds"], 5.0)
        self.assertEqual((facts["width"], facts["height"]), (128, 72))
        self.assertTrue(facts["has_video"] and facts["has_audio"])
        self.assertEqual(self.store.list_artifacts(clip.id), [])

    def test_visual_budget_covers_the_clip_and_missing_speech_is_explicit(self):
        clip = self.clip(audio=False)
        answer = analyze_video(self.store, clip, "When?", self.ask, self.speech, fps=30, mode="both")
        self.assertLessEqual(len(self.ask.call_args.args[2]), MAX_FRAMES)
        self.assertIn("4.800s", answer)
        self.assertIn("No audio track", answer)
        self.speech.assert_not_called()
        with self.assertRaisesRegex(ValueError, "no audio track"):
            analyze_video(self.store, clip, "Words?", self.ask, self.speech, mode="audio")

    def test_timestamps_alone_are_not_a_video_finding(self):
        """The coverage prefix cannot turn NOT_FOUND into a successful observation."""
        self.ask.return_value = "NOT_FOUND"
        with self.assertRaisesRegex(ValueError, "No finding"):
            analyze_video(self.store, self.clip(audio=False), "When?", self.ask, self.speech)

    def test_audio_queries_cache_by_transcription_model(self):
        """A speech-only video query needs no frames. A changed model gets a fresh transcript."""
        clip = self.clip()
        analyze_video(self.store, clip, "Words?", self.ask, self.speech, mode="audio")
        self.assertEqual(self.ask.call_args.args[2], [])
        voice = self.store.put("voice.wav", self.speech.call_args.args[0])
        for model in ("one", "one", "two"):
            self.speech.model_name = model
            analyze_audio(self.store, voice, "What was said?", self.ask, self.speech)
        self.assertEqual(self.speech.call_count, 3)
        self.assertEqual(self.ask.call_count, 4)
        self.assertEqual(len(self.store.list_artifacts(voice.id)), 2)

    def test_different_queries_share_only_the_cached_transcript(self):
        clip = self.clip()
        self.speech.return_value = "Won’t you stay? Perhaps tomorrow."
        self.ask.return_value = "Maybe later."
        query = """What is the reply to "Won't you stay?" in the clip?"""
        result = analyze_video(self.store, clip, query, self.ask, self.speech, mode="audio")
        self.assertIn(self.speech.return_value, self.ask.call_args.args[1])
        self.assertNotIn(self.speech.return_value, result)
        self.assertTrue(result.endswith("Maybe later."))
        self.ask.return_value = "NOT_FOUND"
        with self.assertRaisesRegex(ToolFailure, "No finding"):
            analyze_video(self.store, clip, 'Who says "Perhaps tomorrow"?',
                          self.ask, self.speech, mode="audio")
        self.speech.assert_called_once()

    def test_playlists_and_malformed_media_are_rejected(self):
        """Disallow formats that refer to other files or fetch remote streams."""
        for data in (b"not a movie", b"#EXTM3U\n#EXT-X-TARGETDURATION:5\n#EXTINF:5,\nother.ts\n"):
            file = self.store.put("clip.mp4", data)
            with self.assertRaises(ValueError):
                analyze_video(self.store, file, "Scene?", self.ask, self.speech)
            with self.assertRaises(ValueError):
                analyze_audio(self.store, file, "Words?", self.ask, self.speech)
        self.ask.assert_not_called()
        self.speech.assert_not_called()
