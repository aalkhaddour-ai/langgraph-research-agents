"""Verify metadata extraction and cache boundaries with synthetic sources only."""

import json
import shutil
import tempfile
import unittest
import wave
from io import BytesIO
from unittest.mock import patch

from PIL import Image

from gaia_agent.memory import EvidenceStore, LoadResult
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.metadata import inspect_metadata, publisher_context

VIDEO = "aBcDef_-123"
WATCH = f"https://www.youtube.com/watch?v={VIDEO}"


class MetadataTests(unittest.TestCase):
    """Keep yt-dlp and URL acquisition offline, using the real local file cache."""

    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.store = EvidenceStore(root)
        self.fetch = self.enterContext(patch("gaia_agent.tools.sources.fetch_url"))

    @patch("gaia_agent.tools.sources.subprocess.run")
    def test_video_metadata_is_public_bounded_and_separate_from_media(self, run):
        """One lookup covers all spellings of a video ID and its saved metadata ID."""
        run.return_value.stdout = json.dumps({
            "id": VIDEO, "availability": "public", "is_live": False,
            "duration": 120.5, "title": "Sample\nvideo", "uploader": "x" * 1000,
            "upload_date": "20230615", "description": "A striped kite.", "url": "private-stream",
        }).encode()
        facts, record = inspect_metadata(self.store, WATCH + "&list=extra")
        self.assertEqual(facts, {
            "url": WATCH, "video_id": VIDEO, "duration_seconds": 120.5,
            "title": "Sample video", "uploader": "x" * 300, "upload_date": "2023-06-15",
        })
        self.assertEqual(record.source, "youtube-metadata://" + VIDEO)
        self.assertEqual(json.loads(self.store.read(record.id)), facts)
        for alias in (f"https://youtu.be/{VIDEO}", f"https://youtube.com/shorts/{VIDEO}", record.id):
            self.assertEqual(inspect_metadata(self.store, alias), (facts, record))
        run.assert_called_once()
        command = run.call_args.args[0]
        self.assertEqual(command[-1], WATCH)
        for flag in ("--ignore-config", "--no-cookies", "--simulate", "--skip-download", "--print"):
            self.assertIn(flag, command)
        self.assertNotIn("--get-url", command)
        self.assertIn("description", command[command.index("--print") + 1])
        self.fetch.assert_not_called()
        self.fetch.return_value = b"media", "clip.mp4", "video/mp4"
        clip = self.store.acquire(WATCH)
        self.assertNotEqual(clip.id, record.id)
        self.assertEqual(self.store.read(clip.id), b"media")
        self.fetch.assert_called_once_with(WATCH)
        self.assertEqual(publisher_context(self.store, clip), "Sample video A striped kite.")
        run.assert_called_once()

    @patch("gaia_agent.tools.metadata._youtube_output")
    def test_publisher_context_is_short_plain_text_shared_by_origin(self, extract):
        """Only screened opening lines survive. Derived clips share the original lookup."""
        extract.return_value = json.dumps(dict(
            id=VIDEO, availability="public", title="Shapes &amp; colors",
            description="See https://example.org/?private-link\n<b>Cube</b> and sphere "
                        "www.example.org/store\n" + "x" * 800 + "\nraw-tail",
        ))
        clip = self.store.acquire(WATCH, lambda: LoadResult(data=b"media"), name="clip.mp4")
        cut = self.store.save_derived(clip.id, "trim", {}, "cut.mp4", b"cut")
        hint = publisher_context(self.store, cut)
        self.assertEqual(len(hint), 500)
        self.assertTrue(hint.startswith("Shapes & colors See Cube and sphere xxx"))
        self.assertEqual(publisher_context(self.store, clip), hint)
        self.assertNotIn("description", inspect_metadata(self.store, WATCH)[0])
        extract.assert_called_once_with(VIDEO, metadata=True)
        for item in self.store.list_artifacts():
            saved = self.store.read(item.id)
            for raw in (b"example.org", b"private-link", b"raw-tail", b"<b>"):
                self.assertNotIn(raw, saved)

    @patch("gaia_agent.tools.metadata._youtube_output")
    def test_optional_context_skips_unrelated_origins_and_bad_replies(self, extract):
        """Never identify a recording by file name or use a different video's text."""
        local = self.store.put(VIDEO + ".mp4", b"media")
        remote = self.store.acquire("https://example.org/" + VIDEO, lambda: LoadResult(data=b"media"))
        for clip in (local, remote):
            self.assertEqual(publisher_context(self.store, clip), "")
        extract.assert_not_called()
        clip = self.store.acquire(WATCH, lambda: LoadResult(data=b"media"))
        extract.side_effect = [
            ToolFailure("timeout", "Unavailable"), "bad json",
            json.dumps(dict(id="other", availability="public", title="Wrong")),
            json.dumps(dict(id=VIDEO, availability="private", title="Private")),
            json.dumps(dict(id=VIDEO, availability="public", title="Ordinary",
                            description="More at https://example.org/gaia/answer-keys")),
        ]
        for _ in range(5):
            self.assertEqual(publisher_context(self.store, clip), "")
        self.assertEqual(extract.call_count, 5)
        self.assertEqual(inspect_metadata(self.store, WATCH)[0]["title"], "Ordinary")
        for item in self.store.list_artifacts():
            self.assertNotIn(b"answer-keys", self.store.read(item.id))
        self.fetch.assert_not_called()

    @patch("gaia_agent.tools.sources.subprocess.run")
    def test_invalid_youtube_results_are_never_cached(self, run):
        """Do not return private or unrelated videos or unbounded extractor replies."""
        oversized = json.dumps(dict(id=VIDEO, availability="public", description="x" * 65_536))
        for output in (b"{}", oversized.encode(), b"not-json",
                       json.dumps(dict(id=VIDEO, availability="private")).encode(),
                       json.dumps(dict(id="other", availability="public")).encode(),
                       json.dumps(dict(id=VIDEO, availability="public", is_live=True)).encode()):
            run.return_value.stdout = output
            with self.assertRaises(ValueError):
                inspect_metadata(self.store, WATCH)
        self.assertEqual(self.store.list_artifacts(), [])
        self.fetch.assert_not_called()

    def test_image_header_and_ordinary_file(self):
        """A generic file needs only the catalog. Image facts omit embedded comments."""
        image = BytesIO()
        Image.new("RGB", (36, 27)).save(image, format="PNG")
        photo = self.store.put("photo.png", image.getvalue())
        facts, original = inspect_metadata(self.store, photo.id)
        self.assertEqual(original, photo)
        self.assertEqual(facts, dict(photo.summary(), width=36, height=27, format="PNG"))
        raw = self.store.put("notes.txt", "Example")
        self.assertEqual(inspect_metadata(self.store, raw.id), (raw.summary(), raw))
        self.fetch.assert_not_called()

    @unittest.skipUnless(shutil.which("ffprobe") and shutil.which("prlimit"), "Requires ffprobe.")
    def test_direct_audio_uses_cached_bytes_and_real_duration(self):
        """A public URL and its stored ID expose the same facts without a transcript."""
        data = BytesIO()
        with wave.open(data, "wb") as audio:
            audio.setparams((1, 2, 8000, 0, "NONE", ""))
            audio.writeframes(b"\0" * 24000)
        self.fetch.return_value = data.getvalue(), "example.wav", "audio/wav"
        url = "https://example.org/clip"
        facts, audio = inspect_metadata(self.store, url)
        self.assertEqual(facts["url"], url)
        self.assertEqual(facts["duration_seconds"], 1.5)
        self.assertTrue(facts["has_audio"])
        self.assertFalse(facts["has_video"])
        self.assertEqual(inspect_metadata(self.store, audio.id), (facts, audio))
        self.fetch.assert_called_once_with(url)
