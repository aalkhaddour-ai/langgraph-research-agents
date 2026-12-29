"""Exercise the CLI against synthetic recordings and an isolated evidence cache."""

import io
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import download_youtube as cli
from gaia_agent.memory import EvidenceStore
from gaia_agent.tools.failures import ToolFailure

VIDEO = "aBcDef_-123"
SHORT = f"https://youtu.be/{VIDEO}?t=5"
WATCH = f"https://www.youtube.com/watch?v={VIDEO}"


class DownloadTests(unittest.TestCase):
    def setUp(self):
        """Only the fake fetcher supplies bytes. Never read credentials or call a model."""
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.root / "exports"
        self.enterContext(patch.object(cli.config, "RESULTS_DIR", self.root))
        self.enterContext(patch.object(cli.config, "load_config", side_effect=AssertionError))
        self.out = self.enterContext(patch("sys.stdout", new_callable=io.StringIO))
        self.error = self.enterContext(patch("sys.stderr", new_callable=io.StringIO))
        self.fetch = self.enterContext(patch.object(cli.sources, "fetch_youtube"))
        self.fetch.return_value = (b"movie", "untrusted-title.mp4", "video/mp4")

    def invoke(self, *args):
        cli.main([*args, "-o", str(self.output)])

    def test_share_default_cache_and_leave_existing_export_alone(self):
        self.invoke(SHORT)
        store = EvidenceStore(self.root / "evidence")
        self.assertEqual(store.read(store.acquire(WATCH).id), b"movie")
        file = self.output / f"{VIDEO}.mp4"
        self.assertEqual(file.read_bytes(), b"movie")
        file.write_bytes(b"keep")
        self.invoke(WATCH, "-q", "720")
        self.assertEqual(file.read_bytes(), b"keep")
        self.assertIn("Skipped", self.out.getvalue())
        self.fetch.assert_called_once_with(WATCH, "both", quality=720)

    def test_nondefault_quality_uses_separate_exports_and_cache(self):
        for value, expected in (("360", 360), ("best", None)):
            self.invoke(SHORT, "--quality", value)
            self.fetch.assert_called_with(WATCH, "both", quality=expected)
            self.assertTrue((self.output / f"{VIDEO}.{value}.mp4").is_file())
        self.assertIsNone(EvidenceStore(self.root / "evidence").cached_source(WATCH))

    def test_audio_uses_cached_track_and_mp3(self):
        """An audio-only request should never require a video download or a second encode."""
        self.fetch.return_value = b"speech", "audio.m4a", "audio/mp4"
        with patch.object(cli, "_mp3", return_value=b"encoded") as encode:
            self.invoke(SHORT, "--audio")
            self.invoke(WATCH, "-a")
            encode.assert_called_once_with(b"speech")
        self.fetch.assert_called_once_with(WATCH, "audio")
        self.assertEqual((self.output / f"{VIDEO}.mp3").read_bytes(), b"encoded")

    def test_invalid_requests_stop_before_download(self):
        for args in (("file:///tmp/clip",), ("https://example.com/film",), (WATCH, "-q", "0"),
                     (WATCH, "--frames", "2", "1"), (WATCH, "--frames", "0", "1", "--audio"),
                     (WATCH, "--fps", "1"), (WATCH, "--frames", "0", "2", "--fps", "nan")):
            with self.subTest(args=args), self.assertRaises(SystemExit) as failure:
                self.invoke(*args)
            self.assertNotEqual(failure.exception.code, 0)
        self.fetch.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_safe_failure_does_not_echo_input(self):
        self.fetch.side_effect = ToolFailure("access_denied", "Playback is unavailable.")
        with self.assertRaises(SystemExit):
            self.invoke(SHORT + "&extra=secret")
        self.assertIn("access_denied", self.error.getvalue())
        self.assertNotIn("secret", self.error.getvalue())

    @unittest.skipUnless(all(shutil.which(x) for x in ("ffmpeg", "ffprobe", "prlimit")),
                         "Requires FFmpeg and prlimit.")
    def test_export_real_jpegs_and_mp3_from_one_cached_clip(self):
        """Generate one second of synthetic sound and video with known timestamps."""
        subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i", "testsrc2=s=64x48:r=5:d=1",
             "-f", "lavfi", "-i", "sine=440:duration=1", "-threads:v", "1", "-c:v", "mpeg4",
             "-c:a", "aac", "clip.mp4"],
            cwd=self.root, env={"PATH": cli.media.MEDIA_PATH}, check=True, timeout=15,
        )
        self.fetch.return_value = (self.root / "clip.mp4").read_bytes(), "clip.mp4", "video/mp4"
        self.invoke(SHORT, "--frames", "0.1", "0.8", "--fps", "5")
        names = sorted(file.name for file in self.output.glob("*.jpg"))
        self.assertEqual(names, [f"{VIDEO}.{t:.3f}s.jpg" for t in (0.2, 0.4, 0.6)])
        self.invoke(WATCH, "-a")
        self.fetch.assert_called_once()
        audio = cli.media.probe_media((self.output / f"{VIDEO}.mp3").read_bytes())
        self.assertTrue(audio["has_audio"])
        self.assertFalse(audio["has_video"])
