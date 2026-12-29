"""Verify track selection against a temporary store and synthetic media responses."""

import tempfile
import unittest
from unittest.mock import call, patch

from gaia_agent.benchmark.integrity import SourceViolation
from gaia_agent.memory import EvidenceStore, LoadResult
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.tracks import acquire_tracks

WATCH = "https://www.youtube.com/watch?v=aBcDef_-123"
SHORT = "https://youtu.be/aBcDef_-123?t=12"
VISUAL = b"picture", "clip.webm", "video/webm"
AUDIO = b"sound", "clip.m4a", "audio/mp4"
COMBINED = b"together", "clip.mp4", "video/mp4"


class TrackTests(unittest.TestCase):
    def setUp(self):
        self.root = self.enterContext(tempfile.TemporaryDirectory())
        self.store = EvidenceStore(self.root)
        self.fetch = self.enterContext(patch("gaia_agent.tools.sources.fetch_youtube"))

    def test_existing_combined_recording_satisfies_every_mode(self):
        """A previous generic download already has both tracks, even under a short URL."""
        self.fetch.return_value = COMBINED
        original = self.store.acquire(SHORT)
        for mode in ("audio", "visual", "both"):
            self.assertEqual(acquire_tracks(self.store, WATCH, mode), (original, None))
        self.fetch.assert_called_once_with(WATCH, "both")

    def test_acquire_only_requested_tracks_and_reuse_pair(self):
        self.fetch.side_effect = [AUDIO, VISUAL]
        audio, extra = acquire_tracks(self.store, SHORT, "audio")
        self.assertIsNone(extra)
        visual, _ = acquire_tracks(self.store, WATCH, "visual")
        self.assertEqual((audio.name, audio.mime, audio.source), (*AUDIO[1:], WATCH))
        self.assertEqual((visual.name, visual.mime, visual.source), (*VISUAL[1:], WATCH))
        self.assertEqual(acquire_tracks(self.store, SHORT, "both"), (visual, audio))
        self.assertIsNone(self.store.cached_source(WATCH))
        self.assertEqual(self.fetch.call_args_list, [call(WATCH, "audio"), call(WATCH, "visual")])

    def test_split_recovery_survives_reopening(self):
        """Once both tracks are cached, do not repeat the unsuccessful combined request."""
        self.fetch.side_effect = [ToolFailure("format_unavailable", "No pair."), VISUAL, AUDIO]
        pair = acquire_tracks(self.store, WATCH, "both")
        self.assertEqual([self.store.read(item.id) for item in pair], [b"picture", b"sound"])
        self.assertEqual(acquire_tracks(EvidenceStore(self.root), SHORT, "both"), pair)
        self.assertEqual(self.fetch.call_args_list, [
            call(WATCH, "both"), call(WATCH, "visual"), call(WATCH, "audio"),
        ])

    def test_denial_never_triggers_a_different_request(self):
        self.fetch.side_effect = ToolFailure("access_denied", "Unavailable.")
        with self.assertRaises(ToolFailure) as error:
            acquire_tracks(self.store, WATCH, "both")
        self.assertEqual(error.exception.code, "access_denied")
        self.fetch.assert_called_once_with(WATCH, "both")

    @patch("gaia_agent.tools.sources.fetch_url", return_value=VISUAL)
    def test_unrelated_sources_and_ids_keep_the_standard_lookup(self, fetch):
        url = "https://example.org/clip?rev=3"
        clip = self.store.acquire(url)
        for source in (url, clip.id):
            self.assertEqual(acquire_tracks(self.store, source, "both"), (clip, None))
        fetch.assert_called_once_with(url)
        self.fetch.assert_not_called()

    def test_validate_sources_before_alias_or_file_reuse(self):
        """A rejected query must stay rejected even if the clean watch URL is cached."""
        self.store.acquire(WATCH, lambda: LoadResult(data=COMBINED[0], name=COMBINED[1], mime=COMBINED[2]))
        rejected = SHORT + "&q=benchmark+answers"
        with patch("gaia_agent.memory.loaders.check_source"), patch("gaia_agent.tools.tracks.youtube_url", return_value=None):
            old = self.store.acquire(rejected, lambda: LoadResult(data=b"old"))
        for source in (rejected, old.id):
            with self.assertRaises(SourceViolation):
                acquire_tracks(self.store, source, "visual")
        self.fetch.assert_not_called()
