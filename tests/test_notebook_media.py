"""Repeat notebook inputs without repeating a previous investigation."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from gaia_agent.benchmark.course import Task
from gaia_agent.benchmark.notebook_media import media_loaders
from gaia_agent.memory import EvidenceStore, LoadResult
from gaia_agent.memory.authority import CallerURLDenied, restrict_urls
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.tracks import acquire_tracks


class NotebookMediaTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory())) / "originals"
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.source = "https://example.org/street.jpg"
        self.task = Task("crossing", f"Inspect the sign in {self.source}")
        self.fetch = self.enterContext(patch("gaia_agent.tools.sources.fetch_url"))
        self.fetch.return_value = b"street", "street.jpg", "image/jpeg"

    def new_run(self, task=None):
        store = EvidenceStore(loaders=media_loaders(task or self.task, self.directory))
        return store.authorized([])

    def test_only_the_requested_original_crosses_kernel_and_attempt_boundaries(self):
        first = self.new_run()
        photo = first.acquire(self.source)
        first.save_derived(photo.id, "crop", {}, "detail.jpg", b"cropped")
        first.save_result("A model's earlier interpretation")
        second = self.new_run()
        self.assertEqual(second.list_artifacts(), [])
        copy = second.acquire(self.source)
        self.assertEqual(copy, photo)
        self.assertEqual(second.read(copy.id), b"street")
        self.assertEqual(second.list_artifacts(), [photo])
        self.assertEqual(second.source_kind(copy.id), "acquired")
        self.fetch.assert_called_once_with(self.source)
        self.assertIn("downloaded and saved", self.output.getvalue())
        self.assertIn("local copy", self.output.getvalue())
        self.assertIn(photo.retrieved_at, self.output.getvalue())

    def test_default_and_changed_questions_and_unmentioned_sources_stay_live(self):
        self.new_run().acquire(self.source)
        EvidenceStore().acquire(self.source)
        self.new_run(Task(self.task.task_id, self.task.question + " at night")).acquire(self.source)
        for _ in range(2):
            self.new_run().acquire("https://example.org/discovered.jpg")
        self.assertEqual(self.fetch.call_count, 5)

    def test_explicit_source_exclusions_prevent_any_access(self):
        forbidden = Task("crossing", "Do not open " + self.source)
        with self.assertRaises(CallerURLDenied):
            self.new_run(forbidden).acquire(self.source)
        self.fetch.assert_not_called()
        self.assertFalse(self.directory.exists())

    def test_original_time_is_preserved_in_receipts_and_invalid_dates_are_rejected(self):
        receipts = []
        for _ in range(2):
            store = EvidenceStore(loaders=media_loaders(self.task, self.directory, receipts=receipts))
            photo = store.acquire(self.source)
        self.assertEqual([r["reused"] for r in receipts], [False, True])
        self.assertEqual({r["retrieved_at"] for r in receipts}, {photo.retrieved_at})
        self.assertEqual({r["digest"] for r in receipts}, {photo.digest})
        self.assertNotIn(self.task.question, str(receipts))
        for value in ("not a timestamp", "2024-06-08T15:00:00", 19):
            with self.assertRaises(ValueError):
                LoadResult(data=b"example", retrieved_at=value)

    def test_mutable_pages_and_failures_are_never_saved(self):
        self.fetch.side_effect = [ToolFailure("access_denied", "Source refused."), (b"old", "a", "text/html"),
                                  (b"new", "a", "text/html")]
        with self.assertRaises(ToolFailure):
            self.new_run().acquire(self.source)
        for expected in [b"old", b"new"]:
            store = self.new_run()
            self.assertEqual(store.read(store.acquire(self.source).id), expected)
        self.assertEqual(self.fetch.call_count, 3)

    def test_corruption_requires_reacquisition_and_caller_exclusions_still_apply(self):
        photo = self.new_run().acquire(self.source)
        (self.directory / "files" / photo.digest).write_bytes(b"damaged")
        self.fetch.return_value = b"recovered", "street.jpg", "image/jpeg"
        second = self.new_run()
        recovered = second.acquire(self.source)
        self.assertEqual(second.read(recovered.id), b"recovered")
        self.assertNotEqual(photo.digest, recovered.digest)
        with restrict_urls(frozenset([self.source])):
            with self.assertRaises(CallerURLDenied):
                self.new_run().acquire(self.source)
            with self.assertRaises(CallerURLDenied):
                second.read(recovered.id)
        self.assertEqual(self.fetch.call_count, 2)

    @patch("gaia_agent.tools.sources.fetch_youtube")
    def test_recording_tracks_are_distinct_and_normalized_before_lookup(self, fetch):
        share = "https://youtu.be/AbC123-xyz0"
        canonical = "https://www.youtube.com/watch?v=AbC123-xyz0"
        task = Task("crossing", "Inspect " + share)
        fetch.side_effect = [(b"pictures", "track.mp4", "video/mp4"), (b"speech", "audio.webm", "audio/webm")]
        video, _ = acquire_tracks(self.new_run(task), share, "visual")
        audio, _ = acquire_tracks(self.new_run(task), canonical, "audio")
        self.assertNotEqual(video.id, audio.id)
        self.assertEqual(acquire_tracks(self.new_run(task), canonical, "visual")[0], video)
        self.assertEqual(acquire_tracks(self.new_run(task), share, "audio")[0], audio)
        self.assertEqual(fetch.call_count, 2)
