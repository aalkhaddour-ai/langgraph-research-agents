"""Exercise artifact storage, retrieval and observation recall with synthetic data."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, call, patch

from gaia_agent.memory import EvidenceStore, LoadResult
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.storage import store_tools, transform


class EvidenceStoreTests(unittest.TestCase):
    """Keep the catalog, raw bytes and derived files in a temporary directory."""

    def setUp(self):
        self.root = self.enterContext(tempfile.TemporaryDirectory())
        self.store = EvidenceStore(self.root)
        self.tools = store_tools(self.store)

    def test_round_trip_after_reopening(self):
        """Arbitrary files survive a restart and text is stored in UTF-8."""
        cases = [
            ("unknown", bytes(range(256)), "application/octet-stream"),
            ("script.py", b"raise AssertionError('Do not execute')", "text/x-python"),
            ("note.txt", "Café", "text/plain"),
            ("image.png", b"\x89PNG\r\n\x1a\n", "image/png"),
        ]
        for name, value, mime in cases:
            with self.subTest(name=name):
                artifact = self.store.put(name, value)
                reopened = EvidenceStore(self.root)
                self.assertEqual(reopened.get(artifact.id), artifact)
                self.assertEqual(artifact.mime, mime)
                expected = value.encode() if isinstance(value, str) else value
                self.assertEqual(reopened.read(artifact.id), expected)
                self.assertEqual(artifact.size, len(expected))

    @patch("gaia_agent.tools.sources.fetch_url")
    def test_only_catalog_ids_and_public_urls_are_accepted(self, fetch):
        """A label, host file path or other investigation's ID cannot retrieve bytes."""
        artifact = self.store.put("notes.txt", "Hi")
        for value in ("notes.txt", "../notes.txt", "file:///notes.txt", "file_missing"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.tools["acquire_resource"].invoke({"source": value})
            with self.assertRaises(ValueError):
                self.tools["read_file"].invoke({"file_id": value})
        with self.assertRaises(ValueError):
            self.store.put("../outside", b"data")
        with tempfile.TemporaryDirectory() as other, self.assertRaises(ValueError):
            EvidenceStore(other).read(artifact.id)
        fetch.assert_not_called()

    @patch("gaia_agent.tools.sources.fetch_url")
    def test_downloads_are_cached_by_source_and_version(self, fetch):
        """Fragments share a download. Revision parameters and refresh request new bytes."""
        url = "https://example.org/page?rev=1"
        other = "https://example.org/page?rev=2"
        fetch.side_effect = [(v, "page.txt", "text/plain") for v in (b"one", b"two", b"new")]
        first = json.loads(self.tools["acquire_resource"].invoke({"source": url + "#a"}))
        store = EvidenceStore(self.root)
        self.assertEqual(store.acquire(url + "#b").id, first["id"])
        self.assertEqual(store.acquire(first["id"]).summary(), first)
        self.assertEqual(store.read(store.acquire(other).id), b"two")
        updated = store.acquire(url, refresh=True)
        self.assertEqual(store.acquire(url), updated)
        self.assertEqual(store.read(updated.id), b"new")
        self.assertEqual(store.read(first["id"]), b"one")
        self.assertEqual(fetch.call_args_list, [call(url), call(other), call(url)])

    def test_refresh_repairs_corrupt_bytes(self):
        """A fresh copy of the same original must restore the existing file ID."""
        loader = Mock(return_value=LoadResult(data=b"original"))
        artifact = self.store.acquire("demo", loader)
        blob = Path(self.root) / "files" / artifact.digest
        blob.write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            self.store.read(artifact.id)
        repaired = self.store.acquire("demo", loader, refresh=True)
        self.assertEqual(repaired.id, artifact.id)
        self.assertEqual(self.store.read(artifact.id), b"original")
        self.assertEqual(loader.call_count, 2)

    @patch("gaia_agent.memory.store.datetime")
    def test_only_real_retrievals_update_the_timestamp(self, clock):
        """A cache hit retains the original date. A refresh can confirm the same bytes."""
        first = datetime(2025, 1, 1, tzinfo=timezone.utc)
        later = datetime(2025, 1, 2, tzinfo=timezone.utc)
        clock.now.side_effect = [first, later]
        load = Mock(return_value=LoadResult(data=b"same"))
        original = self.store.acquire("demo", load)
        self.assertEqual(original.summary()["retrieved_at"], first.isoformat())
        self.assertEqual(EvidenceStore(self.root).acquire("demo", load), original)
        fresh = self.store.acquire("demo", load, refresh=True)
        self.assertEqual(fresh.id, original.id)
        self.assertEqual(fresh.retrieved_at, later.isoformat())
        self.assertEqual(EvidenceStore(self.root).list_artifacts(), [fresh])
        self.assertEqual(clock.now.call_args_list, [call(timezone.utc), call(timezone.utc)])
        self.assertEqual(load.call_count, 2)

    def test_legacy_catalog_keeps_undated_cache_entries(self):
        """Simulate the previous SQLite schema in this test's temporary catalog."""
        original = self.store.acquire("demo", lambda: LoadResult(data=b"old"))
        with closing(sqlite3.connect(Path(self.root) / "index.sqlite3")) as db, db:
            db.execute("ALTER TABLE files DROP COLUMN retrieved_at")
        reopened = EvidenceStore(self.root)
        old = reopened.acquire("demo", Mock(side_effect=AssertionError("cache miss")))
        self.assertEqual(old.id, original.id)
        self.assertEqual(reopened.read(old.id), b"old")
        self.assertIsNone(old.retrieved_at)
        self.assertNotIn("retrieved_at", old.summary())
        self.assertEqual(reopened.acquire("demo", lambda: LoadResult(data=b"old"), refresh=True).id, old.id)

    def test_origin_resolves_multiple_steps_and_rejects_cycles(self):
        """Only the acquired source has a retrieval time, even after reopening."""
        item = self.store.put("notes", "imported")
        self.assertEqual(self.store.origin(item.id), item)
        self.assertNotIn("retrieved_at", item.summary())
        source = self.store.acquire("demo", lambda: LoadResult(data=b"data"))
        frame = self.store.save_derived(source.id, "frame", {}, "frame.png", b"frame")
        crop = self.store.save_derived(frame.id, "crop", {}, "crop.png", b"crop")
        self.assertIsNone(crop.retrieved_at)
        self.assertEqual(EvidenceStore(self.root).origin(crop.id), source)
        with closing(sqlite3.connect(Path(self.root) / "index.sqlite3")) as db, db:
            db.execute("UPDATE files SET parent_id = ? WHERE id = ?", (crop.id, frame.id))
        with self.assertRaisesRegex(ValueError, "Cycle"):
            self.store.origin(crop.id)

    def test_transform_cache_and_provenance(self):
        """Reuse only matching parent, operation and settings across sessions."""
        a = self.store.put("video", b"first version")
        b = self.store.put("video", b"second version")
        make = Mock(return_value=b"frame")
        params = {"time": 3, "width": 80}
        frame = transform(self.store, a.id, "frame", params, "out.png", make)
        store = EvidenceStore(self.root)
        same = transform(store, a.id, "frame", {"width": 80, "time": 3}, "out.png", make)
        self.assertEqual(frame, same)
        make.assert_called_once_with()
        later = transform(store, a.id, "frame", {"time": 4, "width": 80}, "out.png", make)
        transform(store, b.id, "frame", params, "out.png", make)
        other = transform(store, a.id, "crop", params, "out.png", make)
        self.assertEqual(make.call_count, 4)
        rows = json.loads(self.tools["list_artifacts"].invoke({"parent_id": a.id}))
        self.assertEqual({row["id"] for row in rows}, {frame.id, later.id, other.id})
        details = json.loads(self.tools["inspect_file"].invoke({"file_id": frame.id}))
        self.assertEqual(details["parent_id"], a.id)
        self.assertEqual(details["operation"], "frame")
        self.assertEqual(json.loads(details["parameters"]), params)

    def test_text_and_binary_previews(self):
        """Preview a bounded byte range as readable text or reversible hex."""
        read = self.tools["read_file"].invoke
        text = self.store.put("note", "a" * 2048 + "Café")
        self.assertEqual(read({"file_id": text.id}), "a" * 2048)
        self.assertEqual(read({"file_id": text.id, "offset": 2048}), "Café")
        with self.assertRaises(ValueError):
            read({"file_id": text.id, "offset": -1})
        for data in (b"\x00ABC", b"\xff"):
            raw = self.store.put("binary", data)
            self.assertEqual(read({"file_id": raw.id}), "hex: " + data.hex())


class WorkingMemoryTests(unittest.TestCase):
    """Bound context while retaining references to original findings."""

    def test_inline_and_raw_result_recall(self):
        """Long text uses the authorized catalog and remains exact across projections."""
        memory = WorkingMemory()
        short = memory.add("lookup", "Lisbon")
        self.assertIsNone(short.raw_result_id)
        self.assertEqual(memory.excerpt(short.id), "Lisbon")
        text = "é" * 15000 + "the end"
        long = memory.add("reader", text, files=["file_demo"])
        self.assertEqual(memory.store.read(long.raw_result_id), text.encode())
        self.assertEqual(memory.excerpt(long.id, 15000, 7), "the end")
        self.assertTrue(memory.context.rows("planner", token_budget=8000)[-1]["partial"])
        self.assertEqual(memory.context.rows("planner")[-1]["text"], text)
        self.assertEqual(memory.get_observation(long.id).text, text)
        with self.assertRaises(ValueError):
            memory.excerpt(long.id, len(text) + 1)
        with self.assertRaises(ValueError):
            memory.excerpt(long.id, length=-1)

    def test_bounded_context_keeps_originals_and_reports_omissions(self):
        memory = WorkingMemory()
        for number in range(5):
            memory.add("reader", str(number) * 90)
        memory.add("reader", "failed lookup", failed=True)
        page = memory.context.page("answer_evaluator", token_budget=700)
        self.assertTrue(page.omitted_ids)
        self.assertLessEqual(page.tokens_used, page.token_budget)
        self.assertEqual(page.rows[-1]["text"], "4" * 90)
        self.assertEqual(memory.excerpt("e1"), "0" * 90)
        with self.assertRaises(ValueError):
            WorkingMemory().get("e1")
