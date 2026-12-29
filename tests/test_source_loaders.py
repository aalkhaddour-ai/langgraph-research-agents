"""Source authorization, versioned cache reuse and concurrency without external calls."""

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from gaia_agent.memory import EvidenceStore, LoaderRegistry, LoadResult, SourceLoader, local_files
from gaia_agent.tools.metadata import inspect_metadata
from gaia_agent.tools.storage import transform
from gaia_agent.tools.tracks import acquire_tracks


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.load = Mock(return_value=LoadResult(data=b"hello"))
        self.loader = SourceLoader(name="cloud", supports=lambda source: source.startswith("cloud:"),
                                   normalize=str.lower, load=self.load)
        self.registry = LoaderRegistry()
        self.registry.register(self.loader)
        self.store = EvidenceStore(loaders=self.registry)

    def test_keyword_only_data_and_type_validation(self):
        with self.assertRaises(TypeError):
            LoadResult(b"data")
        for value in (None, "text", 123):
            with self.assertRaises(TypeError):
                LoadResult(data=value)
        for legacy in (b"text", ("text", "title", "format")):
            with self.assertRaises(TypeError):
                self.store.acquire("cloud:record", lambda: legacy)

    def test_caller_metadata_and_fallback_names(self):
        item = self.store.acquire("cloud:record", name="first.txt", mime="text/custom")
        self.assertEqual((item.name, item.mime), ("first.txt", "text/custom"))
        unnamed = self.store.acquire("cloud:unknown")
        self.assertEqual((unnamed.name, unnamed.mime), ("download", "application/octet-stream"))

    def test_default_and_per_call_override(self):
        self.registry.default = replace(self.loader, name="default", supports=lambda source: source == "public")
        self.assertEqual(self.store.acquire("public").size, 5)
        item = self.store.acquire("public", lambda: LoadResult(data=b"xx", name="a.txt", mime="text/plain"),
                                  refresh=True, name="ignored")
        self.assertEqual((item.size, item.name, item.mime), (2, "a.txt", "text/plain"))
        with self.assertRaises(ValueError):
            self.store.acquire("file:///tmp/other")

    def test_override_authority_survives_ids_derivations_and_detached_inputs(self):
        access = Event()
        access.set()
        loader = SourceLoader(name="external", supports=lambda source: source.startswith("external:"),
                              authorize=lambda _: access.is_set(), normalize=str.lower, load=self.load)
        source = self.store.acquire("external:Report", loader)
        child = self.store.save_derived(source.id, "extract", {}, "header.txt", b"heading")
        detached = self.store.authorized([child.id])
        self.assertEqual(detached.read(child.id), b"heading")
        self.assertEqual(self.store.cached_source("external:report", loader=loader), source)
        with self.assertRaises(ValueError):
            self.store.acquire("external:unrelated")
        access.clear()
        for store, ref in ((self.store, source.id), (self.store, child.id), (detached, child.id)):
            with self.assertRaises(PermissionError):
                store.read(ref)
            with self.assertRaises(PermissionError):
                store.authorized([ref])
            self.assertNotIn(ref, [file.id for file in store.list_artifacts()])
        with self.assertRaises(PermissionError):
            self.store.cached_source("external:report", loader=loader)
        with self.assertRaises(PermissionError):
            self.store.lookup_derived(source.id, "extract", {}, "header.txt")
        self.load.assert_called_once()

    def test_reopened_catalog_requires_override_and_application_authorization(self):
        loader = replace(self.loader, name="special", version="2")
        item = self.store.acquire("cloud:document", loader)
        normal = self.store.acquire("cloud:document")
        self.assertNotEqual(item.id, normal.id)
        restored = EvidenceStore(self.store.root, loaders=LoaderRegistry(default=self.loader))
        with self.assertRaises(PermissionError):
            restored.get(item.id)
        self.assertEqual(restored.acquire("cloud:document", loader), item)
        self.assertEqual(restored.read(item.id), b"hello")
        self.registry.register(replace(self.loader, authorize=lambda _: False))
        with self.assertRaises(PermissionError):
            self.store.read(item.id)
        self.assertEqual(self.load.call_count, 2)

    def test_normalization_variants_refresh_and_version(self):
        first = self.store.acquire("cloud:Data", variant="a")
        self.assertEqual(self.store.cached_source("cloud:DATA", variant="a"), first)
        self.assertEqual(self.store.acquire("cloud:data", variant="a"), first)
        self.load.assert_called_once_with("cloud:data", "a")
        self.assertNotEqual(first, self.store.acquire("cloud:data", variant="b"))
        self.store.acquire("cloud:data", variant="a", refresh=True)
        self.registry.register(replace(self.loader, version="2"))
        self.assertIsNone(self.store.cached_source("cloud:data", variant="a"))
        self.store.acquire("cloud:data", variant="a")
        self.assertEqual(self.load.call_count, 4)

    def test_authorize_original_and_normalized_identity_before_cache(self):
        self.store.acquire("cloud:Access")
        for denied in ("cloud:Access", "cloud:access"):
            self.registry.register(replace(self.loader, authorize=lambda value: value != denied))
            for operation in (self.store.cached_source, self.store.acquire):
                with self.assertRaises(PermissionError):
                    operation("cloud:Access")
            with self.assertRaises(PermissionError):
                self.store.acquire("cloud:Access", lambda: LoadResult(data=b"new"))
        self.assertEqual(self.load.call_count, 1)

    def test_media_and_metadata_check_original_alias_authorization(self):
        url = "https://youtu.be/abcd1234567"
        self.registry.register(replace(self.loader, supports=lambda value: value == url,
                                       authorize=lambda source: False))
        with patch("gaia_agent.tools.sources.fetch_url") as fetch:
            with self.assertRaises(PermissionError):
                inspect_metadata(self.store, url)
            with self.assertRaises(PermissionError):
                acquire_tracks(self.store, url, "audio")
            fetch.assert_not_called()

    def test_explicit_local_alias_does_not_authorize_paths(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "example.csv"
        path.write_text("a,b")
        self.registry.register(local_files({"local:example": path}))
        item = self.store.acquire("local:example")
        self.assertEqual(self.store.read(item.id), b"a,b")
        self.assertEqual(item.source, "local:example")
        with self.assertRaises(ValueError):
            self.store.acquire(path.as_uri())

    def test_removed_local_alias_denies_cached_ids_and_detached_descendants(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "example.csv"
        path.write_text("a,b")
        self.registry.register(local_files({"local:example": path}))
        file = self.store.acquire("local:example")
        child = self.store.save_derived(file.id, "extract", {}, "header.txt", b"a")
        view = self.store.authorized([child.id])
        self.registry.register(local_files({}))
        for store in (self.store, view, EvidenceStore(self.store.root)):
            self.assertFalse(store.list_artifacts())
            with self.assertRaises(PermissionError):
                store.read(child.id)

    def test_media_projection_inherits_public_policy_when_opened_by_id(self):
        url = "https://www.youtube.com/watch?v=abcd1234567"
        result = self.store.acquire("youtube-metadata://abcd1234567", lambda: LoadResult(data=b"{}"))
        self.registry.register(replace(self.loader, supports=lambda source: source == url,
                                       authorize=lambda source: False))
        with self.assertRaises(PermissionError):
            self.store.read(result.id)
        self.assertNotIn(result, self.store.list_artifacts())

    def test_public_override_and_cache_probes_recheck_authorization(self):
        for url in ("http://127.0.0.1/x", "https://example.org:8080/", "http://localhost/"):
            with self.assertRaises(ValueError):
                self.store.cached_source(url)
        self.registry.default = None
        with self.assertRaises(PermissionError):
            self.store.acquire("https://example.org/", self.load)
        self.load.assert_not_called()

    def test_save_finished_result_and_check_each_transformation_input(self):
        source = self.store.put("scan", b"bytes")
        derived = self.store.save_derived(source.id, "ocr", {"lang": "en", "page": 2}, "text.txt", b"v1")
        key = dict(parent_id=source.id, operation="ocr", params={"page": 2, "lang": "en"}, name="text.txt")
        self.assertEqual(self.store.lookup_derived(**key), derived)
        self.assertEqual(self.store.origin(derived.id), source)
        for change in (dict(params={"page": 1}), dict(producer_version="2"), dict(mime="text/csv"),
                       dict(name="part.txt"), dict(operation="text")):
            self.assertIsNone(self.store.lookup_derived(**(key | change)))

    def test_interruption_does_not_leave_an_incomplete_entry(self):
        self.load.side_effect = [OSError("interrupted"), LoadResult(data=b"ok")]
        with self.assertRaises(OSError):
            self.store.acquire("cloud:doc")
        self.assertIsNone(self.store.cached_source("cloud:doc"))
        self.assertEqual(self.store.read(self.store.acquire("cloud:doc").id), b"ok")

    def test_concurrent_reuse_without_blocking_unrelated_reads_or_writes(self):
        parent = self.store.put("doc", b"data")
        for download in (True, False):
            started, release = Event(), Event()

            def process():
                started.set()
                if not release.wait(5):
                    raise AssertionError("unrelated operation blocked")
                return b"done"

            work = Mock(side_effect=process)

            def request():
                if download:
                    return self.store.acquire("cloud:item", lambda: LoadResult(data=work()))
                return transform(self.store, parent.id, "ocr", {}, "ocr.txt", work)

            with ThreadPoolExecutor(max_workers=3) as pool:
                a = pool.submit(request)
                self.assertTrue(started.wait(3))
                b = pool.submit(request)
                try:
                    other = pool.submit(self.store.put, "more", b"more").result(timeout=2)
                    self.assertEqual(self.store.read(other.id), b"more")
                finally:
                    release.set()
                self.assertEqual(a.result(), b.result())
                work.assert_called_once_with()
