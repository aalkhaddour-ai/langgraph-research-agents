"""Private per-run catalogs and ordered input roles using synthetic source data."""

import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from gaia_agent.memory import ArtifactReference, EvidenceStore, LoadResult, SourceLoader, prepare_inputs
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.contracts import ResearchStep
from gaia_agent.tools.toolbox import Toolbox


class AttachmentTests(unittest.TestCase):
    def setUp(self):
        self.store = EvidenceStore()
        self.a = self.store.put("a/data.csv", "id\none")
        self.b = self.store.put("b/data.csv", "id\ntwo")
        self.other = self.store.put("private.txt", "other task")

    def test_multiple_roles_for_one_artifact_keep_original_positions(self):
        refs = [self.b, ArtifactReference(self.a.id, "source", "Use row 1", required=True),
                dict(id=self.b.id, role="premise", authoritative=True)]
        store, inputs = prepare_inputs(self.store, attachments=refs)
        self.assertEqual([item["id"] for item in inputs], [self.b.id, self.a.id, self.b.id])
        self.assertEqual([row["position"] for row in store.inputs_by_id[self.b.id]], [0, 2])
        self.assertTrue(inputs[1]["required"])
        self.assertFalse(inputs[1]["authoritative"])
        self.assertTrue(inputs[2]["authoritative"])
        self.assertEqual(inputs[1]["instructions"], "Use row 1")
        self.assertEqual(store.list_artifacts(), [self.b, self.a])

    def test_no_implicit_authority_from_catalog_or_filename_collision(self):
        empty, inputs = prepare_inputs(self.store)
        self.assertFalse(inputs or empty.list_artifacts())
        for operation in (empty.get, empty.origin, empty.read, empty.acquire, empty.list_artifacts):
            with self.assertRaises(ValueError):
                operation(self.other.id)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            prepare_inputs(self.store, attachments=["data.csv"])
        _, inputs = prepare_inputs(self.store, filename="a/data.csv")
        self.assertEqual(inputs[0]["id"], self.a.id)

    def test_invalid_input_policies_are_rejected(self):
        with self.assertRaises(ValueError):
            prepare_inputs(self.store, file_id=self.a.id, attachments=[])
        with self.assertRaises(TypeError):
            prepare_inputs(self.store, attachments=self.a.id)
        with self.assertRaises(ValueError):
            ArtifactReference(self.a.id, required="False")

    def test_supplying_a_derivative_preserves_lineage_without_granting_parent_access(self):
        extract = self.store.save_derived(self.a.id, "extract", {}, "line.txt", b"one")
        store, inputs = prepare_inputs(self.store, file_id=extract.id)
        self.assertEqual(inputs[0]["parent_id"], self.a.id)
        self.assertEqual(store.source_kind(extract.id), "supplied")
        self.assertEqual(store.read(extract.id), b"one")
        self.assertEqual(store.origin(extract.id), extract)
        with self.assertRaises(ValueError):
            store.read(self.a.id)
        with self.assertRaises(ValueError):
            store.lookup_derived(self.a.id, "extract", {}, "line.txt")
        self.assertEqual(self.store.origin(extract.id), self.a)

    def test_later_resources_and_transformations_remain_private(self):
        one, _ = prepare_inputs(self.store, file_id=self.a.id)
        two, _ = prepare_inputs(self.store, file_id=self.a.id)
        url = "https://example.org/a"
        file = one.acquire(url, lambda: LoadResult(data=b"download"))
        child = one.save_derived(file.id, "split", {}, "result.txt", b"down")
        self.assertEqual(one.source_kind(file.id), "acquired")
        self.assertEqual(one.source_kind(child.id), "derived")
        for isolated in (two, self.store):
            self.assertIsNone(isolated.cached_source(url))
            with self.assertRaises(ValueError):
                isolated.get(child.id)

    def test_private_catalog_excludes_unselected_cached_derivations_and_sources(self):
        url = "https://example.org/news"
        self.store.acquire(url, lambda: LoadResult(data=b"private"))
        self.store.save_derived(self.a.id, "extract", {}, "line.txt", b"private")
        store, _ = prepare_inputs(self.store, attachments=[self.a.id])
        self.assertIsNone(store.lookup_derived(self.a.id, "extract", {}, "line.txt"))
        self.assertIsNone(store.cached_source(url))
        with patch("gaia_agent.tools.sources.fetch_url", return_value=(b"new", "file", "text/plain")):
            self.assertEqual(store.read(store.acquire(url).id), b"new")

    def test_revocation_blocks_direct_id_and_derived_access(self):
        loader = SourceLoader(name="fixture", supports=lambda source: source == "fixture:1",
                              load=lambda source, variant: LoadResult(data=b"OK"))
        self.store.loaders.register(loader)
        file = self.store.acquire("fixture:1")
        child = self.store.save_derived(file.id, "clean", {}, "file.txt", b"clean")
        store, _ = prepare_inputs(self.store, file_id=child.id)
        self.store.loaders.register(replace(loader, authorize=lambda source: False))
        for catalog in (self.store, store):
            self.assertNotIn(child, catalog.list_artifacts())
            with self.assertRaises(PermissionError):
                catalog.read(child.id)

    def test_tool_shorthand_only_matches_one_visible_input(self):
        request = ResearchStep(action="read_file", source="data.csv", text="", offset=0, video=None)
        for attachments, allowed in (([self.a], True), ([self.a, self.b], False)):
            store, _ = prepare_inputs(self.store, attachments=attachments)
            result = Toolbox(store, Mock(), False).run(request, WorkingMemory())
            self.assertEqual(result.failed, not allowed)
            if allowed:
                self.assertEqual(result.text, "id\none")
