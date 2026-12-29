"""Check cross-frame identity assignment without decoding media or calling a model."""

import unittest
from unittest.mock import Mock

from pydantic import ValidationError

from gaia_agent.models import Models
from gaia_agent.tools.contracts import IdentityCatalog, VisualClasses, VisualGuide, identity_schema
from gaia_agent.tools.frame_identity import identify_frames, original_rows


def frame(t, *visible, uncertain=()):
    return dict(frame_id=f"clip@{t}", seconds=t, note=f"View {t}",
                labels=list(visible), uncertain=list(uncertain))


def reply(*groups):
    return VisualClasses(groups=[dict(refs=ids, label=name, status=status, basis="markings")
                                 for ids, name, status in groups])


class FrameIdentityTests(unittest.TestCase):
    def setUp(self):
        self.models = Mock()
        self.models.available.return_value = True

    def identify(self, rows, guide=()):
        brief = dict(unit="tile color", grouping="per hue", aggregate="largest number")
        return identify_frames(self.models, brief, rows, guide=guide)

    def test_candidate_names_must_come_from_the_source_and_need_visual_support(self):
        suggestions = VisualGuide(candidates=[
            dict(mention="indigo", label="blue", markers="deep blue surface"),
            dict(mention="emerald", label="green", markers="green surface"),
        ])
        self.models.structured.return_value = suggestions
        guide = Models.frame_guide(self.models, "tile color", "An indigo mosaic")
        self.assertEqual([c["label"] for c in guide], ["blue"])
        self.models.identify_frames.return_value = reply(
            ([1], "blue", "uncertain"), ([2], "other", "uncertain"))
        raw = [frame(1, "dark"), frame(2, "dark", "glint")]
        rows, proof = self.identify(raw, guide=guide)
        self.assertEqual(proof["guide"], guide)
        self.assertEqual([r["labels"] for r in rows], [[], []])
        self.assertEqual(rows[1]["uncertain"], ["blue", "other"])
        self.assertEqual(proof["checks"], [])

    def test_large_catalog_requires_an_assignment_for_every_descriptor(self):
        refs = range(1, 201)
        schema = identity_schema(refs, ["blue", "gold"])
        assignments = {f"d{i}": "blue" for i in refs}
        self.assertEqual(schema(**assignments).model_dump()["d200"], "blue")
        with self.assertRaises(ValidationError):
            schema(**dict(assignments, d47="invented"))
        del assignments["d47"]
        with self.assertRaises(ValidationError):
            schema(**assignments)

    def test_repeated_names_retain_all_cues_without_silently_overriding_conflicts(self):
        catalog = IdentityCatalog(groups=[
            dict(label="blue", status="confirmed", basis="sky"),
            dict(label="red", status="confirmed", basis="scarlet"),
            dict(label="blue ", status="confirmed", basis="navy"),
            dict(label="red", status="excluded", basis="possible reflection"),
        ])
        blue, red = catalog.unique()
        self.assertEqual((blue.status, blue.basis), ("confirmed", "sky navy"))
        self.assertEqual((red.status, red.basis), ("uncertain", "scarlet possible reflection"))
        self.assertEqual(catalog.groups[1].status, "confirmed")

    def test_scoped_identities_preserve_occurrences_visibility_and_original_evidence(self):
        raw = [frame(1, "scarlet", "scarlet", "navy", "glint", uncertain=["crimson"]),
               frame(2, "crimson", "blur"), frame(3)]
        self.models.identify_frames.return_value = reply(
            ([2], "blue", "confirmed"), ([1, 4], "red", "confirmed"),
            ([3], "reflection", "excluded"), ([5], "green", "uncertain"))
        rows, proof = self.identify(raw)
        self.assertEqual([r["labels"] for r in rows], [["red", "red", "blue"], ["red"], []])
        self.assertEqual([r["uncertain"] for r in rows], [["red"], ["green"], []])
        # A recheck must see the original features, including excluded observations.
        self.assertEqual(list(original_rows(dict(frames=rows, identification=proof))), raw)
        self.assertEqual(list(original_rows(dict(frames=raw))), raw)

    def test_empty_images_need_no_identifier_and_keep_their_timestamps(self):
        raw = [frame(1), frame(2)]
        rows, proof = self.identify(raw)
        self.assertEqual(list(original_rows(dict(frames=rows, identification=proof))), raw)
        self.models.identify_frames.assert_not_called()
        self.models.check_frames.assert_not_called()

    def test_all_descriptors_go_to_alignment_without_an_extra_inspection(self):
        raw = [frame(1, "dull"), frame(2, "dull", "scarlet"), frame(3, uncertain=["dull"])]
        self.models.identify_frames.return_value = reply(
            ([1], "grey", "confirmed"), ([2], "red", "confirmed"))
        rows, proof = self.identify(raw)
        query, catalog = self.models.identify_frames.call_args.args
        self.assertEqual(catalog["descriptors"], {1: "dull", 2: "scarlet"})
        self.assertEqual(rows[2]["uncertain"], ["grey"])
        self.models.check_frames.assert_not_called()
        self.assertNotIn("detail_images", proof)

    def test_invalid_assignments_never_reach_python(self):
        for ids in ([1], [1, 1, 2], [1, 3]):
            with self.subTest(ids=ids):
                self.models.identify_frames.reset_mock()
                self.models.identify_frames.return_value = reply((ids, "red", "confirmed"))
                rows, proof = self.identify([frame(0, "red", "blue")])
                self.assertEqual(rows, [])
                self.assertEqual(proof["error"], "invalid_identity_map")
                self.assertEqual(self.models.identify_frames.call_count, 1)

    def test_budget_protects_compilation_and_review(self):
        self.models.available.return_value = False
        rows, proof = self.identify([frame(1, "navy")])
        self.assertEqual(rows, [])
        self.assertEqual(proof["error"], "identity_budget")
        self.models.identify_frames.assert_not_called()

    def test_example_references_span_the_recording_including_rare_appearances(self):
        raw = [frame(t, "navy") for t in range(40)]
        raw[18] = frame(18, "navy", "crimson")
        self.models.identify_frames.return_value = reply(
            ([1], "blue", "confirmed"), ([2], "red", "confirmed"))
        rows, proof = self.identify(raw)
        times = proof["examples"]
        self.assertEqual(len(rows), len(raw))
        self.assertLess(len(times), len(rows))
        self.assertTrue({0, 18, 39}.issubset(times))
        self.assertEqual(len(self.models.identify_frames.call_args.args), 2)
