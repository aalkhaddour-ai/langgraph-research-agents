"""Cross-check the extra long-input measurement without changing the independent protocol."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tiktoken import registry

from evaluations import context_pressure as study


class VisibilityTests(unittest.TestCase):
    def test_interior_marker_can_survive_a_missing_line(self):
        record = {"text": "first\nREF-23\nlast", "marker": "REF-23"}
        measured = study.visibility("example", [record], [
            {"id": "e1", "text": "first\nREF-23", "files": ["source-0"], "text_truncated": True}])
        self.assertTrue(measured["complete"])
        self.assertFalse(measured["all_text"])
        self.assertEqual((measured["lines_visible"], measured["lines"]), (2, 3))

    def test_copies_have_distinct_attribution_and_superseded_text_is_detected(self):
        original = {"text": "Notice\nREF-21", "marker": "REF-21"}
        newer = {"text": "Update\nREF-33", "marker": "REF-33"}
        rows = [dict(id="e1", files=["source-0"], text=original["text"]),
                dict(id="e2", files=["source-1"], same_text_as="e1")]
        shared = study.visibility("duplicates", [original, original], rows)
        self.assertEqual((shared["visible"], shared["targets"], shared["attributed"]), (1, 1, 2))
        self.assertTrue(shared["all_text"])
        self.assertTrue(study.visibility("superseded", [original, newer], rows)["stale"])
        current = [dict(id="e2", files=["source-1"], text=newer["text"])]
        self.assertFalse(study.visibility("superseded", [original, newer], current)["stale"])

    def test_seal_applies_to_every_emitted_view(self):
        with TemporaryDirectory() as folder, patch.object(study, "SEEDS", (9,)), patch.object(
                study, "DESIGNS", {"short": (80, 120)}), patch.dict(registry.ENCODINGS, {}, clear=True):
            path = Path(folder) / "trial"
            study.record(path, "50k")
            results = study.score(path)
            self.assertEqual(len(results["scores"]), 4)
            self.assertTrue(all(row["all_text"] for row in results["scores"]))
            payload = next(path.glob("*.json.gz"))
            payload.write_bytes(payload.read_bytes() + b"\0")
            with self.assertRaisesRegex(ValueError, "damaged output"):
                study.score(path)
