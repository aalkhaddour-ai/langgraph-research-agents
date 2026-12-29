"""Exercise the full scoring order with fake attempts and no network or credentials."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from scripts import score_course_experiment as experiment
from scripts.prepare_course_experiment import prepare
from scripts.prepare_gaia import digest


class CourseExperimentTests(unittest.TestCase):
    def test_setup_pins_only_original_inputs_and_code(self):
        source, root = self.root / "mini", self.root / "fresh"
        (source / "speech").mkdir()
        (source / "inputs/extra").write_text("private")
        prepare(root, source, "1234")
        self.assertEqual(json.loads((root / "experiment.json").read_text())["commit"], "1234")
        for slug in self.models:
            self.assertEqual(experiment.read_inputs(root / slug), experiment.read_inputs(source))
            self.assertFalse((root / slug / "attempts").exists())
            self.assertFalse((root / slug / "inputs/extra").exists())
        for line in (root / "source.sha256").read_text().splitlines():
            saved, name = line.split("  ", 1)
            self.assertEqual(saved, digest((root / name).read_bytes()))
        with self.assertRaises(ValueError):
            prepare(root, source, "5678")
        self.get.assert_not_called()

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.get = self.enterContext(patch.object(httpx, "get"))
        self.models = {"luna": "gpt-5.6-luna", "mini": "gpt-5.4-mini"}
        self.questions = [{"task_id": str(i), "question": f"Test {i}?"} for i in range(20)]
        self.questions[0]["file_name"] = "note.txt"
        (self.root / "experiment.json").write_text(json.dumps({"models": self.models}))
        for slug, model in self.models.items():
            folder = self.root / slug
            (folder / "inputs").mkdir(parents=True)
            (folder / "inputs/questions.json").write_text(json.dumps(self.questions))
            (folder / "inputs/note.txt").write_text("Identical bytes")
            _, hashes = experiment.read_inputs(folder)
            (folder / "input-checksums.json").write_text(json.dumps(hashes))
            for agent, mode in experiment.CONFIGS:
                lane = f"gpt-{agent}-{mode}"
                for part in ("attempts", "traces"):
                    (folder / part / lane).mkdir(parents=True)
                for i in range(20):
                    outage = i == 2
                    row = dict.fromkeys(experiment.score_trials.COUNTS, 0)
                    row.update(index=i, task_id=str(i), backend="gpt", model=model, vision_model=model,
                               agent=agent, mode=mode, cache_cleared=True, tools={}, tool_errors={},
                               reported_usd=0, full_input_usd=0, estimated_usd=0, reasoning_tokens=0,
                               seconds=1, verified=False, error="ToolUnavailable" if outage else "",
                               answer="" if outage else "miss" if i == 1 else " ÉCOLE ")
                    (folder / "attempts" / lane / f"{i:02}.json").write_text(json.dumps(row))
                    (folder / "traces" / lane / f"{i:02}.json").write_text('[{"kind":"llm"}]')

    def test_seal_before_one_download_then_rescore_offline(self):
        def respond(*args, **kwargs):
            for slug in self.models:
                for file in ("predictions.sha256", "traces.sha256"):
                    self.assertEqual(len((self.root / slug / file).read_text().splitlines()), 80)
            rows = [{"task_id": q["task_id"], "Question": q["question"], "Final answer": "école"}
                    for q in reversed(self.questions)]
            return httpx.Response(200, request=httpx.Request("GET", "https://mock.invalid"),
                                  text="\n".join(map(json.dumps, rows)))

        self.get.side_effect = respond
        flags = experiment.score(self.root)
        self.assertEqual(len(flags), 160)
        self.assertIs(flags["luna/gpt-llm-off/00"], True)
        self.assertIs(flags["mini/gpt-code-on/01"], False)
        self.assertIsNone(flags["mini/gpt-code-off/02"])
        self.assertEqual(json.loads((self.root / "matches.json").read_text()), flags)
        self.assertEqual(experiment.score(self.root), flags)
        self.get.assert_called_once()

    def test_local_references_and_tamper_detection(self):
        labels = self.root / "provided.jsonl"
        labels.write_text("\n".join(json.dumps(dict(task_id=q["task_id"], question=q["question"], answer="école"))
                                    for q in self.questions))
        experiment.score(self.root, labels)
        for file in ("luna/attempts/gpt-llm-on/01.json", "mini/traces/gpt-code-on/19.json", "references.jsonl"):
            path = self.root / file
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.subTest(file=file), self.assertRaisesRegex(ValueError, "Frozen"):
                experiment.score(self.root)
            path.write_bytes(original)
        self.get.assert_not_called()

    def test_incomplete_or_incomparable_models_never_see_labels(self):
        mini = self.root / "mini"
        attempt = mini / "attempts/gpt-code-on/19.json"
        trace = mini / "traces/gpt-code-on/19.json"
        note = mini / "inputs/note.txt"
        row = json.loads(attempt.read_text())
        for path, replacement in ((trace, None), (attempt, None), (trace, "[]"), (note, "Different bytes"),
                                  (attempt, json.dumps(dict(row, cache_cleared=False))),
                                  (attempt, json.dumps(dict(row, search_provider="brave"))),
                                  (attempt, json.dumps(dict(row, model=self.models["luna"])))):
            original = path.read_bytes()
            if replacement is None:
                path.unlink()
            else:
                path.write_text(replacement)
            with self.subTest(path=path), self.assertRaises(ValueError):
                experiment.score(self.root)
            path.write_bytes(original)
        self.get.assert_not_called()
        self.assertFalse((self.root / "luna/predictions.sha256").exists())
