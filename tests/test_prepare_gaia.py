"""Protect the unseen split using an in-memory synthetic data source. No Hub access."""

import json
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

from scripts import prepare_gaia as gaia, score_trials


class Rows:
    """Expose just enough of a column reader to audit what is requested and materialized."""

    def __init__(self, rows):
        self.rows = rows
        self.columns = []

    def read(self, columns):
        self.columns.append(columns)
        return Rows([{k: row[k] for k in columns} for row in self.rows])

    def __getitem__(self, name):
        return Rows([row[name] for row in self.rows])

    def take(self, indices):
        return Rows([self.rows[i] for i in indices])

    def to_pylist(self):
        return self.rows


class SplitTests(unittest.TestCase):
    def setUp(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root, self.regression = home / "trial", home / "regression.json"
        gaia.write(self.regression, [dict(task_id="old", question="Old task")])
        self.ids = ["old", "a", "b", "c"]
        _, info = gaia.split(self.ids, {"old"}, 2)
        self.protocol = dict(**info, level=1, revision=gaia.REVISION, regression_sha256=gaia.fingerprint(["old"]))
        self.source = Rows([{"task_id": k, "Question": f"Task {k}", "file_name": f"{k}.txt",
                             "Final answer": f"private-{k}"} for k in self.ids])
        self.metadata = self.enterContext(patch.object(gaia, "metadata", return_value=self.source))
        self.download = self.enterContext(patch.object(gaia, "download", return_value=b"file"))
        self.enterContext(patch.object(gaia, "agent_digest", return_value="frozen"))
        self.enterContext(patch("builtins.print"))

    def prepare(self):
        gaia.prepare(self.root, self.regression, self.protocol)
        return json.loads((self.root / "inputs/questions.json").read_text())

    def attempts(self, tasks):
        counts = dict.fromkeys(score_trials.COUNTS, 0)
        for agent, mode, (i, task) in product(("llm", "code"), ("off", "on"), enumerate(tasks)):
            folder = self.root / "attempts" / f"gpt-{agent}-{mode}"
            folder.mkdir(parents=True, exist_ok=True)
            gaia.write(folder / f"{i:02}.json", dict(task_id=task["task_id"], index=i, backend="gpt",
                       agent=agent, mode=mode, answer="trial", error="", cache_cleared=True, verified=False,
                       model="gpt-5.6-luna", vision_model="gpt-5.6-luna", estimated_usd=0, reported_usd=0,
                       full_input_usd=0, tools={}, tool_errors={}, seconds=0, reasoning_tokens=0, **counts))

    def test_split_is_order_independent_and_always_reserves_tasks(self):
        def sample(ids):
            chosen, info = gaia.split(ids, {"old"}, 2)
            return [ids[i] for i in chosen], info

        self.assertEqual(sample(self.ids), sample(self.ids[::-1]))
        self.assertNotIn("old", sample(self.ids)[0])
        for bad in (self.ids[:3], self.ids + ["b"]):
            with self.assertRaises(ValueError):
                sample(bad)

    def test_final_cohort_opens_only_after_same_revision_course_predictions(self):
        from scripts.run_trials import read_inputs

        original = self.root.parent / "original"
        lane = original / "first"
        (lane / "inputs").mkdir(parents=True)
        tasks = json.loads(self.regression.read_text())
        gaia.write(lane / "inputs/questions.json", tasks)
        gaia.write(lane / "input-checksums.json", read_inputs(lane)[1])
        gaia.write(original / "experiment.json", dict(models={"first": "model"},
                   split=dict(selected_sha256=gaia.fingerprint(["old"]))))
        labels = json.dumps(dict(**tasks[0], answer="old answer")).encode()
        (original / "references.sha256").write_text(f"{gaia.digest(labels)}  references.jsonl\n")
        gaia.course(self.root, original, self.protocol, "on")
        self.assertFalse((self.root / "references.jsonl").exists())
        course = self.root
        held = course.parent / "final"
        with self.assertRaisesRegex(ValueError, "seal"):
            gaia.final(held, course, self.protocol)
        self.attempts(tasks)
        (original / "references.jsonl").write_bytes(labels)
        gaia.seal(course, "gpt", original)
        with patch.object(gaia, "agent_digest", return_value="changed"), self.assertRaises(ValueError):
            gaia.final(held, course, self.protocol)
        self.metadata.assert_not_called()
        gaia.final(held, course, self.protocol)
        self.assertEqual(self.source.columns, [["task_id"], ["Question", "file_name"]])
        reserved, _ = read_inputs(held)
        self.assertEqual(len(reserved), self.protocol["reserved"])
        self.assertEqual(gaia.fingerprint(x["task_id"] for x in reserved), self.protocol["reserved_sha256"])
        with self.assertRaisesRegex(ValueError, "existing reserved"):
            gaia.final(held.parent / "another", course, self.protocol)
        with self.assertRaisesRegex(ValueError, "both agents"):
            gaia.seal(held, "gpt")
        self.metadata.assert_called_once()
        self.root = held
        self.attempts(reserved)
        gaia.seal(held, "gpt")
        self.assertEqual(len((held / "predictions.sha256").read_text().splitlines()), 2)
        self.assertEqual(json.loads((held / "references.jsonl").read_text())["task_id"], reserved[0]["task_id"])
        from scripts.trace_report import compare_repeat
        score_trials.score(held, backend="gpt", reference_path=held / "references.jsonl")
        (held / "revision").write_text("01234abcdef")
        (held / "attempts/.search-provider").write_text("public")
        report = compare_repeat(held)
        self.assertEqual(report["label"], "Final holdout")
        self.assertEqual([c["mode"] for c in report["configs"]], ["on", "on"])
        self.assertEqual(len(report["questions"][0]["runs"]), 2)
        with self.assertRaises(ValueError):
            gaia.repeat(held.parent / "repeat", held, "on")

    def test_only_selected_attachments_and_no_labels_before_sealing(self):
        tasks = self.prepare()
        self.assertEqual(self.source.columns, [["task_id"], ["Question", "file_name"]])
        self.assertEqual([x.args[0] for x in self.download.call_args_list],
                         sorted(t["file_name"] for t in tasks))
        self.assertTrue(all(set(t) == {"task_id", "question", "file_name"} for t in tasks))
        self.assertEqual(json.loads((self.root / "split.json").read_text())["reserved"], 1)
        self.metadata.reset_mock()
        with self.assertRaisesRegex(ValueError, "four configurations"):
            gaia.seal(self.root, "gpt")
        self.metadata.assert_not_called()
        self.assertFalse((self.root / "references.jsonl").exists())

    def test_changed_regression_stops_before_materializing_questions(self):
        gaia.write(self.regression, [dict(task_id="a", question="Different")])
        with self.assertRaisesRegex(ValueError, "reserved cohort"):
            self.prepare()
        self.assertEqual(self.source.columns, [["task_id"]])
        self.download.assert_not_called()

    def test_seal_binds_cleaned_predictions_before_reading_selected_answers(self):
        tasks = self.prepare()
        self.attempts(tasks)
        lock = self.root / "predictions.sha256"
        self.metadata.side_effect = lambda level: self.source if lock.exists() else self.fail("Early label access")
        gaia.seal(self.root, "gpt")
        self.assertEqual(len(lock.read_text().splitlines()), 8)
        labels = (self.root / "references.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(s)["answer"] for s in labels], ["private-" + t["task_id"] for t in tasks])
        with patch.object(score_trials.httpx, "get") as network:
            score_trials.score(self.root, backend="gpt", reference_path=self.root / "references.jsonl")
            network.assert_not_called()
        self.assertIn("8 of 8 attempts", (self.root / "report.md").read_text())
        with self.assertRaisesRegex(ValueError, "unchanged references"):
            score_trials.score(self.root, backend="gpt", reference_path=self.regression)
        with (self.root / "attempts/gpt-llm-off/00.json").open("a") as out:
            out.write(" ")
        with self.assertRaisesRegex(ValueError, "changed"):
            gaia.seal(self.root, "gpt")
        with self.assertRaisesRegex(ValueError, "changed"):
            score_trials.score(self.root, backend="gpt", reference_path=self.root / "references.jsonl")

    def test_repeat_seals_only_pinned_mode_without_hub_access(self):
        tasks = self.prepare()
        self.attempts(tasks)
        gaia.seal(self.root, "gpt")
        score_trials.score(self.root, backend="gpt", reference_path=self.root / "references.jsonl")
        self.metadata.reset_mock()
        original = self.root
        self.root = original.parent / "repeat"
        gaia.repeat(self.root, original, "on")
        self.assertFalse((self.root / "references.jsonl").exists())
        with self.assertRaisesRegex(ValueError, "both agents"):
            gaia.seal(self.root, "gpt", original)
        self.attempts(tasks)
        for path in (self.root / "attempts").glob("*-off/*.json"):
            path.unlink()
        gaia.seal(self.root, "gpt", original)
        score_trials.score(self.root, backend="gpt", reference_path=self.root / "references.jsonl")
        self.assertIn("4 of 4 attempts", (self.root / "report.md").read_text())
        from scripts.trace_report import compare_repeat
        for folder in (original, self.root):
            (folder / "revision").write_text("ab1cd2ef")
            (folder / "attempts/.search-provider").write_text("public")
        report = compare_repeat(self.root, original)
        self.assertEqual([c["mode"] for c in report["configs"]], ["on"] * 4)
        self.assertEqual(len(report["questions"][0]["runs"]), 4)
        self.metadata.assert_not_called()

    def test_code_or_input_drift_prevents_label_release(self):
        tasks = self.prepare()
        self.attempts(tasks)
        self.metadata.reset_mock()
        with patch.object(gaia, "agent_digest", return_value="modified"), self.assertRaisesRegex(ValueError, "agent"):
            gaia.seal(self.root, "gpt")
        (self.root / "inputs" / tasks[0]["file_name"]).write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "changed"):
            gaia.seal(self.root, "gpt")
        self.metadata.assert_not_called()

    def test_duplicate_question_with_another_id_and_unsafe_attachments_are_rejected(self):
        for changes in ({"Question": " OLD   TASK "}, {"file_name": "../x.pdf"}):
            for row in self.source.rows:
                row.update(Question="Task " + row["task_id"])
                row.update(changes)
            with self.assertRaises(ValueError):
                self.prepare()
            self.assertFalse(self.root.exists())
        self.download.assert_not_called()
