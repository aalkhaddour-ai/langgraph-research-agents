"""Exercise packaging with synthetic inputs only. No account, official test data or API."""

import csv
from io import BytesIO
import importlib.util
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from gaia_agent.benchmark.datasets import Dataset, checksum, child, load_dataset, records, verify
from gaia_agent.visualization.graphs import topology, workflows
from scripts import private_archive as transfer
from scripts import submission
from scripts.local_data import lines, put
from scripts.run_trials import check_test_profile


class LocalFiles(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_space_export_reads_settings_from_the_requested_revision(self):
        config = "deploy/huggingface/space.yaml"
        yaml = (submission.PROJECT / config).read_bytes()
        expected = "---\n" + yaml.decode().strip() + "\n---"
        with patch.object(submission, "git", side_effect=[config.encode(), yaml]) as git:
            self.assertEqual(submission.space_header("new"), expected)
            git.assert_called_with("show", f"new:{config}")
        legacy = (expected + "\n\n# Old project title\n").encode()
        with patch.object(submission, "git", side_effect=[b"", legacy]) as git:
            self.assertEqual(submission.space_header("old"), expected)
            git.assert_called_with("show", "old:README.md")

    def test_markdown_table_is_not_a_space_header(self):
        readme = b"# Example\n\n| Agent | Score |\n|---|---|\n"
        with patch.object(submission, "git", side_effect=[b"", readme]):
            with self.assertRaisesRegex(ValueError, "no Hugging Face Space configuration"):
                submission.space_header("missing")

    def test_synthetic_question_is_answerable_without_labels(self):
        data = load_dataset("synthetic")
        task = data[0]
        self.assertEqual(set(vars(task)), {"question", "attachments", "task_id"})
        with task.attachments[0].open() as stream:
            amounts = [int(x["Received"]) for x in csv.DictReader(stream)]
        self.assertEqual(len(amounts), 4)
        self.assertEqual(str(sum(amounts)), data.reference(task.task_id))

    def test_references_are_lazy_and_exactly_one_per_question(self):
        lines(self.root / "questions.jsonl", [dict(task_id="x", question="Count")])
        data = Dataset(self.root)
        self.assertEqual(data[0].task_id, "x")
        with self.assertRaises(FileNotFoundError):
            data.reference("x")
        for keys in (["x", "x"], ["y"], []):
            lines(self.root / "references.jsonl", [dict(task_id=k, answer="4") for k in keys])
            with self.assertRaises(ValueError):
                data.reference("x")

    def test_rejects_duplicate_ids_labels_and_missing_files(self):
        q = dict(task_id="x", question="Count")
        for items in ([q, q], [dict(q, answer="4")], [dict(q, file_name="missing.csv")]):
            lines(self.root / "questions.jsonl", items)
            with self.assertRaises((ValueError, FileNotFoundError)):
                Dataset(self.root)

    def test_member_paths_and_links(self):
        (self.root / "alias").symlink_to(self.root.parent)
        for value in ("../escape", "/absolute", "alias/file", "a\\b", ".env"):
            with self.assertRaises(ValueError):
                child(self.root, value)

    def test_integrity_rejects_extra_missing_or_changed_bytes(self):
        record = self.root / "a"
        record.write_text("original")
        (self.root / "checksums.sha256").write_text(f"{checksum(record)}  a\n")
        self.assertEqual(verify(self.root), 1)
        extra = self.root / "other"
        extra.write_text("hello")
        with self.assertRaises(ValueError):
            verify(self.root)
        extra.unlink()
        record.write_text("different")
        with self.assertRaises(ValueError):
            verify(self.root)
        record.unlink()
        with self.assertRaises(FileNotFoundError):
            verify(self.root)

    def test_archive_rejects_traversal_duplicates_nonfiles_and_unknown_members(self):
        name = "datasets/private/x"
        for names in (["../x"], ["/escape"], ["releases/other"], [name, name], ["symlink"]):
            src = self.root / "fake.tgz"
            with tarfile.open(src, "w:gz") as tar:
                for key in names:
                    info = tarfile.TarInfo(name if key == "symlink" else key)
                    if key == "symlink":
                        info.type = tarfile.SYMTYPE
                        info.linkname = "/outside"
                    tar.addfile(info, BytesIO())
            target = self.root / f"new-{len(list(self.root.iterdir()))}"
            target.mkdir()
            with self.assertRaises(ValueError):
                transfer.unpack(src, target)

    @unittest.skipUnless(shutil.which("gpg"), "GnuPG optional")
    def test_portable_encrypted_round_trip_and_tamper(self):
        project = self.root / "source"
        data = project / transfer.DATA
        data.mkdir(parents=True)
        record = data / "tiny.json"
        put(record, {"question": "Fictional input"})
        (data / "checksums.sha256").write_text(f"{checksum(record)}  tiny.json\n")
        for name in transfer.OPTIONAL:
            put(project / name, {"simulated": "private"})
        put(project / "other.json", {"do_not_copy": True})
        archive, key, new = (self.root / x for x in ("demo.gpg", "random.key", "restore"))
        transfer.package(archive, key, project=project)
        self.assertEqual(key.stat().st_mode & 0o777, 0o600)
        self.assertEqual(transfer.restore(archive, key, new, score=False), 1)
        self.assertEqual((new / transfer.DATA / "tiny.json").read_bytes(), record.read_bytes())
        self.assertFalse((new / "other.json").exists())
        self.assertFalse((new / key.name).exists())
        with self.assertRaises(FileExistsError):
            transfer.restore(archive, key, new, score=False)
        with self.assertRaises(FileExistsError):
            transfer.package(archive, key, project=project)
        with self.assertRaises(ValueError):
            transfer.restore(archive, transfer.key_file(self.root / "other.key", True), score=False)
        archive.write_bytes(archive.read_bytes()[:-10])
        with self.assertRaises(ValueError):
            transfer.restore(archive, key, score=False)

    def test_diagrams_use_current_compiled_edges_and_draw_mermaid(self):
        saved = Path(__file__).resolve().parents[1] / "docs/diagrams"
        index = json.loads((saved / "graphs.json").read_bytes())
        for name, compiled in workflows().items():
            graph = topology(compiled)
            self.assertEqual(index[name]["origin"], "compiled")
            self.assertEqual(set(index[name]["nodes"]), set(graph["nodes"]))
            self.assertCountEqual(index[name]["edges"], list(map(list, graph["edges"])))
            self.assertEqual(graph["mermaid"].strip(), compiled.get_graph().draw_mermaid().strip())
            self.assertTrue((saved / f"{name}.mmd").exists())
            if name.startswith(("llm-", "code-")):
                self.assertEqual("answer_evaluator" in graph["nodes"], name.endswith("-review"))
                self.assertIn("director", graph["nodes"])
                edges = {(start, end) for start, end, *_ in graph["edges"]}
                for end, previous in [("formatter", "answer_assembler"), ("__end__", "formatter")]:
                    self.assertEqual({source for source, target in edges if target == end}, {previous})
                self.assertFalse({"submit", "final_answer", "finalizer"} & set(graph["nodes"]))
        for key in index:
            self.assertTrue((saved / f"{key}.svg").read_bytes().startswith(b"<svg"))
            self.assertTrue((saved / f"{key}.png").read_bytes().startswith(b"\x89PNG"))


@unittest.skipUnless(importlib.util.find_spec("pyarrow"), "Optional evaluation dependencies")
class StagedTrial(unittest.TestCase):
    def setUp(self):
        import pyarrow as pa
        from pyarrow import parquet
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.root, self.output = self.home / "trial", self.home / "predictions.jsonl"
        self.ids = []
        for level, count in submission.COUNTS.items():
            items = [dict(task_id=f"synthetic-{level}-{i}", Question="Demo", file_name="demo.csv" if i == 0 else "",
                          **{"Final answer": "MUST NOT ENTER TRIAL"}) for i in range(count)]
            self.ids.extend(t["task_id"] for t in items)
            parquet.write_table(pa.Table.from_pylist(items), self.home / f"metadata.level{level}.parquet")
        (self.home / "demo.csv").write_text("units\n3\n")
        submission.stage_test(self.home, self.root)

    def fake_prediction(self, i, **overrides):
        row = dict(task_id=self.ids[i], index=i, backend="gpt", model="gpt-5.6-luna",
                   vision_model="gpt-5.6-luna", mode="on", agent="code", answer_mode="review",
                   search_provider="tavily", verify_answer=True, cache_cleared=True,
                   answer="demo answer", error="", method_trace=dict(web=[]))
        put(self.root / f"attempts/gpt-code-on/{i:02}.json", row | overrides)

    def test_projection_and_candidate_without_labels(self):
        self.assertNotIn("MUST NOT ENTER TRIAL", (self.root / "inputs/questions.json").read_text())
        for i in range(len(self.ids)):
            self.fake_prediction(i)
        submission.export_test(self.root, self.output)
        self.assertEqual(list(records(self.output)), [dict(task_id=k, model_answer="demo answer") for k in self.ids])
        with self.assertRaises(ValueError):
            submission.export_test(self.root, self.output)

    def test_incomplete_or_inconsistent_predictions_cannot_be_exported(self):
        with self.assertRaises(FileNotFoundError):
            submission.export_test(self.root, self.output)
        for override in (dict(answer=" "), dict(task_id="different"), dict(error="ToolUnavailable"),
                         dict(model="other"), dict(cache_cleared=False), dict(disabled_features=["video"])):
            self.fake_prediction(0, **override)
            with self.assertRaises(ValueError):
                submission.export_test(self.root, self.output)
            self.assertFalse(self.output.exists())
        (self.root / "inputs/demo.csv").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            submission.export_test(self.root, self.output)

    def test_preflight_pins_both_launcher_and_worker(self):
        args = SimpleNamespace(backend="gpt", agent="code", mode="on", child=None, answer_mode=None,
                               disable_feature=[], search_provider="tavily", trace_methods=True)
        check_test_profile(self.root, args, "gpt-5.6-luna")
        self.assertEqual(args.answer_mode, "review")
        args.child = (3, 3)
        check_test_profile(self.root, args, "gpt-5.6-luna")
        args.answer_mode = "final"
        with self.assertRaisesRegex(ValueError, "requires"):
            check_test_profile(self.root, args, "gpt-5.6-luna")
        args.answer_mode = "review"
        with self.assertRaisesRegex(ValueError, "requires"):
            check_test_profile(self.root, args, "another-model")
        (self.root / "input-checksums.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "inputs or agent"):
            check_test_profile(self.root, args, "gpt-5.6-luna")
