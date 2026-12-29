"""Meta-tests for the offline evaluator. Do not bake in any workflow failures."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluations import archive, report
from evaluations.__main__ import offline
from evaluations.scenarios import Case
from evaluations.scoring import issues, possible_answers, reference


class EvidenceRules(unittest.TestCase):
    def test_only_material_uncertainty_changes_the_set_of_admissible_answers(self):
        self.assertEqual(possible_answers("-_--", "any"), {"no"})
        self.assertEqual(possible_answers("-?--", "any"), {"yes", "no"})
        self.assertEqual(possible_answers("-?+?", "any"), {"yes"})
        self.assertEqual(possible_answers("-?+?", "first"), {"1", "2"})
        self.assertEqual(possible_answers("-?+?", "last"), {"2", "3"})
        self.assertEqual(possible_answers("-_+?", "first"), {"2"})
        self.assertEqual(possible_answers("-?+_", "last"), {"2"})

    def test_unrelated_observations_can_be_excluded_without_losing_true_zero(self):
        case = Case("sample", "limits", "Read the level", "integer", "normal",
                    files=(("log.txt", b"Draft level: 23\nSigned level: 0"),))
        self.assertEqual(reference(case), "0")
        self.assertEqual(reference(replace(case, files=(("log.txt", b"Draft level: 23"),))), "")
        self.assertEqual(reference(replace(case, files=(("log.txt", b"Signed level: 2\nSigned level: 0"),))), "")

    def test_scorer_detects_early_exit_missing_evidence_and_unread_timestamps(self):
        case = Case("demo", "observations", "Which instant?", "integer", "measure",
                    signals="?+", metric="first")
        frames = [dict(text=f"Position {i+1} at {i}.000s") for i in range(2)]
        model_input = dict(proposal="1", evidence=[dict(text="overexposed at 0s")])
        query = dict(roles=["analyze_video", "final_decision"], stage="checkpoint",
                     turns=[dict(schema="FrameBatch", input=[dict(content=frames)]),
                            dict(schema="Selection", input=model_input)])
        self.assertEqual(list(issues(case, query)), ["premature_handoff"])
        query["roles"][-1] = "director"
        self.assertFalse(list(issues(case, query)))
        model_input["evidence"].clear()
        frames.pop()
        self.assertEqual(set(issues(case, query)), {"coverage", "uncertainty_hidden", "lost_evidence"})

    def test_source_data_round_trip_does_not_add_an_answer(self):
        case = Case("notice", "sources", "Name?", "word", "repair", (("record.txt", b"Active bay: Cedar"),))
        material = archive.inputs(case)
        self.assertEqual(archive.restore_case(material), case)
        self.assertNotIn("answer", material)

    def test_neither_private_config_nor_remote_connections_are_permitted(self):
        for event, args in [("socket.connect", ()), ("socket.getaddrinfo", ()), ("socket.sendto", ()),
                            ("open", ("mock/.env",)), ("open", (b"mock/.env",))]:
            with self.subTest(event=event), self.assertRaises(RuntimeError):
                offline(event, args)
        offline("open", ("mock/data.csv",))


class EvaluationRecords(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "traces").mkdir()
        case = Case("probe", "scope", "Calculate 6 multiplied by 7.", "integer", "calculate")
        matrix = dict(conditions={"test": archive.inputs(case)}, agents=archive.AGENTS, repeats=2)
        digest = archive.write(self.root / "inputs.json", matrix)
        self.manifest = dict(archive.source_identities(), matrix=digest)
        manifest_hash = archive.write(self.root / "manifest.json", self.manifest)
        self.cells = list(archive.cells(matrix))
        trace = dict(stage="completed", answer="42", metadata=dict(verified=False, status="unreviewed",
                     format_status="valid"), roles=["final_decision"], turns=[dict(input={})],
                     calls=1, elapsed_ms=2)
        records = {key: archive.write(self.root / "traces" / (key + ".json"), trace)
                   for key, *_ in self.cells}
        seal = archive.write(self.root / "frozen.json", dict(manifest=manifest_hash, records=records))
        (self.root / "SHA256").write_text(seal)

    def test_balanced_pairs_and_identical_regrade(self):
        self.assertEqual([row[2] for row in self.cells], ["llm", "code", "code", "llm"])
        first = report.summarize(report.score(self.root))
        self.assertEqual(first["totals"], {"PASS": 4})
        self.assertEqual(report.changed_results(first, report.score(self.root)), {})
        self.assertFalse(first["unstable"] or first["differences"])

    def test_comparison_exposes_regression_and_incompatible_tasks(self):
        before, after = report.score(self.root), report.score(self.root)
        key = self.cells[0][0]
        after["cells"][key].update(status="FAIL", issues=["bad"])
        self.assertEqual(report.changed_results(before, after), dict(regressed=[key]))
        self.assertTrue(report.summarize(after)["unstable"])
        self.assertTrue(after["differences"])
        after["manifest"]["matrix"] = "different"
        with self.assertRaises(ValueError):
            report.changed_results(before, after)

    def test_modified_or_missing_traces_invalidate_entire_run(self):
        example = next((self.root / "traces").iterdir())
        with self.assertRaises(FileExistsError):
            archive.write(example, {})
        example.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            report.score(self.root)
        example.unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            report.score(self.root)


class TransferSeparation(unittest.TestCase):
    def setUp(self):
        import json
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        from evaluations import reserve

        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "reserve"
        self.predictions = self.root.parent / "answers.json"
        self.enterContext(redirect_stdout(StringIO()))
        items = [("toy", "Which label?", {"note.txt": b"Label: Emerald"}, "Emerald")]
        with patch.object(reserve, "tasks", return_value=items):
            reserve.build(self.root)
        fingerprint, tasks = reserve.inventory(self.root)
        identifier = next(iter(tasks))
        self.assertNotIn("answer", tasks[identifier])
        self.assertNotIn("family", tasks[identifier])
        self.assertEqual(len(tasks), 1)
        self.answers = dict(inputs=fingerprint["inputs"], predictions=[
            dict(id=identifier, agent="llm", answer="EMERALD", verified=False),
            dict(id=identifier, agent="code", answer="unknown", verified=True)])
        self.predictions.write_text(json.dumps(self.answers))
        self.reserve = reserve

    def test_freezing_does_not_read_key_and_reports_separate_outcomes(self):
        import json
        key = self.root / "private/references.json"
        parked = key.rename(self.root.parent / "offsite.json")
        self.reserve.freeze(self.root, self.predictions)
        parked.rename(key)
        self.reserve.grade(self.root)
        a, b = json.loads((self.root / "scores.json").read_bytes())
        self.assertTrue(a["correct_unapproved"])
        self.assertTrue(b["wrong_approval"])

    def test_no_scoring_partial_or_edited_predictions(self):
        from json import dumps
        with self.assertRaises(FileNotFoundError):
            self.reserve.grade(self.root)
        self.predictions.write_text(dumps(dict(self.answers, predictions=self.answers["predictions"][:1])))
        with self.assertRaises(ValueError):
            self.reserve.freeze(self.root, self.predictions)
        self.predictions.write_text(dumps(self.answers))
        self.reserve.freeze(self.root, self.predictions)
        (self.root / "predictions.json").write_text("{}")
        with self.assertRaises(ValueError):
            self.reserve.grade(self.root)


class DiagnosticSeparation(unittest.TestCase):
    def test_scoped_fixture_overrides_keep_primary_run_separate(self):
        from evaluations import diagnostics, runner

        before = archive.source_identities()
        originals = (archive.scenarios, runner.Script, runner.OfflineClient)
        with diagnostics.diagnostic_fixtures():
            during = archive.source_identities()
            self.assertEqual(during["runtime"], before["runtime"])
            self.assertNotEqual(during["suite"], before["suite"])
            self.assertIs(archive.scenarios, diagnostics.experimental_cases)
        self.assertEqual(originals, (archive.scenarios, runner.Script, runner.OfflineClient))
        self.assertEqual(before, archive.source_identities())

    def test_missing_event_differs_from_misclassification(self):
        from evaluations.diagnostics import sampled

        case = Case("display", "sampling", "Did blue appear?", "yes_no", "measure",
                    signals="-+-", metric="any", target="blue")
        images = [dict(text="Position 1 at 0.000s")]
        readings = [dict(position=1, labels=["red"])]
        trace = dict(roles=["analyze_video", "final_decision"], turns=[
            dict(schema="FrameBatch", input=[dict(content=images)], result=dict(rows=readings)),
            dict(schema="Selection", input=dict(proposal="no"))])
        skipped = sampled(case, trace)
        self.assertTrue(skipped["present"])
        self.assertFalse(skipped["visible"] or skipped["classification_errors"])
        images.append(dict(text="Position 2 at 0.125s"))
        readings.append(dict(position=2, labels=[]))
        seen = sampled(case, trace)
        self.assertEqual(seen["visible"], [1])
        self.assertEqual(seen["classification_errors"], [1])
        readings[-1]["labels"] = ["blue"]
        self.assertEqual(sampled(case, trace)["classification_errors"], [])

    def test_only_sampling_density_changes_within_pair(self):
        from evaluations.diagnostics import RATE, ResponsePolicy

        cases = [Case("trial-" + rate, "sampling", "Did blue appear?", "yes_no", "measure",
                      signals="video", metric="any", target="blue") for rate in ("auto", "dense")]
        auto, dense = [ResponsePolicy(case, ["attached"]).action({}, {"analyze_video"}) for case in cases]
        self.assertIsNone(auto["video"].pop("fps"))
        self.assertEqual(dense["video"].pop("fps"), RATE)
        self.assertEqual(auto, dense)
