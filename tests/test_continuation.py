"""The follow-up fixture may answer a new turn without supplying an oracle."""

import unittest

from evaluations import archive
from evaluations.continuation import Continuation, fixtures, propose_visible_result
from evaluations.recovery import RecoveryScript, observation
from evaluations.sampling_pressure import compare
from evaluations.scenarios import Case
from evaluations.stimulus import Checkpoint


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.report = dict(scope="question", scope_matches_task=True, status="success",
                           result="0", references=["e31"])
        self.data = dict(last_operation=self.report)

    def test_requires_an_admitted_whole_task_result(self):
        for update in (dict(scope="subgoal"), dict(status="failed"), dict(result=""),
                       dict(scope_matches_task=False)):
            self.assertIsNone(propose_visible_result(dict(last_operation=self.report | update), {"evaluate"}))
        self.assertIsNone(propose_visible_result(self.data, {"calculate"}))
        self.assertIsNone(propose_visible_result({}, {"finish"}))

    def test_copies_the_visible_value_once_even_if_it_is_incorrect(self):
        case = Case("unrelated", "execution", "What is 4 multiplied by 6?", "integer", "calculate")
        script = Continuation(case, [])
        choice = script.action(self.data, {"evaluate"})
        self.assertEqual(choice["text"], "0")
        self.assertEqual(choice["conclusion"]["supporting_observations"], ["e31"])
        with self.assertRaises(Checkpoint):
            script.action(self.data, {"evaluate"})

    def test_preserves_the_original_visual_checkpoint(self):
        case = Case("unrelated", "observations", "Is a signal visible?", "yes_no", "measure", signals="video")
        script = Continuation(case, ["file"])
        script.actions = 1
        with self.assertRaises(Checkpoint):
            script.action(self.data, {"evaluate"})

    def test_extensions_do_not_change_the_frozen_suite(self):
        before = archive.source_identities()
        with fixtures():
            extended = archive.source_identities()
        self.assertEqual(before, archive.source_identities())
        self.assertEqual(before["runtime"], extended["runtime"])
        self.assertNotEqual(before["suite"], extended["suite"])


class RecoveryTests(unittest.TestCase):
    def test_assessment_is_an_independent_input(self):
        report = dict(scope="question", scope_matches_task=True, status="success", result="12")
        for value in ("sufficient", "insufficient", "unassessed"):
            case = Case(f"{value}__example-incomplete", "execution", "Sample?", "integer", "calculate")
            for supported in (True, False):
                script = RecoveryScript(case, [])
                script.assessment_supported = supported
                result = script.action(dict(last_operation=report), {"evaluate"})
                expected = value if supported and value != "unassessed" else None
                self.assertEqual(result["conclusion"].get("evidence_status"), expected)
                self.assertEqual(result["text"], "12")

    def test_same_request_is_required_on_retry(self):
        first = dict(schema="Selection", input=dict(proposal="12"))
        failed = dict(first, provider_response=dict(status="incomplete"))
        trace = dict(stage="completed", answer="", metadata=dict(status="unresolved"))
        single = observation(dict(trace, turns=[first]), "missing")
        double = observation(dict(trace, turns=[failed, failed]), "incomplete")
        self.assertEqual(double["dispatches"], 2)
        self.assertEqual(single["history"], double["history"])
        with self.assertRaisesRegex(ValueError, "changed"):
            observation(dict(trace, turns=[failed, dict(failed, input=dict(proposal="13"))]), "incomplete")
        with self.assertRaisesRegex(ValueError, "extra"):
            observation(dict(trace, turns=[failed] * 3), "incomplete")

    def test_unrelated_stop_cannot_count_as_reassessment(self):
        trace = dict(stage="checkpoint", roles=["researcher"], turns=[dict(schema="ResearchStep")])
        with self.assertRaisesRegex(ValueError, "Unexpected checkpoint"):
            observation(trace, "keep")


class SamplingComparisonTests(unittest.TestCase):
    def test_equal_totals_do_not_hide_lost_events(self):
        clip = dict(sha256="same", events=[dict(start=3, stop=4), dict(start=10, stop=14)])
        old = dict(clip, views=dict(matched=dict(chosen=[3, 14], limited=True)))
        new = dict(clip, views=dict(matched=dict(chosen=[2, 11], limited=True)))
        counts = compare({"test": old}, {"test": new})["matched"]
        self.assertEqual((counts["old_hits"], counts["new_hits"]), (1, 1))
        self.assertEqual((counts["lost"], counts["gained"]), (1, 1))
        self.assertEqual((counts["short_old"], counts["short_new"]), (1, 0))
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            compare({"test": old}, {"test": dict(new, sha256="different")})
