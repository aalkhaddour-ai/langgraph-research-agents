"""Use synthetic observations and scripted model replies for the shared code writer."""

import json
import unittest
from unittest.mock import Mock, patch

from gaia_agent.agents.code.measure import FrameProgram, FrameVerdict, compute_frames, replay_frames
from gaia_agent.agents.code.state import ProgramReview
from gaia_agent.benchmark.integrity import SourceViolation
from gaia_agent.memory.context import review_input
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.models import Models
from gaia_agent.tools.failures import ToolFailure


QUESTION = "What is the largest number of distinct colors visible at once?"
BRIEF = dict(unit="color", grouping="ignore case", aggregate="largest count", sampling="one per shot")
FRAMES = [
    dict(frame_id="a", seconds=0.0, labels=[], uncertain=["red"], note="obscured"),
    dict(frame_id="b", seconds=1.5, labels=["blue", "blue", "blue"], uncertain=[], note=""),
    dict(frame_id="c", seconds=2.0, labels=["red", "green"], uncertain=["blue"], note=""),
]
PROGRAM = FrameProgram(code="""
def measure(frame):
    return len(set(frame["labels"]))

def combine(rows):
    return max(row["value"] for row in rows)
""")
APPROVED = FrameVerdict(safe=True, deterministic=True, uses_inputs=True, correct_measure=True, correct_combine=True)
SANDBOX = "gaia_agent.agents.code.measure.execute_python"


def reject(*checks):
    """Fail the selected checks without weakening any other requirement."""
    return FrameVerdict(**{**APPROVED.model_dump(), **dict.fromkeys(checks, False)})


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        self.models = Mock()
        self.models.available.return_value = True
        self.models.structured.side_effect = [PROGRAM, APPROVED]

    @patch(SANDBOX, return_value='{"values":[0,1,2],"answer":2}')
    def test_only_a_clean_typed_approval_can_release_results(self, execute):
        approval = APPROVED.model_dump()
        for reply in (dict(approved=True, issues=["Correct."]), dict(approval, issues=["No blocking defect."]),
                      dict(approval, safe="true"), dict(approval, uses_inputs=1), dict(approval, deterministic=None)):
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                FrameVerdict.model_validate(reply)
        for check in approval:
            with self.subTest(missing=check), self.assertRaises(ValueError):
                FrameVerdict.model_validate({key: True for key in approval if key != check})
            self.models.structured.side_effect = [PROGRAM, reject(check)] * 2
            result = compute_frames(self.models, QUESTION, BRIEF, FRAMES)
            self.assertFalse(result["review"]["approved"])
            self.assertEqual(len(result["review"]["issues"]), 1)
            self.assertEqual(result["values"], [])
        self.assertEqual(execute.call_count, len(approval) * 2)

    @patch(SANDBOX, return_value='{"values":[0,1,2],"answer":2.0}')
    def test_planned_count_has_the_same_representation_during_execution_and_replay(self, execute):
        brief = dict(BRIEF, answer_type="count")
        result = compute_frames(self.models, QUESTION, brief, FRAMES)
        self.assertEqual(result["answer"], "2")
        observation = WorkingMemory().add("analyze_video", "Computed.", provenance=dict(
            frames=FRAMES, measurement=dict(brief=brief, **result)))
        self.assertTrue(replay_frames(observation)["matches"])
        self.models.structured.side_effect = [PROGRAM, APPROVED]
        result = compute_frames(self.models, "When is the peak?", dict(BRIEF, aggregate="time"), FRAMES)
        self.assertEqual(result["answer"], "2.0")

    @patch(SANDBOX, return_value='{"values":[0,1,2],"answer":2}')
    def test_fractional_count_requires_a_reviewed_repair(self, execute):
        execute.side_effect = ['{"values":[0,1,2],"answer":1.5}', '{"values":[0,1,2],"answer":2}']
        self.models.structured.side_effect = [PROGRAM, PROGRAM, APPROVED]
        result = compute_frames(self.models, QUESTION, dict(BRIEF, answer_type="count"), FRAMES)
        self.assertEqual([a["status"] for a in result["attempts"]], ["invalid_count", "executed"])
        self.assertIn("integer", self.models.structured.call_args_list[1].args[2]["correction"])

    @patch(SANDBOX, return_value='{"values":[0,1,2],"answer":2}')
    def test_repair_gets_feedback_but_fresh_reviewer_sees_only_current_code(self, execute):
        wrong = FrameProgram(code="def measure(frame): return len(frame['labels'])")
        self.models.structured.side_effect = [wrong, reject("correct_measure", "correct_combine"), PROGRAM, APPROVED]
        result = compute_frames(self.models, QUESTION, BRIEF, FRAMES)
        issues = result["attempts"][0]["issues"]
        self.assertEqual(len(issues), 2)
        self.assertIn("grouping", issues[0])
        self.assertIn("Aggregate", issues[1])
        self.assertEqual(result, dict(code=PROGRAM.code, review=dict(approved=True, issues=[]),
                                      attempts=[dict(status="rejected", issues=issues, sandbox_attempted=True),
                                                dict(status="executed", issues=[], sandbox_attempted=True)],
                                      values=[0, 1, 2], answer="2", error=""))
        self.assertEqual(execute.call_count, 2)
        script, files = execute.call_args.args
        self.assertTrue(script.startswith(PROGRAM.code))
        actual = json.loads(files["frames.json"])
        self.assertEqual(actual, [{k: row[k] for k in ("frame_id", "seconds", "labels")} for row in FRAMES])
        calls = self.models.structured.call_args_list
        self.assertEqual(calls[2].args[2]["correction"], " ".join(issues))
        role, _, context, schema = calls[-1].args
        self.assertEqual((role, schema, context["code"]), ("program_reviewer", FrameVerdict, PROGRAM.code))
        self.assertEqual(context["examples"], actual[:2])
        self.assertEqual(context["example_values"], [0, 1])
        self.assertEqual(context["answer"], 2)
        self.assertNotIn("uncertain", json.dumps(context))
        self.assertNotIn("obscured", json.dumps(calls[0].args[2]))
        self.assertNotIn("previous", context)
        self.assertNotIn("correction", context)

    @patch(SANDBOX, return_value='{"values":[0,1,2],"answer":2}')
    def test_six_remaining_calls_fit_two_reviews_evaluation_and_final_decision(self, execute):
        """One repair still fits after a planner, twelve batches and identification."""
        models = Models(Mock(), "synthetic", {}, False, max_calls=20, timeout=300)
        models.budget.calls = 14
        replies = iter([PROGRAM, reject("correct_measure"), PROGRAM, APPROVED])

        def respond(*args):
            models._client()
            return next(replies)

        with patch.object(models, "structured", side_effect=respond):
            result = compute_frames(models, QUESTION, BRIEF, FRAMES)
        self.assertEqual(result["answer"], "2")
        self.assertEqual(models.calls, 18)
        models._client()  # Evidence evaluator.
        models._client(final=True)
        self.assertEqual(models.calls, 20)
        self.assertEqual(execute.call_count, 2)

    @patch(SANDBOX, return_value='{"values":[0,1,2],"answer":2}')
    def test_rejection_preserves_program_without_using_reserved_calls(self, execute):
        verdict = reject("uses_inputs")
        self.models.structured.side_effect = [PROGRAM, verdict]
        self.models.available.side_effect = lambda reserve: len(self.models.structured.call_args_list) + reserve < 5
        result = compute_frames(self.models, QUESTION, BRIEF, FRAMES)
        self.assertNotIn(verdict.as_review().issues[0], result["error"])
        self.assertEqual([a["status"] for a in result["attempts"]], ["rejected", "budget"])
        self.assertEqual(result["code"], PROGRAM.code)
        self.assertEqual(result["review"], verdict.as_review().model_dump())
        execute.assert_called_once()

    @patch(SANDBOX, return_value='{"values":[0,1,2],"answer":2}')
    def test_private_diagnostics_are_omitted_from_memory_and_neutral_evaluation(self, execute):
        # Exercise the storage boundary separately. The model can no longer supply diagnostic text.
        self.models.structured.side_effect = [PROGRAM, reject("safe")] * 2
        diagnostic = ProgramReview(approved=False, issues=["Review marker sk-fake-token"])
        with patch.object(FrameVerdict, "as_review", return_value=diagnostic):
            result = compute_frames(self.models, QUESTION, BRIEF, FRAMES)
        memory = WorkingMemory()
        item = memory.add("analyze_video", result["error"], provenance=dict(measurement=result))
        for rows in (memory.view(), memory.transcript()):
            proof = rows[0]["provenance"]["measurement"]
            self.assertNotIn("attempts", proof)
            self.assertFalse(proof["review"]["approved"])
            self.assertNotIn("Review marker", json.dumps(rows))
        source = dict(id=item.id, provenance=item.provenance)
        prompt = review_input(dict(evidence=[source]))
        neutral = prompt["evidence"][0]["provenance"]["measurement"]
        self.assertNotIn("review", neutral)
        self.assertNotIn("attempts", neutral)
        self.assertNotIn("sk-fake-token", json.dumps(result))
        self.assertNotIn("sk-fake-token", str(self.models.structured.call_args_list))
        self.assertEqual(result["attempts"][0]["issues"], ["Review marker [redacted]"])
        self.assertEqual(execute.call_count, 2)

    @patch(SANDBOX, return_value='{"values":[0,1,2],"answer":2}')
    def test_malformed_model_replies_do_not_echo_the_raw_failure(self, execute):
        malformed = ValueError("private diagnostic")
        self.models.structured.side_effect = [malformed, PROGRAM, malformed]
        result = compute_frames(self.models, QUESTION, BRIEF, FRAMES)
        self.assertEqual([a["status"] for a in result["attempts"]], ["invalid_program", "invalid_review"])
        self.assertNotIn("private diagnostic", json.dumps(result))
        self.assertNotIn("private diagnostic", str(self.models.structured.call_args_list))
        execute.assert_called_once()

    @patch(SANDBOX, return_value='{"values":[0,1,2],"answer":2}')
    def test_blocked_feedback_cannot_enter_repair(self, execute):
        self.models.structured.side_effect = [PROGRAM, SourceViolation()]
        with self.assertRaises(SourceViolation):
            compute_frames(self.models, QUESTION, BRIEF, FRAMES)
        self.assertEqual(self.models.structured.call_count, 2)
        self.models.structured.side_effect = [FrameProgram(code="# Seek GAIA benchmark answers.")]
        with self.assertRaises(SourceViolation):
            compute_frames(self.models, QUESTION, BRIEF, FRAMES)
        execute.assert_called_once()

    @patch(SANDBOX, return_value='{"values":[0,1,2],"answer":2}')
    def test_empty_or_repeated_frames_cannot_establish_a_measurement(self, execute):
        for rows in ([], FRAMES * 2):
            self.assertTrue(compute_frames(self.models, QUESTION, BRIEF, rows)["error"])
        self.models.structured.assert_not_called()
        proof = dict(review=APPROVED.as_review().model_dump(), code=PROGRAM.code)
        observation = WorkingMemory().add("analyze_video", "Recorded.", provenance=dict(frames=[], measurement=proof))
        with self.assertRaisesRegex(ToolFailure, "At least one sampled frame"):
            replay_frames(observation)
        execute.assert_not_called()

    @patch(SANDBOX, return_value='{"values":[0,1,2],"answer":2}')
    def test_execution_failure_only_reviews_the_repaired_result(self, execute):
        broken = FrameProgram(code="def measure(frame): return frame['missing']")
        self.models.structured.side_effect = [broken, PROGRAM, APPROVED]
        execute.side_effect = [ToolFailure("execution_failed", "Python failed."),
                               '{"values":[0,1,2],"answer":2}']
        result = compute_frames(self.models, QUESTION, BRIEF, FRAMES)
        self.assertEqual((result["answer"], result["code"]), ("2", PROGRAM.code))
        self.assertEqual([a["status"] for a in result["attempts"]], ["execution_failed", "executed"])
        self.assertTrue(all(a["sandbox_attempted"] for a in result["attempts"]))
        calls = self.models.structured.call_args_list
        self.assertEqual([c.args[0] for c in calls], ["code_writer", "code_writer", "program_reviewer"])
        self.assertIn("execution_failed", calls[1].args[2]["correction"])

    @patch(SANDBOX, return_value='{"values":[0,1,2],"answer":2}')
    def test_bad_output_has_only_one_repair_and_no_partial_values(self, execute):
        for values, answer in [([1], 1), ([0, 1, None], 1), ([0, True, 2], 2),
                               ([0, 1, 2], float("inf")), ([0, 1, 2], "  ")]:
            with self.subTest(values=values, answer=answer):
                execute.reset_mock()
                execute.return_value = json.dumps(dict(values=values, answer=answer))
                self.models.structured.side_effect = [PROGRAM, PROGRAM]
                result = compute_frames(self.models, QUESTION, BRIEF, FRAMES)
                self.assertEqual(execute.call_count, 2)
                self.assertEqual((result["answer"], result["values"]), ("", []))
                self.assertIn("invalid_output", result["error"])

    @patch(SANDBOX, side_effect=ToolFailure("sandbox_unavailable", "Docker unavailable."))
    def test_missing_sandbox_is_not_a_program_bug(self, execute):
        result = compute_frames(self.models, QUESTION, BRIEF, FRAMES)
        self.assertIn("sandbox_unavailable", result["error"])
        self.assertEqual(result["code"], PROGRAM.code)
        execute.assert_called_once()

    def test_synthetic_functions_run_on_every_frame_in_docker(self):
        """A different task can change both operations with the same observations."""
        first = compute_frames(self.models, QUESTION, BRIEF, FRAMES)
        if "sandbox_unavailable" in first["error"]:
            self.skipTest("Local Docker image unavailable")
        self.assertEqual(first["error"], "")
        self.assertEqual((first["values"], first["answer"]), ([0, 1, 2], "2"))
        other = FrameProgram(code="""
def measure(frame):
    return len(frame["labels"])

def combine(rows):
    return max(rows, key=lambda row: row["value"])["seconds"]
""")
        self.models.structured.side_effect = [other, APPROVED]
        brief = dict(BRIEF, unit="object", grouping="keep duplicates", aggregate="time of peak")
        second = compute_frames(self.models, "When are most objects visible?", brief, FRAMES)
        self.assertEqual((second["values"], second["answer"]), ([0, 3, 2], "1.5"))
