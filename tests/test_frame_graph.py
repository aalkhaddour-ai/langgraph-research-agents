"""Verify that either graph can delegate a visual measurement and review its result."""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import ANY, patch

from gaia_agent import CodeAgent, LLMAgent
from gaia_agent.agents.code.measure import replay_frames
from gaia_agent.agents.contracts import Assessment
from gaia_agent.agents.review import checked_review
from gaia_agent.benchmark.course import Task
from gaia_agent.budget import RunBudget
from gaia_agent.memory import EvidenceStore
from scripts.run_trials import frame_audit
from tests import test_director_workflows as workflow
from tests.test_video_resume import sample


class VideoFollowUpTests(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    @patch("gaia_agent.tools.video.sample_video", sample)
    @patch("gaia_agent.tools.video.DESCRIPTION_BATCH_SIZE", 2)
    def test_deadline_during_a_required_inspection_reaches_both_final_reports(self):
        task = Task("signal", "From the attached file panel.mp4, which indicator lights up last?", "panel.mp4")
        for cls in workflow.AGENTS:
            with self.subTest(agent=cls.__name__):
                store = EvidenceStore()
                clip = store.put(task.file_name, b"synthetic video")
                now = [0]

                def start_inspection():
                    now[0] = 250
                    return workflow.action("analyze_video", text="Read the indicators.", source=clip.id,
                                           video=dict(mode="visual", start=0, end=None, fps=1))

                def first_batch():
                    now[0] += 18
                    return dict(image_1="Red.", image_2="Off.")

                self.requests.clear()
                self.replies = [workflow.plan(), start_inspection, first_batch]
                with patch("gaia_agent.agents.runtime.RunBudget",
                           side_effect=lambda *a, **kw: RunBudget(*a, clock=lambda: now[0], **kw)):
                    agent = cls(self.client, profile="low", max_calls=20)
                    result = agent(task, store=store, file_id=clip.id)
                self.assertEqual(len(self.requests), 3)
                self.assertEqual(result.answer, "")
                self.assertEqual(result.metadata["status"], "unresolved")
                self.assertIn("2/4 inspected", result.metadata["gaps"])
                self.assertIn("too little time", result.metadata["stopped"])
                self.assertNotIn("could not be inspected", result.metadata["stopped"])

    @patch("gaia_agent.tools.video.sample_video", sample)
    def test_both_agents_receive_the_original_candidate_and_the_independent_correction(self):
        task = Task("signal", "Which indicator lights up in the supplied clip?", "panel.mp4")
        for cls in workflow.AGENTS:
            with self.subTest(agent=cls.__name__):
                store = EvidenceStore()
                clip = store.put(task.file_name, b"synthetic video")
                lookup = workflow.action("analyze_video", text="Inspect the panel.", source=clip.id,
                                         video=dict(mode="visual", start=0, end=None, fps=1,
                                                    comparison="across_scenes"))
                first = dict(image_1="No signal.", image_2="Glare.", image_3="Possibly green.",
                             image_4="Glare.")
                detail = workflow.action("analyze_video", text="Inspect the indicator.", source=clip.id,
                                         video=dict(mode="visual", start=1, end=3, fps=1,
                                                    detail="detail", timestamps=[2.0]))
                second = dict(image_1="The indicator is amber.")
                self.requests.clear()
                self.replies = [workflow.plan(), lookup, first, detail, second, workflow.action("evaluate", text="amber"),
                                dict(answer="amber", basis="Clearer view of the indicator.")]
                agent = cls(self.client, max_calls=12)
                prediction = agent(task, store=store, file_id=clip.id)
                self.assertEqual(prediction.answer, "amber")
                self.assertFalse(self.replies)
                self.assertIn("Inspected 4/4", self.requests[3][1]["evidence"][0]["text"])
                self.assertEqual(len(agent.last_run["memory"].frames("e1")), 4)
                for _, payload in self.requests[-2:]:
                    first_result, second_result = payload["evidence"]
                    self.assertIn("Possibly green.", first_result["text"])
                    self.assertIn("2.000s: The indicator is amber.", second_result["text"])


    @patch("gaia_agent.tools.video.sample_video", sample)
    def test_both_agents_can_finish_after_one_complete_inventory(self):
        for cls in workflow.AGENTS:
            with self.subTest(agent=cls.__name__):
                task = Task("marker", "What symbol is shown?", "sign.mp4")
                store = EvidenceStore()
                clip = store.put(task.file_name, b"synthetic video")
                lookup = workflow.action("analyze_video", text="Inspect sign", source=clip.id,
                                         video=dict(mode="visual", start=0, end=None, fps=1,
                                                    comparison="fine_distinctions"))
                self.requests.clear()
                self.replies = [workflow.plan(), lookup,
                                dict(image_1="Blank", image_2="Blank", image_3="Blank", image_4="Spiral"),
                                workflow.action("evaluate", text="spiral"), dict(answer="spiral")]
                agent = cls(self.client, max_calls=10)
                self.assertEqual(agent(task, store=store, file_id=clip.id).answer, "spiral")
                self.assertEqual([kind for kind, _ in self.requests].count("FrameDescriptions"), 1)
                self.assertIn("3.000s: Spiral", self.requests[3][1]["evidence"][0]["text"])
                self.assertFalse(self.replies)


TASK = Task("tiles", "What is the largest number of distinct tile colors visible at once?", "tiles.mp4")
BRIEF = dict(unit="Tile color", grouping="Count each color once per frame.",
             aggregate="Largest simultaneous count", sampling="combined")
PROGRAM = """def measure(frame):
    return len(set(frame['labels']))

def combine(rows):
    return max(row['value'] for row in rows)
"""
APPROVAL = dict(supporting_evidence=["e1"], support="Two colors appear together.", concerns=[],
                gaps="", contradictions="", confidence="high", sufficient=True)
COMPUTATION = dict(code=PROGRAM, values=[2], answer="2", error="")
VERDICT = dict(approved=True, issues=[])


def observation(file_id):
    """One of two decoded instants was selected. All three tiles are visible at that instant."""
    frame = dict(frame_id=f"{file_id}@0.000s", seconds=0.0, labels=["red", "red", "teal"],
                 uncertain=[], note="Three tiles in view.")
    coverage = dict(strategy="combined", detail="preview", start=0, end=2, decoded=2,
                    sampled=1, images=1, max_gap=1, required_view="measurement",
                    provisional=False, selected=[0.0], missing=[], batches=1)
    return frame, coverage


def plan():
    """Request a visual observation of an attached clip using the planner's own grouping rule."""
    lookup = dict(action="analyze_video", text="Identify the tile colors.", source=TASK.file_name,
                  offset=0, video=dict(mode="visual", start=0, end=None, fps=1))
    task = dict(domains=["Video"], goal=TASK.question, terms=[], constraints=[], missing=["Colors"])
    return dict(understanding=task, approach="inspect", objective="Compare visible colors.",
                difficulty="medium", actions=4, evidence_need="content", first_lookup=lookup,
                frame_task=BRIEF)


class FrameGraphTests(unittest.TestCase):
    """Keep the real graph, evidence store and serialized model inputs. Use only synthetic media."""

    def test_both_agents_delegate_and_offer_the_computed_answer_for_neutral_review(self):
        for agent_class in (LLMAgent, CodeAgent):
            with self.subTest(agent=agent_class.__name__):
                self.check_handoff(agent_class)

    @patch.dict(os.environ, SPACE_ID="", PYTHON_DOTENV_DISABLED="1")
    @patch("gaia_agent.agents.code.controller.PythonWorkspace")
    @patch("gaia_agent.agents.code.measure.compute_frames", autospec=True)
    @patch("gaia_agent.tools.toolbox.identify_frames")
    @patch("gaia_agent.tools.toolbox.collect_frames")
    @patch("gaia_agent.models.Models._parse")
    def check_handoff(self, agent_class, parse, collect, identify, compute, workspace):
        """A decimal spelling of an integral count must agree with the reviewed answer."""
        store = EvidenceStore()
        clip = store.put(TASK.file_name, b"synthetic clip", mime="video/mp4")
        frame, coverage = observation(clip.id)
        contract = dict(BRIEF, answer_type="count")
        calculation = dict(COMPUTATION, answer="2.0")
        workspace.return_value.wheels = {}

        def observe(store, clip, models, brief, *, frames, passes, **kwargs):
            self.assertEqual(brief, contract)
            frames.append(frame)
            passes.append(coverage)
            return "One sampled frame."

        def reply(role, instructions, payload, schema, **kwargs):
            if role in {"director", "researcher"}:
                report = json.loads(payload)["last_operation"]
                self.assertEqual(report["result"], "2")
                return schema.model_validate(workflow.action("evaluate", text="2"))
            return schema.model_validate({"planner": dict(plan(), answer_type="count"), "answer_evaluator": APPROVAL}[role])

        collect.side_effect = observe
        identify.return_value = ([frame], {})
        parse.side_effect = reply
        compute.return_value = dict(calculation, review=VERDICT)
        agent = agent_class(client=object(), answer_mode="review")
        result = agent(TASK, store=store, file_id=clip.id)

        self.assertEqual(result.answer, "2")
        self.assertTrue(result.metadata["verified"])
        collect.assert_called_once()
        identify.assert_called_once()
        compute.assert_called_once_with(ANY, "Identify the tile colors.", contract, [frame])
        self.assertEqual([call.args[3].__name__ for call in parse.call_args_list],
                         ["Plan", "Action" if agent_class is LLMAgent else "Research", "Assessment"])
        evidence, = agent.last_run["memory"].entries
        self.assertEqual(evidence.provenance["frames"], [frame])
        self.assertEqual(evidence.provenance["measurement"], dict(calculation, brief=contract, review=VERDICT))

        # A reviewer needs the inputs and calculation without the earlier approval signal.
        review = json.loads(parse.call_args.args[2])
        self.assertEqual(review["candidate"], "2")
        self.assertNotIn("plan", review)
        proof = review["evidence"][0]["provenance"]
        self.assertEqual(proof["frames"], [frame])
        self.assertEqual(proof["measurement"], dict(calculation, brief=contract))

    def test_approval_cannot_override_a_missing_or_mismatched_computation(self):
        """A reader's description alone cannot certify an aggregate requested in the plan."""
        frame, coverage = observation("file_test")
        observed = dict(frames=[frame], video_passes=[coverage])
        measured = dict(observed, measurement=dict(COMPUTATION, brief=BRIEF, review=VERDICT))
        for candidate, details in (("2", observed), ("3", measured)):
            with self.subTest(candidate=candidate):
                snapshot = dict(evidence=[dict(id="e1", tool="analyze_video", provenance=details)])
                result = checked_review(Assessment(**APPROVAL), snapshot, None, TASK.question,
                                        candidate, frame_task=BRIEF)
                self.assertFalse(result.sufficient)
                self.assertTrue(result.gaps)

    @patch.dict(os.environ, SPACE_ID="", PYTHON_DOTENV_DISABLED="1")
    @patch("gaia_agent.tools.frame_data.sample_video")
    @patch("gaia_agent.models.Models._parse")
    def test_graph_uses_approved_code_on_each_batch_and_replays_in_docker(self, parse, sample):
        """Only the decoder and API are synthetic. A late observation changes the answer."""
        store = EvidenceStore()
        clip = store.put(TASK.file_name, b"placeholder", mime="video/mp4")

        def grid(*args, strategy, detail, **kwargs):
            times = range(16) if strategy == "adaptive" else [15, 16, 17]
            return SimpleNamespace(frames={t: bytes([t]) for t in times},
                                   stats=dict(detail=detail, strategy=strategy, start=0, end=18,
                                              duration=18, decoded=40, keyframes=2, cuts=2, bundle=detail))

        roles = []

        def reply(role, instructions, payload, schema, **kwargs):
            roles.append(role)
            if schema.__name__ == "IdentityCatalog":
                self.assertIn("red matte", json.dumps(payload))
                self.assertEqual(len(payload[0]["content"]), 1)
                self.assertNotIn("Tiles", json.dumps(payload))
                return schema(groups=[dict(label="teal", status="confirmed", basis="teal finish"),
                                      dict(label="red", status="confirmed", basis="red finish")])
            if role == "frame_alignment":
                self.assertEqual(json.loads(payload)["descriptors"], {"d1": "red matte", "d2": "teal glossy"})
                return schema(d1="red", d2="teal")
            if role == "analyze_video":
                self.assertIn(BRIEF["grouping"], payload[0]["content"][0]["text"])
                size = sum(b.get("text", "").startswith("Position ") for b in payload[0]["content"])
                self.assertIn("Context only at", str(payload))
                rows = [dict(position=i+1, labels=["red matte", "red matte"], uncertain=[], note="Tiles")
                        for i in range(size)]
                if size == 2:
                    rows[-1]["labels"].append("teal glossy")
                return schema(rows=rows)
            if role == "code_writer":
                examples = json.loads(payload)["examples"]
                self.assertEqual(examples[-1]["labels"], ["red", "red", "teal"])
                self.assertEqual(set(examples[-1]), {"frame_id", "seconds", "labels"})
            if role == "program_reviewer":
                self.assertEqual(json.loads(payload)["code"], PROGRAM)
                self.assertEqual(json.loads(payload)["brief"], BRIEF)
            if role == "answer_evaluator":
                proof = json.loads(payload)["evidence"][0]["provenance"]["measurement"]
                self.assertEqual(proof["values"], [1] * 17 + [2])
            if role == "researcher" and "sandbox_unavailable" in payload:
                self.skipTest("Local Docker image unavailable")
            verdict = dict(safe=True, deterministic=True, uses_inputs=True, correct_measure=True, correct_combine=True)
            return schema.model_validate({"planner": plan(), "code_writer": {"code": PROGRAM},
                                          "program_reviewer": verdict, "researcher": workflow.action("evaluate", text="2"),
                                          "answer_evaluator": APPROVAL}[role])

        parse.side_effect, sample.side_effect = reply, grid
        agent = CodeAgent(client=object(), answer_mode="review")
        prediction = agent(TASK, store=store, file_id=clip.id)
        self.assertEqual(roles, ["planner", "analyze_video", "analyze_video", "analyze_video", "frame_alignment",
                                 "code_writer", "program_reviewer", "researcher", "answer_evaluator"])
        self.assertTrue(prediction.metadata["verified"])
        self.assertEqual(prediction.answer, "2")
        entry, = agent.last_run["memory"].entries
        self.assertTrue(replay_frames(entry)["matches"])
        audit, = frame_audit([entry])
        self.assertEqual(audit["inspected"], audit["selected"])
        self.assertEqual(audit["values"], [1] * 17 + [2])
        self.assertEqual(audit["program_attempts"], [dict(status="executed", sandbox_attempted=True)])
        self.assertNotIn("teal", json.dumps(audit))
        traced, = frame_audit([entry], clean=lambda s: s.replace("teal", "[hidden]"))
        self.assertEqual(traced["computed_answer"], "2")
        self.assertEqual(traced["identified"][-1]["labels"], ["red", "red", "[hidden]"])
        self.assertNotIn("teal", json.dumps(traced))

    def test_trial_distinguishes_rejection_from_execution_and_redacts_feedback(self):
        frame, coverage = observation("file_test")
        miss = dict(status="rejected", issues=["private detail"], sandbox_attempted=False)
        fault = dict(status="invalid_output", issues=[], sandbox_attempted=True)
        proof = dict(attempts=[miss, fault], review=dict(approved=True, issues=["blocker"]), values=[])
        entry = SimpleNamespace(id="e1", tool="analyze_video", provenance=dict(
            frames=[frame], video_passes=[coverage], measurement=proof))
        audit, = frame_audit([entry])
        self.assertFalse(audit["program_approved"])
        self.assertEqual(audit["measured"], 0)
        self.assertEqual([x["sandbox_attempted"] for x in audit["program_attempts"]], [False, True])
        self.assertNotIn("private detail", json.dumps(audit))
        traced, = frame_audit([entry], clean=lambda s: s.replace("private", "redacted"))
        self.assertEqual(traced["program_attempts"][0]["issues"], ["redacted detail"])

    def test_unmeasured_frame_or_superseded_evidence_blocks_approval(self):
        frame, coverage = observation("file_test")
        valid = dict(frames=[frame], video_passes=[coverage], origin_id="file_test",
                     measurement=dict(COMPUTATION, brief=BRIEF, review=VERDICT))
        first = dict(id="e1", tool="analyze_video", provenance=valid)
        for defect in (dict(frames=[]), dict(measurement=dict(valid["measurement"], values=[])),
                       dict(video_passes=[coverage, dict(coverage, selected=[1.0])])):
            broken = dict(first, provenance=dict(valid, **defect))
            for evidence in ([broken], [first, dict(broken, id="e2")]):
                check = checked_review(Assessment(**APPROVAL), dict(evidence=evidence), None,
                                       TASK.question, "2", frame_task=BRIEF)
                self.assertFalse(check.sufficient)

    def test_metadata_from_a_requested_source_cannot_validate_another_recording(self):
        frame, coverage = observation("other")
        proof = dict(COMPUTATION, brief=BRIEF, review=VERDICT)
        video = dict(frames=[frame], video_passes=[coverage], measurement=proof, requested_page=False)
        evidence = [dict(id="e1", tool="analyze_video", provenance=video),
                    dict(id="e2", tool="inspect_metadata", provenance={"requested_page": True})]
        page = SimpleNamespace(required=True, url="https://example.org/clip")
        approval = Assessment(**dict(APPROVAL, supporting_evidence=["e1", "e2"]))
        check = checked_review(approval, dict(evidence=evidence), page, TASK.question, "2", frame_task=BRIEF)
        self.assertFalse(check.sufficient)
