"""Both workflows retain the actual sample through compact decision requests."""

from copy import deepcopy
import json
import unittest
from unittest.mock import Mock, patch

from gaia_agent import CodeAgent, LLMAgent
from gaia_agent.agents.answer_selection import final_input
from gaia_agent.memory import ContextConfig, EvidenceStore, WorkingMemory
from gaia_agent.memory.summaries import series_support
from gaia_agent.tools.contracts import ResearchStep
from gaia_agent.tools.measurement_support import measurement_support
from gaia_agent.tools.toolbox import Toolbox
from tests.test_frame_graph import TASK, COMPUTATION, VERDICT, observation, plan


class SupportTests(unittest.TestCase):
    def test_match_can_be_rare_low_value_and_uncertainty_can_be_elsewhere(self):
        values = [8] * 90 + [0, 5, 2, 4, 6]
        refs = [{"sensor": i} for i in range(len(values))]
        flags = [i == 42 for i in range(len(values))]
        result = series_support("0.0", values, refs, flags)
        self.assertEqual(result["equal_to_result"], 1)
        self.assertEqual({row["value"] for row in result["examples"]}, set(values))
        self.assertIn(dict(value=8, reference=refs[42], uncertain=True), result["examples"])
        self.assertEqual(result["uncertain_rows"], 1)

    def test_aggregate_may_equal_no_individual_reading(self):
        values = list(range(100))
        result = series_support("49.5", values, [{"tick": i} for i in values], [False] * len(values))
        self.assertEqual(result["equal_to_result"], 0)
        self.assertLessEqual(len(result["examples"]), 6)
        self.assertTrue({0, 99} <= {row["value"] for row in result["examples"]})
        self.assertNotIn("frequencies", result)
        with self.assertRaises(ValueError):
            series_support("unknown", ["open"], [], [False])

    def test_partial_or_unreviewed_work_cannot_supply_a_measurement_summary(self):
        frame, view = observation("clip")
        data = dict(frames=[frame], video_passes=[view], measurement=dict(COMPUTATION, brief={}, review=VERDICT))
        self.assertIsNotNone(measurement_support(data))
        for defect in (dict(provisional=True), dict(video_passes=[dict(view, missing=[0.0])]),
                       dict(measurement=dict(data["measurement"], review={"approved": False})),
                       dict(measurement=dict(data["measurement"], values=[])),
                       dict(frames=[dict(frame, seconds=17)])):
            self.assertIsNone(measurement_support(dict(data, **defect)))

    def test_recall_includes_original_descriptions_and_recheck(self):
        memory = WorkingMemory()
        item = memory.add("analyze_video", "Break in signal.", provenance=dict(
            frames=[dict(frame_id="clip@9.000s", seconds=9, image_id="sensor", labels=["off"],
                         visible_refs=[1], uncertain_refs=[])], measurement=dict(values=[0]),
            identification=dict(features=["Faint outline"], checks=[dict(seconds=9, subjects=["unlit"])],
                                detail_images={"clip@9.000s": "detail"})))
        expected, = memory.frames(item.id, query="outline", value=0)
        self.assertEqual(memory.frames(item.id, value=1), [])
        self.assertEqual(expected["recheck"]["subjects"], ["unlit"])
        self.assertEqual(expected["detail_image_id"], "detail")
        tools = Toolbox(memory.store, Mock(), allow_code=False)
        def read(ref):
            return tools.run(ResearchStep(action="get_evidence", source=f"{item.id}/{ref}",
                                          text="", video=None, offset=0), memory)
        for ref in ("frames", expected["frame_id"]):
            result = read(ref)
            self.assertFalse(result.failed, result.text)
            self.assertEqual(json.loads(result.text), expected)
            self.assertEqual(result.provenance["excerpt_of"], item.id)
            self.assertNotIn("measurement", result.provenance)
        self.assertTrue(read("no-such-frame").failed)
        memory.reject_observation(item.id, "Superseded")
        with self.assertRaises(ValueError):
            memory.frames(item.id)

    def test_other_sources_preserve_real_coverage_through_projection(self):
        for complete in (True, False):
            memory = WorkingMemory()
            item = memory.add("read_document", "Blue.", provenance={"layout": "x" * 8000},
                              coverage={"complete": complete})
            row, = memory.context.rows("final_decision", token_budget=900)
            self.assertEqual(row["coverage"], item.coverage)
            self.assertEqual(row["partial"], not complete)
            self.assertTrue(row["omitted_details"])
            self.assertNotIn("continuation", row)
            self.assertEqual(row["text"], item.text)

    def test_both_agents_keep_examples_in_serialized_final_request(self):
        for agent_class in (LLMAgent, CodeAgent):
            with self.subTest(agent=agent_class.__name__):
                self.check_request(agent_class)

    def test_earlier_reading_cannot_crowd_out_later_series_or_hide_disagreement(self):
        memory = WorkingMemory(context=ContextConfig(role_tokens={"final_decision": 3000}))
        preliminary = memory.add("reader", "Initial pressure appeared steady.", files=["log"],
                                 provenance=dict(layout="x" * 2100))
        support = series_support("0", [7, 0, 7], [{"sensor": i} for i in range(3)], [False] * 3)
        current = memory.add("reader", "Transient pressure drop.", files=["log"],
                             provenance=dict(raw="z" * 6000, result_support=support))
        state = dict(question="What was the lowest pressure?", requirements=dict(required_sources=["log"]),
                     steps=2, attempts=[], memory=memory, plan={})
        context = final_input(state, "0", "Done")
        first, second = context["evidence"]
        self.assertEqual([first["id"], second["id"]], [preliminary.id, current.id])
        self.assertEqual(first["text"], preliminary.text)
        self.assertEqual(second["provenance"]["result_support"], support)
        self.assertFalse(second["partial"])
        self.assertNotIn(current.id, context["correction_readings"])

    def test_multiple_readings_share_space_even_if_each_would_fit_alone(self):
        memory = WorkingMemory(context=ContextConfig(default_tokens=2600))
        for reading in ("blue", "no indicator", "yellow", "unresolved"):
            memory.add("analyze_video", reading, files=["panel"], provenance=dict(
                provisional=reading == "unresolved",
                frames=[dict(frame_id="panel@0.000s", seconds=0, note=reading * 250)]))
        for role in ("director", "researcher", "final_decision"):
            page = memory.context.page(role, token_budget=2600)
            self.assertLessEqual(page.tokens_used, page.token_budget)
            self.assertEqual([row["text"] for row in page.rows], [item.text for item in memory.entries])
            self.assertTrue(page.rows[-1]["partial"])
            self.assertTrue(page.rows[-1]["provenance"]["provisional"])
            self.assertEqual(page.rows[0]["frame_lookup"]["source"], "e1/frames")
        self.assertIn("frames", memory.context.rows("answer_evaluator", ids=["e1"])[0]["provenance"])

    @patch("gaia_agent.agents.code.controller.PythonWorkspace")
    @patch("gaia_agent.agents.code.measure.compute_frames")
    @patch("gaia_agent.tools.toolbox.identify_frames")
    @patch("gaia_agent.tools.toolbox.collect_frames")
    @patch("gaia_agent.models.Models._parse")
    def check_request(self, agent_class, parse, collect, identify, compute, workspace):
        store = EvidenceStore()
        clip = store.put(TASK.file_name, b"synthetic clip", mime="video/mp4")
        frame, view = observation(clip.id)
        times = list(range(140))
        rows = [dict(frame, seconds=t, frame_id=f"{clip.id}@{t:.3f}s", labels=["cyan"], image_id=f"image{t}")
                for t in times]
        rows[76]["labels"] = ["cyan", "tan"]
        rows[94]["uncertain"] = ["green"]
        values = [len(row["labels"]) for row in rows]
        view.update(sampled=len(rows), images=len(rows), decoded=700, selected=times, end=140)
        workspace.return_value.wheels = {}
        def observe(*args, frames, passes, **kwargs):
            frames.extend(rows)
            passes.append(view)
            return "Full selection inspected. Other instants unsampled."
        def reply(role, instructions, payload, schema, **kwargs):
            if role in {"director", "researcher"}:
                report = json.loads(payload)["last_operation"]
                self.assertEqual(report["coverage"]["uncertain_readings"], 1)
                self.assertTrue(report["uncertainty"])
                return schema.model_validate(dict(step=dict(action="evaluate", text="2")))
            return schema.model_validate({"planner": dict(plan(), answer_type="count"),
                                          "final_decision": dict(decision="keep", answer="2",
                                                                 basis="Two colors together.")}[role])
        collect.side_effect = observe
        identify.return_value = (deepcopy(rows), {})
        parse.side_effect = reply
        compute.return_value = dict(COMPUTATION, values=values, review=VERDICT)
        # Exercise the compact final view even if the default window fits the raw manifest.
        agent = agent_class(client=object(), answer_mode="final",
                            context=ContextConfig(role_tokens={"final_decision": 4000}))
        result = agent(TASK, store=store, file_id=clip.id)
        self.assertEqual(result.answer, "2")
        row, = json.loads(parse.call_args.args[2])["evidence"]
        self.assertTrue(row["omitted_details"])
        self.assertFalse(row["partial"])
        self.assertEqual(row["coverage"]["uncertain_readings"], 1)
        self.assertEqual(row["coverage"]["unread"], 0)
        self.assertIn("94", row["uncertainty"])
        self.assertEqual(row["frame_lookup"]["source"], row["id"] + "/frames")
        support = row["provenance"]["result_support"]
        self.assertEqual(support["observations"], len(times))
        self.assertEqual(support["uncertain_rows"], 1)
        self.assertEqual({r["value"] for r in support["examples"]}, {1, 2})
        self.assertIn("image76", [r["reference"]["image_id"] for r in support["examples"]])
        self.assertIn("image94", [r["reference"]["image_id"] for r in support["examples"]])
        memory = agent.last_run["memory"]
        self.assertEqual(len(memory.frames(row["id"])), len(rows))
        self.assertEqual(memory.frames(row["id"], query="tan")[0]["value"], 2)
        self.assertEqual(memory.get(row["id"]).provenance["frames"], rows)
        tiny = memory.context.page("final_decision", token_budget=900)
        self.assertLessEqual(tiny.tokens_used, tiny.token_budget)
        self.assertEqual(tiny.rows[0]["text"], row["text"])
