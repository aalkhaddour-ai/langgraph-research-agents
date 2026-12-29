"""One final selection cannot transfer a named source's authority to a different reading."""

import unittest
from unittest.mock import Mock, patch

from gaia_agent.agents.answer_selection import Selection, decide
from gaia_agent.benchmark.course import Task
from tests import test_director_workflows as workflow
from tests.test_code_agent import assessment
from tests.test_director_workflows import AGENTS, action, plan, read
from tests.test_named_sources import source_plan


class SourceCorrections(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_select_whole_items_from_supplied_data_in_either_workflow(self):
        instruction = "List the hubs with fewer than six arrivals"
        question = "North 3, South 8, East 4. " + instruction + " in input order."
        for cls in AGENTS:
            for separator, delimiter in ((", ", ", "), ("; ", "; "), (" | ", " | "), ("newline", "\n")):
                with self.subTest(agent=cls.__name__, separator=separator):
                    proposal = delimiter.join(("North", "South", "East"))
                    replacement = delimiter.join(("North", "East"))
                    self.replies = [plan(output_contract=dict(kind="list", separator=separator)),
                                    action("evaluate", text=proposal),
                                    dict(answer=replacement, reference="question", quote=instruction,
                                         basis="The independent counts of 3 and 4 qualify. 8 exceeds the limit.")]
                    agent = cls(self.client, max_calls=3)
                    result = agent(Task("hubs", question))
                    self.assertEqual(result.answer, replacement)
                    self.assertEqual(result.metadata["status"], "unreviewed")
                    self.assertTrue(agent.last_run["decision_context"]["correction"]["accepted"])
                    self.assertEqual(agent.last_run["calls_by_role"]["final_decision"], 1)
                    self.assertFalse(self.replies)

    def test_filter_cannot_invent_duplicate_reorder_or_split_items(self):
        instruction = "List the qualifying labels"
        original = "Red oak, Ash, Beech"
        for replacement, extra in (
                ("Red oak, Elm", {}), ("Ash, Ash", {}), ("Beech, Red oak", {}),
                ("oak, Ash", {"question": original + ". " + instruction, "quote": original}),
                ("oak, Ash", {}), ("Red oak, Beech", {"source_matches": []}),
                ("Red oak, Beech", {"attachments": [{"id": "file_reports"}]}),
                ("Red oak, Beech", {"quote": "Invented condition"}),
                ("Red oak, Beech", {"basis": ""}),
                ("Red oak, Beech", {"question": "Read the records. " + instruction}),
                ("Red oak, Beech", {"contract": dict(kind="list", item_count=3)})):
            with self.subTest(replacement=replacement, extra=extra):
                context = dict(proposal=original, question="Red oak 2. Ash 7. Beech 3. Elm 0. " + instruction,
                               evidence=[], plans=[dict(output_contract=extra.get("contract", dict(kind="list")))])
                context.update({k: v for k, v in extra.items() if k not in {"quote", "basis", "contract"}})
                models = Mock()
                models.structured.return_value = Selection(
                    answer=replacement, reference="question", quote=extra.get("quote", instruction),
                    basis=extra.get("basis", "Use the qualifying records."))
                self.assertEqual(decide(models, context), original)
                self.assertFalse(context["correction"]["accepted"])

    def test_scalar_correction_still_needs_a_literal_value(self):
        context = dict(question="Give the port name. The label is blue.", proposal="Dover", evidence=[])
        models = Mock()
        models.structured.return_value = Selection(
            answer="Dover (blue label)", reference="question", quote="Give the port name.",
            basis="An explanatory note might help.")
        self.assertEqual(decide(models, context), "Dover")
        self.assertFalse(context["correction"]["accepted"])

    def select(self, cls, mode, proposal, replacement, reference, quote, *, word=False):
        source = "Port register"
        task = Task("berth", f"Use the {source} to choose east or west. Return only the direction.")
        matches = [dict(source=source, evidence_id="e1")]
        response = source_plan(source)
        if word:
            response["outcome"]["plan"]["output_contract"] = dict(kind="word")
        self.requests.clear()
        self.replies = [response, read("https://example.org/port.txt"), read("https://example.org/other.txt")]
        if mode == "review":
            self.replies.extend([action("evaluate", text=proposal),
                                 dict(assessment("Double check the direction.", ids=["e1"]), source_matches=matches)])
        else:
            self.replies.append(action("evaluate", text=proposal, source_matches=matches))
        self.replies.append(dict(answer=replacement, best_guess=replacement, reference=reference, quote=quote,
                                 basis="Use this direction."))
        agent = cls(self.client, max_calls=len(self.replies), answer_mode=mode)
        files = [(b"Port register says east.", "port.txt", "text/plain"),
                 (b"Road map says west.", "other.txt", "text/plain")]
        with patch("gaia_agent.tools.sources.fetch_url", side_effect=files):
            result = agent(task)
        self.assertFalse(self.replies)
        self.assertFalse(result.metadata["verified"])
        self.assertEqual(agent.last_run["calls_by_role"]["final_decision"], 1)
        self.assertEqual(self.requests[-1][1]["source_matches"], matches)
        accepted = agent.last_run["decision_context"]["correction"]["accepted"]
        self.assertEqual("selection_basis" in result.metadata, accepted)
        return result.answer, accepted

    def test_only_the_attributed_reading_can_change_the_value(self):
        for cls in AGENTS:
            for mode in ("final", "review"):
                for proposal, replacement, ref, quote, expected in (
                        ("east", "west", "e2", "Road map says west.", ("east", False)),
                        ("east", "west", "question", "choose east or west", ("east", False)),
                        ("west", "east", "e1", "Port register says east.", ("east", True))):
                    with self.subTest(agent=cls.__name__, mode=mode, reference=ref):
                        self.assertEqual(self.select(cls, mode, proposal, replacement, ref, quote), expected)

    def test_invalid_display_does_not_allow_an_unrelated_value(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.assertEqual(self.select(cls, "final", "Direction east", "west", "e2",
                                             "Road map says west.", word=True), ("Direction east", False))
                self.assertEqual(self.select(cls, "final", "East, not west", "west", "question",
                                             "Return only the direction.", word=True), ("East, not west", False))
                self.assertEqual(self.select(cls, "final", "Direction east", "east", "question",
                                             "Return only the direction.", word=True), ("east", True))
