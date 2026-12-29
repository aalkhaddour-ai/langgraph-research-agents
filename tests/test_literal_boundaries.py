"""Use the same literal boundaries for reader excerpts and final edits in either agent."""

import unittest
from unittest.mock import Mock

from gaia_agent.agents.answer_selection import Selection, decide
from gaia_agent.memory.citations import anchor, reader_spans


class LiteralBoundaries(unittest.TestCase):
    def correct(self, original, replacement, *, source=None, question="Give only the balance.", plan=None):
        context = dict(question=question, proposal=original, plans=[plan or {}], evidence=[])
        if source:
            context["evidence"] = [dict(id="e1", text=source)]
        model = Mock()
        model.structured.return_value = Selection(
            decision="correct", answer=replacement, reference="e1" if source else "question",
            quote=source or question, basis="Extract only the requested value.")
        return decide(model, context)

    def test_numeric_components_cannot_become_whole_values_on_any_path(self):
        for token, fragment in (
            ("1,750", "1"), ("1,750", "750"), ("8 200", "8"), ("1\u202f240", "240"),
            ("−9", "9"), ("+42", "42"), ("-.75", ".75"), (".75", "75"), ("3.09", "3"),
            ("3/7", "3"), ("3/7", "7"), ("2⁄5", "2"), ("1e-6", "-6"),
        ):
            with self.subTest(token=token, fragment=fragment):
                source = f"Reported balance: {token}."
                self.assertIsNone(anchor(source, fragment))
                self.assertFalse(reader_spans(source, f'Found "{fragment}"'))
                self.assertEqual(self.correct("100", fragment, source=source), "100")
                self.assertEqual(self.correct(token, fragment), token)

    def test_whole_values_and_later_occurrences_remain_available(self):
        for token in ("−9", "-.75", ".75", "21.05", "4/5", "1,750", "12", "Amber"):
            with self.subTest(token=token):
                source = f"Choices: Delta, {token}, Echo."
                self.assertIsNotNone(anchor(source, token))
                self.assertEqual(self.correct("100", token, source=source), token)
                self.assertEqual(self.correct(f"Total {token}", token), token)
        sentence = "The examples are 1,750, 3/7, −7, and 7."
        self.assertEqual(anchor(sentence, "7"), sentence.rindex("7"))

    def test_list_filtering_checks_the_callers_whole_items(self):
        plan = dict(output_contract=dict(kind="list", separator="; "))
        for token in ("-7", "3/7", "2.7", ".7"):
            with self.subTest(token=token):
                question = f"From {token}; East; North, list the matching labels."
                self.assertEqual(self.correct(f"{token}; East; North", f"{token}; North",
                                              question=question, plan=plan), f"{token}; North")
                self.assertEqual(self.correct("7; East; North", "7; North",
                                              question=question, plan=plan), "7; East; North")
