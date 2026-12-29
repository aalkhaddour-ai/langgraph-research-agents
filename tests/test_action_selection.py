"""Model turn boundaries and tool availability for multi-message replies."""

from copy import deepcopy
import json
import unittest

from gaia_agent.agents.llm.state import Action
from gaia_agent.models import InvalidModelDecision, _result
from gaia_agent.tools.contracts import read_only
from tests.test_llm_agent import choose
from tests.test_model_recovery import reply


def message(action, **overrides):
    """Match the phase and structure of a completed provider message."""
    result = reply(json.dumps(choose(action)))["output"][0]
    return dict(result, phase="commentary" if action != "finish" else "final_answer", **overrides)


class ActionSelection(unittest.TestCase):
    def test_single_final_action_wins_without_mutating_the_trace(self):
        for action in ("finish", "evaluate", "read_file"):
            for schema in (Action, read_only(Action)):
                with self.subTest(action=action, schema=schema):
                    final = dict(message(action), phase="final_answer")
                    body = dict(reply(), output=[message("execute_python"), message("read_file"), final])
                    original = deepcopy(body)
                    self.assertEqual(_result(body, schema).action, action)
                    self.assertEqual(body, original)

    def test_unphased_terminal_decision_is_supported_if_unambiguous(self):
        final = message("finish")
        final.pop("phase")
        for prior in ([], [message("calculate")]):
            self.assertEqual(_result(dict(reply(), output=[*prior, final]), Action).action, "finish")

    def test_never_choose_between_competing_final_decisions(self):
        for phase in ("final_answer", None):
            first = dict(message("read_file"), phase=phase)
            for last in ("evaluate", "finish"):
                with self.subTest(phase=phase, last=last), self.assertRaises(InvalidModelDecision):
                    _result(dict(reply(), output=[first, dict(message(last), phase=phase)]), Action)

    def test_invalid_final_never_promotes_a_valid_tool_draft(self):
        for final in (dict(message("execute_python"), phase="final_answer"),
                      dict(message("not_a_tool"), phase="final_answer"),
                      dict(message("finish"), phase="unknown"),
                      dict(message("finish"), role="user"),
                      dict(message("finish"), content=[]),
                      dict(message("finish"), content=message("finish")["content"] * 2)):
            with self.subTest(final=final), self.assertRaises(InvalidModelDecision):
                _result(dict(reply(), output=[message("read_file"), final]), read_only(Action))

    def test_search_records_keep_tool_results_and_only_the_final_message(self):
        commentary = dict(reply("Draft")["output"][0], phase="commentary")
        search = dict(type="web_search_call")
        final = dict(reply("Result")["output"][0], phase="final_answer")
        body = dict(reply(), output=[commentary, search, final])
        self.assertEqual(_result(body, None), ("Result", [search, final]))
        self.assertEqual(body["output"], [commentary, search, final])

    def test_ignore_unusable_drafts(self):
        invalid = [message("evaluate"), message("replan"), message("web_search", role="user"),
                   message("read_file", status="incomplete"), message("not_a_tool"),
                   dict(reply("Some prose")["output"][0], phase="commentary")]
        self.assertEqual(_result(dict(reply(), output=[*invalid, message("finish")]), Action).action, "finish")

    def test_refusal_or_missing_final_never_supplies_an_action(self):
        final = dict(message("evaluate"), phase="final_answer")
        body = dict(reply(), output=[message("execute_python"), final])
        self.assertEqual(_result(body, Action).action, "evaluate")
        for ending in [message("finish", status="incomplete"), message("read_file"),
                       *reply(refusal=True)["output"]]:
            with self.assertRaises(ValueError):
                _result(dict(reply(), output=[message("execute_python"), ending]), Action)
        body["output"] = [*reply(refusal=True)["output"], message("execute_python"), message("finish")]
        with self.assertRaises(ValueError):
            _result(body, Action)
