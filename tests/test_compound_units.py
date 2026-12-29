"""Compound measurement names must preserve the value and the requested display."""

import unittest

from gaia_agent.agents.formatting import output_issue, planned_answer
from gaia_agent.benchmark.course import Task
from tests import test_director_workflows as workflow
from tests.test_code_agent import assessment
from tests.test_director_workflows import AGENTS, action, plan


class CompoundUnits(unittest.TestCase):
    def test_signed_numbers_and_equivalent_named_units(self):
        question = "Give the change in torque to two decimal places."
        for unit, symbol in (("newton-metres", "N·m"), ("newton‐metres", "N⋅m"), ("newton‑metres", "Nm")):
            contract = dict(kind="decimal", unit=unit, unit_symbol=symbol, decimal_places=2)
            for key in ("output_contract", "output_format"):
                with self.subTest(unit=unit, key=key):
                    for raw in ("-28.40", "-28.4 " + unit, "-28.4 " + symbol):
                        self.assertEqual(planned_answer(raw, question, {key: contract}), "-28.40")
                    self.assertFalse(output_issue("-28.40", question, {key: contract}))
                    for wrong in ("28.401", "-28.40 kg", "20-40 " + unit, "10 ± 2"):
                        self.assertTrue(output_issue(wrong, question, {key: contract}))

    def test_required_label_and_unsafe_signs(self):
        question = "Report the workload. Print the unit."
        spec = dict(kind="integer", unit="person-days", unit_request="Print the unit")
        current = dict(output_contract=spec)
        self.assertTrue(output_issue("26", question, current))
        self.assertFalse(output_issue("26 person-days", question, current))
        for unit, raw in (("-", "-14"), ("-kg", "14-kg"), ("m-", "m-14"), ("-3", "14-3"),
                          ("m-2", "14m-2"), ("m--s", "14m--s"), ("g - m", "14g - m")):
            with self.subTest(unit=unit):
                proposed = dict(output_contract=dict(kind="integer", unit=unit))
                self.assertEqual(planned_answer(raw, "Value?", proposed), raw)
                self.assertTrue(output_issue(raw, "Value?", proposed))
        self.assertEqual(planned_answer("ZX-001", "Copy code.", dict(output_contract=dict(kind="literal"))),
                         "ZX-001")


class CompoundUnitGraphs(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_both_agents_accept_number_in_a_compound_scale_without_repair(self):
        question = ("A carrier hauls 2.5 tons for 13 miles. Give the freight work in ton-miles. "
                    "Use two decimal places and omit the unit.")
        for agent_class in AGENTS:
            for mode in ("direct", "review", "final"):
                with self.subTest(agent=agent_class.__name__, mode=mode):
                    self.replies = [
                        plan(output_contract=dict(kind="decimal", decimal_places=2, unit="ton-miles")),
                        action("evaluate", text="32.50"),
                    ]
                    if mode == "review":
                        self.replies.append(assessment())
                    elif mode == "final":
                        self.replies.append(dict(decision="keep", answer="32.50"))
                    agent = agent_class(self.client, answer_mode=mode, max_calls=4 if mode == "review" else 3)
                    result = agent(Task("freight", question))
                    self.assertEqual(result.answer, "32.50")
                    self.assertTrue(agent.last_run["output_validation"]["valid"])
                    self.assertFalse(agent.last_run.get("format_rejections"))
                    self.assertFalse(self.replies)
                    self.assertEqual(agent.last_run["calls"], 2 + int(mode != "direct"))
