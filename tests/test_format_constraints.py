"""Presentation constraints come from the task. They never supply missing answers."""

import unittest

from jsonschema import Draft202012Validator
from openai.lib._pydantic import to_strict_json_schema

from gaia_agent.agents.answer_selection import final_input
from gaia_agent.agents.formatting import has_strict_format, output_issue, planned_answer
from gaia_agent.agents.planning import (
    ContractCorrection, OutputContract, PlanReady, execution_plan, planner_schema, record_plan,
)
from gaia_agent.agents.planning.requirements import refresh_requirements
from gaia_agent.benchmark.course import Task
from gaia_agent.memory.working_memory import WorkingMemory
from tests import test_director_workflows as workflow
from tests.test_director_workflows import AGENTS, action, plan
from tests.test_planning_revisions import task_plan


class FormatConstraints(unittest.TestCase):
    def assert_format(self, question, raw, expected, *invalid, contract=None):
        current = dict(output_contract=contract or {})
        self.assertTrue(has_strict_format(current, question), question)
        self.assertEqual(planned_answer(raw, question, current), expected)
        self.assertFalse(output_issue(expected, question, current))
        for value in invalid:
            with self.subTest(question=question, invalid=value):
                self.assertTrue(output_issue(value, question, current))
                self.assertEqual(planned_answer(value, question, current), value)

    def test_output_delimiters_preserve_requested_spacing_and_ignore_input_descriptions(self):
        self.assert_format("Provide the street names as a comma-delimited list.", "Hill,Dale", "Hill, Dale",
                           contract=dict(kind="list", separator=","))
        self.assert_format("Give the labels delimited by semicolons without spaces.", "AA; BB", "AA;BB")
        self.assert_format("Return pipe delimited codes.", "BC|EF", "BC | EF")
        self.assert_format("Return a comma-delimited list with no spaces.", "3, 5", "3,5")
        for question in ("Use the pipe-delimited input file to identify the tallest tree.",
                         "What is the largest number from this comma-delimited file?",
                         "Given a semicolon-delimited list, return the last value."):
            self.assertFalse(has_strict_format({}, question), question)

    def test_composable_identifiers_even_when_the_planner_omits_fields(self):
        self.assert_format("Return the station code in three uppercase letters.", "bcn", "BCN",
                           "B1N", "ABCDE", "B", "not available")
        self.assert_format("Return a five-character lowercase hexadecimal value without a leading #.",
                           "03BE4", "03be4", "#03be4", "0Q3e4", "0ac1", contract=dict(kind="literal"))
        self.assert_format("Return exactly four digits.", "0042", "0042", "42", "04A7", "-123", "１２３４",
                           contract=dict(kind="integer", requirements=["four digits"]))
        self.assert_format('Return the identifier prefixed with "Rx-" followed by 4 uppercase alphanumeric characters.',
                           "Rx-a1b0", "Rx-A1B0", "A1B0", "Rx-A1+0", "RX-A1B0", "Rx-A1B")
        self.assert_format('Return 7 characters including the prefix "AB-".', "AB-1234", "AB-1234", "AB-123")

    def test_calendar_validity_precision_and_list_order(self):
        self.assert_format("Return the date as DD/MM/YYYY.", "29/02/2024", "29/02/2024",
                           "29/02/2023", "29/2/2024", "2024-02-29", "31/04/2022")
        self.assert_format("Give the date as YYYY-MM-DD.", "2019-12-01", "2019-12-01", "2019-13-01")
        self.assert_format("Return a percentage with two decimal places. Include the % sign.",
                           "3.5%", "3.50%", "3.456%", "3.50", "unknown%", "%3.5")
        self.assert_format("List three codes in alphabetical order, separated by semicolons. Use two uppercase letters.",
                           "ef;ab;cd", "AB; CD; EF", "AB; CD", "AZ; PQ; 01", "AB, CD, EF")
        self.assert_format("Return two entries in numeric order, comma-separated.", "11,2", "2, 11", "2", "2, 3, 5")

    def test_leading_conditions_do_not_define_or_hide_the_requested_shape(self):
        self.assert_format("After the last transfer, which is the four-digit identifier of the sender?",
                           "0193", "0193", "193", "A193", "Sender 0193")
        self.assert_format("For the eight-letter alias, what is the three-character uppercase code?",
                           "p13", "P13", "P123", "LONGNAME")
        self.assert_format("During winter, give the service date in YYYY/MM/DD.",
                           "2040/01/01", "2040/01/01", "January 1")
        self.assertFalse(has_strict_format({}, "With a five-digit ticket, what is the fare?"))

    def test_ordinary_literal_and_input_descriptions_do_not_create_requirements(self):
        for question in ("What is the capital of Belgium?", "How many three-letter names were given?",
                         "The seal contains 9 hex digits. What is the title?",
                         "Use the supplied 7-digit ID to find the name.", "Do not return the six-letter ID.",
                         "You may use uppercase.", "Look up https://example.org/format/uppercase.",
                         "What is the name from the four-digit label?", "Return the total of three items.",
                         "Give the sum of three four-digit numbers."):
            with self.subTest(question=question):
                contract = dict(output_contract=dict(kind="literal", requirements=["Return four hex digits"]))
                self.assertFalse(has_strict_format(contract, question))
                self.assertEqual(planned_answer("Blue Swan", question, contract), "Blue Swan")

    def test_wire_and_runtime_disallow_unbounded_model_instructions(self):
        schema = to_strict_json_schema(planner_schema())
        wire = Draft202012Validator(dict(schema["$defs"]["OutputContract"], **{"$defs": schema["$defs"]}))
        blank = OutputContract().model_dump()
        for kind, value, permitted in (("length", 5, True), ("case", "uppercase", True), ("alphabet", "hex", True),
                                        ("length", -2, False), ("regex", ".*", False), ("alphabet", ".+", False),
                                        ("date", "%Y%m%d", False)):
            spec = dict(blank, format_constraints=[dict(kind=kind, value=value, quote="Return five letters.")])
            with self.subTest(kind=kind, value=value):
                self.assertEqual(wire.is_valid(spec), permitted)
                if permitted:
                    OutputContract.model_validate(spec)
                else:
                    with self.assertRaises(ValueError):
                        OutputContract.model_validate(spec)

    def test_operands_bounds_and_ranges_do_not_impose_an_exact_width(self):
        for question, answer in (
            ("What is the square root of the four-digit number 1225?", "35"),
            ("What is the fifth letter of the six-letter word garden?", "e"),
            ("Return no more than six letters.", "DOG"),
            ("Return an ID of at least four characters.", "Abcde"),
            ("Return a code of 3–6 digits.", "0365"),
            ("Give three to five letters.", "LAMP"),
            ("Return the sum of two three-digit numbers.", "1250"),
        ):
            with self.subTest(question=question):
                self.assertFalse(has_strict_format({}, question))
                self.assertFalse(output_issue(answer, question, {}))

    def test_modal_exclusions_apply_locally_and_month_names_are_data(self):
        for request in ("Return a six-digit code, do not add spaces.", "Return the six-digit code for May.",
                        "Return the six-digit code for June.", "Return six digits, you may omit commentary."):
            self.assert_format(request, "004217", "004217", "ok")
        for optional in ("You may return six digits.", "The answer may be a three-letter code.",
                         "Never supply a 4-digit number.", "List the regional capitals."):
            self.assertFalse(has_strict_format({}, optional))

    def test_host_drops_invented_values_and_replanning_cannot_drop_grounded_ones(self):
        quote = "Return five letters."
        state = dict(question=quote, memory=WorkingMemory(), attempts=[], steps=0)
        history = []
        correct = dict(kind="length", value=5, quote=quote)
        contract = dict(format_constraints=[correct, dict(correct, value=9), dict(correct, quote="Return 5 letters")])
        state.update(record_plan(task_plan(output=contract), state, history))
        self.assertEqual(state["plan"]["output_contract"]["format_constraints"], [correct])
        correction = ContractCorrection(reason="Use a shorter format.", unsupported_assumption="Five letters")
        state.update(record_plan(PlanReady(plan=task_plan(), correction=correction), state, history))
        self.assertFalse(state["contract_history"][-1]["accepted"])
        self.assertTrue(output_issue("abcd", quote, execution_plan(state)))
        self.assertFalse(output_issue("abcde", quote, execution_plan(state)))

    def test_only_the_delegated_document_supplies_new_format_rules(self):
        for role in ("question", "input"):
            with self.subTest(role=role):
                state = dict(question="Find the route.", memory=WorkingMemory(), steps=0, attempts=[],
                             attachments=[dict(id="file_x", role=role)])
                state.update(record_plan(task_plan(), state, []))
                state["memory"].add("read_document", "Return two lowercase letters.", files=["file_x"],
                                    provenance={"extracted_text": True})
                state.update(refresh_requirements(state))
                for active in (execution_plan(state), final_input(state, "tx", "")["plans"][0]):
                    self.assertEqual(has_strict_format(active, state["question"]), role == "question")
                    self.assertEqual(bool(output_issue("XXX", state["question"], active)), role == "question")

    def test_planner_can_locate_a_nonstandard_request_without_inventing_its_value(self):
        quote = "My requested identifier should comprise five digits."
        state = dict(question=quote, memory=WorkingMemory(), attempts=[], steps=0)
        history = []
        state.update(record_plan(task_plan(), state, history))
        hint = dict(kind="length", value=5, quote=quote)
        revised = task_plan(output=dict(format_constraints=[hint]))
        correction = ContractCorrection(quote=quote, reason="Missed the requested width.")
        state.update(record_plan(PlanReady(plan=revised, correction=correction), state, history))
        self.assertTrue(state["contract_history"][-1]["accepted"])
        self.assertTrue(output_issue("123", quote, execution_plan(state)))
        self.assertFalse(output_issue("00123", quote, execution_plan(state)))


class GraphFormatValidation(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_both_directors_repair_before_assembly_even_with_a_free_text_plan(self):
        question = "The gate identifier is 07. Return exactly two digits."
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.replies = [plan(output_contract=dict(kind="literal", requirements=["two digits"])),
                                action("evaluate", text="Seven"), action("evaluate", text="07")]
                agent = cls(self.client, answer_mode="direct")
                result = agent(Task("gate", question))
                self.assertFalse(self.replies)
                self.assertEqual(result.answer, "07")
                self.assertEqual(agent.last_run["format_rejections"][0]["candidate"], "Seven")
