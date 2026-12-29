"""Count decisions use source units, complete coverage and independent agreement."""

import json
import unittest
from unittest.mock import Mock, patch

from gaia_agent import CodeAgent, LLMAgent
from gaia_agent.agents.code.controller import CodeAgentController
from gaia_agent.agents.code.state import Output
from gaia_agent.agents.planning import Plan
from tests.planning_fixture import configured_recording
from gaia_agent.agents.review import CountAudit, assess
from gaia_agent.memory import EvidenceStore
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.documents import unit_inventory
from gaia_agent.tools.toolbox import Toolbox
from tests.test_code_agent import check, plan, program
from tests.test_documents import sample_pdf
from tests.test_office_documents import deck, package


class CountInventoryTests(unittest.TestCase):
    def setUp(self):
        self.store = EvidenceStore()
        self.models = Mock(calls=0, max_calls=20)
        self.tools = Toolbox(self.store, self.models, True)
        self.memory = WorkingMemory()
        self.question = "How many slides refer to a tree?"

    def test_extract_real_units_including_blanks_and_quoted_newlines(self):
        parts = deck()
        parts["ppt/slides/slide1.xml"] = "<sld/>"
        slides = self.store.put("test.pptx", package(parts))
        rows = self.store.put("test.csv", 'title,cost\n"A\nB",3\n\nX,4')
        pages = self.store.put("test.pdf", sample_pdf())
        lines = self.store.put("a.txt", "a\n\na")
        self.assertEqual(json.loads(unit_inventory(self.store, slides, "slide")),
                         {"Slide 1": "Orders\nElm | 14", "Slide 2": ""})
        self.assertEqual(json.loads(unit_inventory(self.store, rows, "row")),
                         {"Row 1": "title | cost", "Row 2": "A B | 3", "Row 3": "", "Row 4": "X | 4"})
        self.assertEqual(json.loads(unit_inventory(self.store, pages, "page")), {"Page 1": "Blue sky"})
        self.assertEqual(json.loads(unit_inventory(self.store, lines, "line")), {"Line 1": "a", "Line 2": "", "Line 3": "a"})

    def test_supplied_items_require_no_reader_and_retain_duplicate_names(self):
        items = ["7", "12", "7"]
        candidate = Plan(**plan(), answer_type="count", selection_inputs=items,
                         selection_rule="Is this value odd?")
        state = dict(question="How many are odd among 7, 12, 7?", memory=self.memory, attempts=[], steps=0)
        saved = configured_recording(candidate, state, self.tools)
        self.assertEqual(saved["selection_inputs"], items)
        self.assertNotIn("first_lookup", saved)
        controller = CodeAgentController(self.models, self.tools)
        controller.selection_proposal = "7"  # This is a proposed number, never a membership claim.
        rows = [dict(item=item, included=int(item) % 2 == 1, basis="parity") for item in items]
        result = Output(answer="2", facts={"classifications": rows})
        self.assertEqual(controller._selection({"plan": saved}, result), result)
        result.answer = "1"
        self.assertTrue(controller._selection({"plan": saved}, result).problem)
        self.models.structured.assert_not_called()

    def test_inventory_requires_an_explicit_unit_and_enabled_classification(self):
        state = dict(question=self.question, attachment=self.store.put("test.pptx", package(deck())).summary(),
                     memory=self.memory, attempts=[], steps=0)
        for unit, disabled in ((None, ()), ("slide", ("classification",))):
            self.tools.disabled_features = disabled
            candidate = Plan(**plan("inspect"), answer_type="count", selection_unit=unit)
            saved = configured_recording(candidate, state, self.tools)
            self.assertNotIn("selection_unit", saved)
            self.assertNotIn("first_lookup", saved)
            self.assertIsNone(self.tools.selection_request)
        self.assertEqual(self.memory.entries, [])

    def test_approval_requires_all_flags_and_their_exact_sum(self):
        rows = [dict(item=v, included=i == 0, basis="device type") for i, v in enumerate(["pen", "case"])]
        contract = dict(selection_inputs=["pen", "case"], answer_type="count")
        snapshot = dict(question="How many of pen and case are writing implements?", evidence=[], candidate="0",
                        references=[], facts=dict(classifications=rows), code="program")
        self.models.structured.return_value = CountAudit(
            classifications=rows, supporting_evidence=[], gaps="")
        self.assertEqual(assess(self.models, "", snapshot, None, contract).objection, "conflict")
        snapshot["candidate"] = "1"
        result = assess(self.models, "", snapshot, None, contract)
        self.assertTrue(result.sufficient)
        self.assertEqual(result.derived_answer, "1")
        rows.pop()
        self.assertEqual(assess(self.models, "", snapshot, None, contract).objection, "coverage")
        self.models.structured.reset_mock()
        contract.update(selection_unit="line", selection_source="e1")
        snapshot["evidence"] = [dict(id="e1", partial=True, provenance=dict(
            inventory=dict(unit="line", items=contract["selection_inputs"])))]
        self.assertEqual(assess(self.models, "", snapshot, None, contract).objection, "coverage")
        self.models.structured.assert_not_called()

    def test_both_agents_extract_then_classify_without_a_reader_guess(self):
        for agent in (CodeAgent, LLMAgent):
            with self.subTest(agent=agent.__name__), patch("gaia_agent.agents.code.controller.PythonWorkspace") as workspace:
                workspace.return_value.run.side_effect = self.fake_run
                self.check_graph(agent)

    def fake_run(self, code, files):
        inputs = json.loads(files["inputs.json"])
        self.assertEqual(inputs["selection_inputs"], ["Slide 1", "Slide 2"])
        self.assertNotIn("plan", inputs)
        observation = inputs["observations"][0]
        self.assertEqual(observation["id"], "e1")
        self.assertIn("Elm", json.loads(observation["text"])["Slide 1"])
        return json.dumps(dict(answer="1", evidence=["e1"], facts=dict(classifications=self.rows)))

    def check_graph(self, agent):
        """One synthetic plan requests a complete extraction in each real workflow."""
        item = self.store.put("tree.pptx", package(deck()))
        self.rows = [dict(item="Slide 1", included=True, basis="elm"),
                     dict(item="Slide 2", included=False, basis="closing")]
        state = dict(question=self.question, attachment=item.summary(), memory=WorkingMemory(), attempts=[], steps=0)
        calls = []

        def model(role, instructions, context, schema):
            calls.append(role)
            if role == "planner":
                return schema(**plan("inspect"), answer_type=dict(kind="count", selection_unit="slide",
                              count_label="slides"), selection_rule="Refers to a tree species.")
            if role in {"director", "researcher"}:
                if context["last_operation"]["tool"] == "execute_python":
                    self.assertEqual(context["last_operation"]["result"], "1")
                    return schema(action="evaluate", text="1", source="", offset=0, video=None)
                return schema(action="compute", text="Classify every slide", source="", offset=0, video=None)
            if role == "code_writer":
                self.assertEqual(context["selection_inputs"], ["Slide 1", "Slide 2"])
                self.assertEqual(context["selection_source"], "e1")
                return schema(**program("""import json
source = inputs["observations"][0]
units = json.loads(source["text"])
rows = [dict(item=k, included="Elm" in v, basis=v) for k,v in units.items()]
return answer(sum(row["included"] for row in rows), [source["id"]], {"classifications": rows})"""))
            if role == "program_reviewer":
                return schema(**check())
            self.assertEqual(role, "answer_evaluator")
            self.assertNotIn("candidate", context)
            self.assertNotIn("facts", context)
            self.assertEqual([e["id"] for e in context["evidence"]], ["e1"])
            self.assertIn("Elm", context["evidence"][0]["text"])
            self.assertNotIn("derived_answer", schema.model_fields)
            return schema(classifications=self.rows, supporting_evidence=["e1"], gaps="")

        self.models.structured.side_effect = model
        tools = Toolbox(self.store, self.models, True, question=self.question)
        result = agent(client=Mock(), answer_mode="review").solve(state, self.models, tools)
        self.assertTrue(result["verified"])
        self.assertEqual(result["answer"], "1")
        decision = "director" if agent is LLMAgent else "researcher"
        self.assertEqual(calls, ["planner", decision, "code_writer", "program_reviewer", decision, "answer_evaluator"])
        self.models.ask.assert_not_called()
