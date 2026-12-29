"""Role-based action availability and validation at both trust boundaries."""

import json
import unittest
from types import SimpleNamespace

from openai.lib._pydantic import to_strict_json_schema
from pydantic import BaseModel

from gaia_agent.agents.code.state import Request, Research
from gaia_agent.agents.code.state import EvidenceAction as CodeRecovery
from gaia_agent.agents.llm.state import Action
from gaia_agent.agents.llm.state import EvidenceAction as DirectorRecovery
from gaia_agent.models import _result
from gaia_agent.tools.calculator import calculate
from gaia_agent.tools.capabilities import Capability, CapabilityRegistry, operation_candidate, validate_evidence_request
from gaia_agent.tools.contracts import Assignment, ResearchStep, read_only
from gaia_agent.tools.failures import ToolFailure


class DynamicActions(unittest.TestCase):
    def setUp(self):
        self.toolbox = SimpleNamespace(allow_code=True, disabled_features=set(), _dispatch=lambda *_: None)
        self.registry = CapabilityRegistry(self.toolbox)

    def test_strict_envelope_has_only_applicable_fields(self):
        schema = self.registry.schema(Action)
        wire = to_strict_json_schema(schema)
        self.assertEqual(list(wire["properties"]), ["step"])
        for variant in ("Use_finish", "Use_evaluate"):
            proposal = wire["$defs"][variant]
            self.assertEqual(set(proposal["properties"]), {"action", "text", "conclusion"})
            self.assertEqual(set(proposal["required"]), set(proposal["properties"]))
        for name, step in schema.variants.items():
            self.assertEqual("conclusion" in step.model_fields, name in {"finish", "evaluate"})
        for unexpected in ({"source": "file_fake"}, {"video": None}, {"offset": 1}):
            with self.assertRaises(ValueError):
                schema(step={"action": "finish", "text": "27", **unexpected})
        with self.assertRaises(ValueError):
            schema(step={"action": "read_file", "source": "file", "offset": -1})

    def test_both_agents_state_the_basis_before_the_answer(self):
        for role in (Action, Research):
            wire = to_strict_json_schema(self.registry.schema(role))
            for name in ("Use_evaluate", "Use_finish"):
                if name in wire["$defs"]:
                    fields = list(wire["$defs"][name]["properties"])
                    self.assertLess(fields.index("conclusion"), fields.index("text"))
            support = list(wire["$defs"]["InvestigationConclusion"]["properties"])
            self.assertLess(support.index("supporting_observations"), support.index("justification"))

    def test_shared_arguments_keep_distinct_permissions_and_scope(self):
        schema = self.registry.schema(Action)
        self.assertIs(schema.variants["read_document"], schema.variants["analyze_image"])
        self.assertIsNot(schema.variants["calculate"], schema.variants["search_evidence"])
        self.assertIsNot(schema.variants["read_document"], schema.variants["analyze_video"])
        self.toolbox.disabled_features.add("read_document")
        limited = self.registry.schema(Action)
        self.assertNotIn('"read_document"', json.dumps(to_strict_json_schema(limited)))
        with self.assertRaises(ValueError):
            limited(step={"action": "read_document", "source": "file_a", "text": "Question"})
        image = limited(step={"action": "analyze_image", "source": "file_b", "text": "Question"})
        self.assertEqual(self.registry.authorize(image).name, "analyze_image")

    def test_mixed_media_role_and_disabled_permissions(self):
        for role in (Action, Research, ResearchStep):
            schema = self.registry.schema(role)
            self.assertTrue({"read_document", "analyze_image", "analyze_audio", "analyze_video"} <= schema.variants.keys())
            self.assertEqual("finish" in schema.variants, role is Action)
            self.assertEqual("compute" in schema.variants, role is not ResearchStep)
            self.assertEqual("execute_python" in schema.variants, role is not Research)
        stale = self.registry.schema(Action)(step=dict(action="reset_environment"))
        self.toolbox.allow_code = False
        self.toolbox.disabled_features.add("video")
        self.assertFalse({"reset_environment", "compute", "execute_python", "analyze_video"} &
                         self.registry.schema(Action).variants.keys())
        with self.assertRaises(ToolFailure):
            self.registry.authorize(stale)

    def test_only_calculate_requires_an_arithmetic_expression(self):
        instruction = "Compare the bids and find the least expensive option."
        for role in (Action, Research, ResearchStep):
            with self.subTest(role=role):
                schema = self.registry.schema(role)
                self.assertIsNot(schema.variants["calculate"], schema.variants["web_search"])
                wire = to_strict_json_schema(schema)["$defs"]
                field = wire["Use_calculate"]["properties"]["text"]
                self.assertIn("pattern", field)
                self.assertNotIn("pattern", wire["Use_web_search"]["properties"]["text"])
                query = schema(step={"action": "web_search", "text": instruction})
                self.assertEqual(query.text, instruction)
                for prose in (instruction, "costs = 10 + 3", "7 * 9 = 63", "6 ÷ 3 apples"):
                    with self.assertRaises(ValueError):
                        schema(step={"action": "calculate", "text": prose})
                for expression, expected in (("round(−10.5, 0)", "-11"), ("round_even(5 ÷ 2, 0)", "2"),
                                             ("(2.75 + .25) × 4", "12")):
                    step = schema(step={"action": "calculate", "text": expression})
                    self.assertEqual(calculate(step.text), expected)
                # The tool must still check syntax and semantics after the lexical guard.
                malformed = schema(step={"action": "calculate", "text": "4 ** 3"})
                with self.assertRaises(ValueError):
                    calculate(malformed.text)

    def test_new_registry_entry_is_selectable_and_checked_on_dispatch(self):
        class Inspect(BaseModel):
            sheet: str

        enabled = True
        self.registry.register(Capability("sheet_label", "Get a sheet label", Inspect,
                                         lambda action, memory: action.sheet, available=lambda: enabled,
                                         roles=("director",)))
        self.assertIn("sheet_label", self.registry.catalog())
        self.assertNotIn("sheet_label", self.registry.schema(ResearchStep).variants)
        schema = self.registry.schema(Action)
        answer = schema(step={"action": "sheet_label", "sheet": "July"})
        self.assertEqual(self.registry.authorize(answer).handler(answer, None), "July")
        with self.assertRaises(ValueError):
            schema(step={"action": "sheet_label", "sheet": "July", "text": "undeclared"})
        enabled = False
        with self.assertRaises(ToolFailure):
            self.registry.authorize(answer)

    def test_recovery_actions_preserve_role_permissions(self):
        limited = self.registry.schema(read_only(ResearchStep))
        self.assertEqual(limited.caller_role, "delegated_researcher")
        for kind, role in [(CodeRecovery, "researcher"), (DirectorRecovery, "director")]:
            with self.subTest(role=role):
                schema = self.registry.schema(kind)
                self.assertEqual(schema.caller_role, role)
                self.assertEqual(self.registry.schema(read_only(kind)).caller_role, role)
                self.assertIn("blocked", schema.variants)
                self.assertFalse({"evaluate", "done", "finish"} & schema.variants.keys())
                self.assertEqual("execute_python" in schema.variants, role == "director")
                self.assertEqual("investigate" in schema.variants, role == "director")

    def test_only_final_action_can_select_a_registered_tool(self):
        schema = self.registry.schema(Action)
        def message(name, phase="commentary", status="completed", **fields):
            return dict(type="message", role="assistant", phase=phase, status=status,
                        content=[dict(type="output_text", text=json.dumps({"step": {"action": name, **fields}}))])
        messages = [message("calculate", status="incomplete", text="5+4"), message("read_file"),
                    message("web_search", text="public holidays"), message("reset_environment"),
                    message("finish", "final_answer", text="sample")]
        self.assertEqual(_result(dict(status="completed", output=messages), schema).action, "finish")
        messages[-1] = message("web_search", "final_answer", text="bank holidays")
        self.assertEqual(_result(dict(status="completed", output=messages), schema).text, "bank holidays")
        messages[-1]["status"] = "incomplete"
        with self.assertRaises(ValueError):
            _result(dict(status="completed", output=messages), schema)

    def test_sandbox_requests_cannot_delegate_execute_or_provision(self):
        for name in ("compute", "install_packages", "investigate", "done", "execute_python"):
            with self.assertRaises(ValueError):
                validate_evidence_request(Request(action=name))
        with self.assertRaises(ToolFailure):
            validate_evidence_request(Request(action="read_file", source="file_x", package="pypdf"))
        validate_evidence_request(Request(action="read_file", source="file_x", offset=8))

    def test_calculation_candidates_preserve_the_assigned_scope(self):
        schema = self.registry.schema(Action)
        result = SimpleNamespace(failed=False, provenance={}, text="6", observation_ids=["e1"], tool="calculate")
        step = schema(step=dict(action="calculate", text="2+4"))
        self.assertIsNone(operation_candidate(step, result))
        for scope in ("question", "research"):
            assignment = Assignment(scope=scope, target="Total credit?")
            scoped = step.model_copy(update={"assignment": assignment})
            candidate = operation_candidate(scoped, result)
            self.assertEqual((candidate.answer, candidate.assignment, candidate.references), ("6", assignment, ["e1"]))

    def test_strict_provider_schema_excludes_non_null_defaults(self):
        from gaia_agent.agents.contracts import Assessment
        from gaia_agent.agents.planning import Method, planner_schema
        from gaia_agent.agents.review.obligations import semantic_schema

        def check(value):
            if isinstance(value, dict):
                self.assertIsNone(value.get("default"))
                for item in value.values():
                    check(item)
            elif isinstance(value, list):
                for item in value:
                    check(item)

        for schema in (self.registry.schema(Action), planner_schema(), Method, Assessment,
                       semantic_schema(Assessment, {"proof", "guarantee", "arithmetic", "ranking"})):
            with self.subTest(schema=schema.__name__):
                check(to_strict_json_schema(schema))

    def test_custom_capability_runs_via_toolbox_and_rechecks_role(self):
        from unittest.mock import Mock
        from gaia_agent.memory import EvidenceStore
        from gaia_agent.memory.working_memory import WorkingMemory
        from gaia_agent.tools.toolbox import Toolbox

        class Inspect(BaseModel):
            sheet: str

        memory = WorkingMemory()
        tools = Toolbox(EvidenceStore(), Mock(), True)
        handler = Mock(side_effect=lambda step, _: ("Sheet " + step.sheet, [], []))
        tools.capabilities.register(Capability("sheet_label", "Get a sheet label", Inspect,
                                              handler, roles=("researcher",)))
        self.assertNotIn("sheet_label", tools.capabilities.schema(Action).variants)
        step = tools.capabilities.schema(Research)(step=dict(action="sheet_label", sheet="July"))
        result = tools.run(step, memory)
        self.assertFalse(result.failed, result)
        self.assertEqual(result.text, "Sheet July")
        self.assertEqual(len(result.observation_ids), 1)
        handler.assert_called_once()

    def test_strict_nested_arguments_and_read_only_video(self):
        strategy = dict(inputs="array", algorithm="sort", validation="compare", capabilities=[])
        schema = self.registry.schema(Action)
        with self.assertRaises(ValueError):
            schema(step=dict(action="compute", text="sort", method=dict(strategy, proof_required=True)))
        with self.assertRaises(ValueError):
            schema(step=dict(action="analyze_video", source="file_x", text="Read", video=dict(
                mode="visual", start=0, fps=1, unexpected=True)))
        self.toolbox.allow_code = False
        variants = self.registry.schema(Action).variants
        self.assertIn("analyze_video", variants)
        self.assertNotIn("measurement", variants["analyze_video"].model_fields)
        self.assertNotIn("measurement", self.registry.catalog())
