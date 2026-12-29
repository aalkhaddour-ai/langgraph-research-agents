"""Assignment restrictions apply before tool calls, including delegated work."""

import unittest
from unittest.mock import Mock

from jsonschema import Draft202012Validator
from openai.lib._pydantic import to_strict_json_schema

from gaia_agent.agents.code.state import Research
from gaia_agent.agents.delegation import assignment_for, eligible_candidate
from gaia_agent.agents.llm.state import Action
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.capabilities import CapabilityRegistry, operation_candidate
from gaia_agent.tools.contracts import Assignment, ResearchStep


class AssignmentScope(unittest.TestCase):
    def setUp(self):
        self.registry = CapabilityRegistry(Mock(allow_code=True, disabled_features=()))

    def test_strict_schema_and_parser_agree_for_each_scoped_action(self):
        examples = {
            "web_search": dict(text="fuel costs"),
            "calculate": dict(text="2+5"),
            "analyze_video": dict(text="count", source="file_example", video=None, measurement=None),
            "investigate": dict(text="check receipts", sources=[]),
            "compute": dict(text="sum inputs", method=None),
        }
        for role in (Action, Research, ResearchStep):
            schema = self.registry.schema(role)
            wire = Draft202012Validator(to_strict_json_schema(schema))
            for action, inputs in examples.items():
                if action not in schema.variants:
                    continue
                step = dict(action=action, **inputs)
                for scope in ("question", "research", "subgoal"):
                    for identifier in (None, "s1", "", "  "):
                        assignment = dict(scope=scope, subgoal_id=identifier, target="Assigned task")
                        payload = dict(step=dict(step, assignment=assignment))
                        valid = identifier == ("s1" if scope == "subgoal" else None)
                        with self.subTest(role=role.__name__, action=action, assignment=assignment):
                            self.assertEqual(wire.is_valid(payload), valid)
                            if valid:
                                self.assertEqual(schema.model_validate(payload).assignment, Assignment(**assignment))
                            else:
                                with self.assertRaises(ValueError):
                                    schema.model_validate(payload)
                self.assertTrue(wire.is_valid(dict(step=dict(step, assignment=None))))

    def test_strict_output_requires_an_explicit_id_field_but_legacy_input_may_omit_null(self):
        schema = self.registry.schema(Action)
        wire = Draft202012Validator(to_strict_json_schema(schema))
        for scope in ("question", "research", "subgoal"):
            assignment = dict(scope=scope, target="Find the maximum.")
            payload = dict(step=dict(action="calculate", text="4+9", assignment=assignment))
            self.assertFalse(wire.is_valid(payload))
            if scope == "subgoal":
                with self.assertRaises(ValueError):
                    schema.model_validate(payload)
            else:
                self.assertIsNone(schema.model_validate(payload).assignment.subgoal_id)

    def test_intermediate_results_stay_intermediate_even_when_targets_match(self):
        schema = self.registry.schema(Action)
        memory = WorkingMemory()
        item = memory.add("calculate", "7")
        result = Mock(tool="calculate", failed=False, provenance={}, text="7", observation_ids=[item.id])
        question = "What is the total?"
        state = dict(question=question, memory=memory, plan=dict(subgoals=[dict(id="s1", target=question)]))
        for scope in ("question", "subgoal", "research"):
            assignment = Assignment(scope=scope, target=question, subgoal_id="s1" if scope == "subgoal" else None)
            step = schema(step=dict(action="calculate", text="2+5", assignment=assignment))
            candidate = operation_candidate(step, result)
            self.assertEqual(eligible_candidate(state, candidate, assignment_for(step, state)),
                             "7" if scope == "question" else None)
