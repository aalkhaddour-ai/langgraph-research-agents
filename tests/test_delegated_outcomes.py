"""A delegate can contribute evidence but has no authority to submit it."""

import unittest
from unittest.mock import Mock

from gaia_agent.agents.code.state import Output, Program, Request
from gaia_agent.agents.delegation import assignment_for, delegated_result, delegation_sources, eligible_candidate
from gaia_agent.agents.llm.state import Action
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.capabilities import CapabilityRegistry
from gaia_agent.tools.contracts import Assignment, ScopedCandidate


class DelegatedOutcomes(unittest.TestCase):
    def setUp(self):
        self.question = "What is the total credit?"
        self.target = Assignment(scope="question", target=self.question)
        self.subtask = Assignment(scope="research", target="What is the subtotal?")
        self.step = CapabilityRegistry(Mock(allow_code=True, disabled_features=())).schema(Action)
        self.memory = WorkingMemory()
        self.state = dict(question=self.question, memory=self.memory, attempts=[], plan={})

    def test_scoped_amount_cannot_finalize_a_percentage_or_pending_input(self):
        item = self.memory.add("calculate", "6", provenance={"scope": "calculation", "expression": "2+4"})
        candidate = ScopedCandidate(assignment=self.target, answer="6", references=[item.id])
        self.assertEqual(eligible_candidate(self.state, candidate, self.target), "6")
        self.assertIsNone(eligible_candidate(self.state, candidate, self.subtask))
        self.assertIsNone(eligible_candidate(self.state, None, self.target))
        for change in (dict(question="What percentage does that credit represent?"), dict(pending_program=object())):
            self.assertIsNone(eligible_candidate(self.state | change, candidate, self.target))

    def test_source_pointers_remain_ordered_and_deduplicated(self):
        refs = [dict(source="file_a", relevance="Contains exported rows."),
                dict(source="e2", relevance="Lists exclusions.")]
        step = self.step(step=dict(action="investigate", text="What rows qualify?", sources=[*refs, refs[0]]))
        self.assertEqual(delegation_sources(step), refs)
        self.assertEqual(assignment_for(step, self.state).scope, "research")

    def test_claimed_target_cannot_change_the_actual_assignment(self):
        wrong = self.target.model_copy(update={"target": "Only the subtotal"})
        step = self.step(step=dict(action="calculate", text="3+3", assignment=wrong))
        self.assertEqual(assignment_for(step, self.state).scope, "research")

    def test_audit_and_inputs_are_required_for_a_delegated_result(self):
        program = Program(code="def solve(inputs): return answer(len(inputs))", objective="Count fields", packages=[])
        controller = Mock(programs=[dict(code=program.code, review=dict(approved=True))])
        controller.recording.files = {}
        controller.audit_note.return_value = {}
        state = self.state | dict(program=program, delegated_status="need",
                                  output=Output(request=Request(action="read_file", source="file_a")))
        pending = delegated_result(state, controller, self.target)
        self.assertEqual(pending.status, "need")
        self.assertIs(pending.program, program)
        self.assertEqual(pending.request.source, "file_a")
        self.assertIsNone(pending.proof)
        state.update(delegated_status="audited", output=Output(answer="2", facts=dict(fields=2)))
        result = delegated_result(state, controller, self.target)
        self.assertEqual(result.status, "audited")
        self.assertEqual(result.proof["version"], 1)
        controller.programs[-1]["review"] = dict(approved=False, issues=["hardcoded"])
        blocked = delegated_result(state, controller, self.target)
        self.assertEqual(blocked.status, "blocked")
        self.assertIsNone(blocked.output)
        self.assertIsNone(blocked.proof)

    def test_required_program_proposal_must_be_current_scoped_and_audited(self):
        for fault in ("none", "wrong assignment", "changed answer", "blocked", "absent input"):
            with self.subTest(fault=fault):
                memory = WorkingMemory()
                state = dict(self.state, memory=memory, requirements=dict(program=True))
                source = memory.add("read_file", "2 and 4")
                proof = dict(answer="5" if fault == "changed answer" else "6", code="recorded computation",
                             assignment=(self.subtask if fault == "wrong assignment" else self.target).model_dump(),
                             audit=dict(approved=True, issues=["conflict"] if fault == "blocked" else []),
                             inputs=[source.id], bound_inputs=dict(observations=(
                                 [] if fault == "absent input" else [dict(id=source.id, revision=source.revision)])))
                item = memory.add("execute_python", "6", provenance=dict(scope="computation", computation=proof))
                candidate = ScopedCandidate(assignment=self.target, answer="6", references=[item.id])
                self.assertEqual(eligible_candidate(state, candidate, self.target), "6" if fault == "none" else None)
                memory.reject_observation(source.id, "Corrected input.")
                self.assertIsNone(eligible_candidate(state, candidate, self.target))
