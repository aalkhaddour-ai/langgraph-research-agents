"""Language-driven search and independent assessment."""

from ..runtime import BaseWorkflowAgent
from ..workflow import invoke_workflow
from .graph import build_llm_agent_graph
from .controller import LLMAgentController


class LLMAgent(BaseWorkflowAgent):
    """A model chooses the next action after each observation or assessment."""

    def solve(self, initial, models, toolbox):
        """Create a fresh per-question controller while reusing the supplied evidence store."""
        controller = LLMAgentController(models, toolbox, force_best_answer=self.force_best_answer,
                                        trace=self.trace, answer_mode=self.answer_mode)
        try:
            final = invoke_workflow(build_llm_agent_graph, controller, initial, answer_mode=self.answer_mode)
            audit = {}
            if code_controller := controller.code_controller:
                audit.update(programs=code_controller.programs, executions=code_controller.executions,
                             replay_data=code_controller.recording)
            return dict(**final, plans=controller.plans, reviews=controller.snapshots,
                        decision_context=controller.decision_context, **audit)
        finally:
            if controller.code_controller:
                controller.code_controller.workspace.close()
