"""Run a Python-directed investigation with disposable, task-local dependencies."""

from ..runtime import BaseWorkflowAgent
from ..workflow import invoke_workflow
from .graph import build_code_agent_graph
from .controller import CodeAgentController


class CodeAgent(BaseWorkflowAgent):
    """Write and review Python that can ask for more evidence between executions."""

    def solve(self, initial, models, toolbox):
        """Bound graph transitions for both rejected drafts and actual executions."""
        if not toolbox.allow_code:
            raise ValueError("CodeAgent requires local Docker execution to be enabled.")
        controller = CodeAgentController(models, toolbox, force_best_answer=self.force_best_answer,
                                         trace=self.trace, answer_mode=self.answer_mode)
        try:
            result = invoke_workflow(build_code_agent_graph, controller, initial, answer_mode=self.answer_mode)
            return dict(**result, plans=controller.plans, programs=controller.programs, executions=controller.executions,
                        reviews=controller.snapshots, decision_context=controller.decision_context,
                        replay_data=controller.recording)
        finally:
            controller.workspace.close()


def replay(run: dict) -> dict:
    """Rerun the recorded computations with frozen inputs and no external calls."""
    if not run.get("replay_data"):
        raise ValueError("Supply a completed CodeAgent investigation.")
    return run["replay_data"].replay()
