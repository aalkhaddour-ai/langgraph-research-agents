"""Exercise the migrated director path with a historical structured planner response."""

from gaia_agent.agents.planning import configure_task, execution_plan, record_plan


def configured_recording(recording, state, toolbox):
    """Validate first, then bind specialists outside the planner."""
    update = record_plan(recording, state, [])
    current = state | update
    settings = configure_task(current, toolbox)
    return execution_plan(current | settings)
