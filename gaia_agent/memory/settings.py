"""Model request budgets, separate from the lifetime of stored evidence."""

import re
from dataclasses import dataclass, field

from ..tracing.roles import require_current_role


# Published text windows for the models used in project trials. The evidence
# ceiling is separate, and local deployments can set a smaller window.
# https://developers.openai.com/api/docs/models
_WINDOWS = {
    "gpt-5.4-mini": 400_000, "gpt-5.4-nano": 400_000,
    "gpt-5.6-luna": 1_050_000, "gpt-5.6-terra": 1_050_000, "gpt-6.2-sol": 1_050_000,
}


@dataclass(frozen=True)
class ContextConfig:
    """Targets guide expansion. Caller-supplied role and page limits remain hard."""

    role_tokens: dict[str, int] = field(default_factory=dict)
    model_tokens: dict[str, int] = field(default_factory=dict)
    default_tokens: int = 96_000
    default_capacity: int | None = None
    output_tokens: int = 8192
    adaptive: bool = True
    initial_tokens: int = 16_000
    role_targets: dict[str, int] = field(default_factory=lambda: {"planner": 8000, "final_decision": 32_000})

    def __post_init__(self):
        for role in self.role_tokens.keys() | self.role_targets.keys():
            require_current_role(role)
        if type(self.adaptive) is not bool:
            raise ValueError("Choose adaptive or fixed context allocation.")
        values = (*self.role_tokens.values(), *self.role_targets.values(), *self.model_tokens.values(),
                  self.default_tokens, self.initial_tokens, self.output_tokens)
        if self.default_capacity is not None:
            values += (self.default_capacity,)
        if any(type(value) is not int or value < 1 for value in values):
            raise ValueError("Context token budgets must be positive integers.")

    def capacity(self, model: str) -> int:
        """Bound a deployed window by the model's limit, including dated snapshots."""
        name = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model)
        configured = self.model_tokens.get(model, self.model_tokens.get(name, self.default_capacity))
        window = _WINDOWS.get(name)
        if configured and window:
            return min(configured, window)
        return configured or window or 128_000

    def target(self, role: str, ceiling: int) -> int:
        """Use a fixed ceiling only on request, never pad a small input to it."""
        if not self.adaptive:
            return ceiling
        return min(ceiling, self.role_targets.get(role, self.initial_tokens))
