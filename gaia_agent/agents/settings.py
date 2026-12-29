"""Merge experiment and invocation settings before constructing services."""

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .. import config
from ..memory import ContextConfig
from ..budget import BudgetProfile, PROFILES, required_calls
from .answer_selection import DEFAULT_ANSWER_MODE, AnswerMode


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class RoleSettings(Settings):
    """Overrides for one model role. Explicit effort includes the option to disable reasoning."""

    model: str | None = Field(default=None, min_length=1)
    reasoning_effort: str | None = None
    verbosity: Literal["low", "medium", "high"] | None = None
    max_output_tokens: int | None = Field(default=None, ge=16)

    @model_validator(mode="after")
    def check_options(self):
        if not self.model_dump(exclude_none=True):
            raise ValueError("Supply at least one role setting.")
        return self


def _role_options(setting: str | RoleSettings | dict) -> dict:
    if isinstance(setting, str):
        return {"model": setting}
    return RoleSettings.model_validate(setting).model_dump(exclude_none=True)


def _role_items(mapping: dict):
    if not isinstance(mapping, dict) or not all(isinstance(role, str) for role in mapping):
        raise ValueError("Supply model roles as a dictionary keyed by role name.")
    return mapping.items()


def _merge_roles(existing: dict, overrides: list[tuple]) -> None:
    """Merge fields across layers and reject duplicate roles in the same layer."""
    seen = set()
    for role, setting in overrides:
        if role in seen:
            raise ValueError(f"Conflicting settings for model role {role!r}.")
        seen.add(role)
        if role in existing:
            previous = existing[role]
            if not (isinstance(previous, str) and isinstance(setting, str)):
                setting = _role_options(previous) | _role_options(setting)
        existing[role] = setting


class ModelConfig(Settings):
    default: str = Field(default_factory=config.model_name, min_length=1)
    roles: dict[str, str | RoleSettings] = Field(default_factory=dict)
    native_reasoning: bool = False
    reasoning_effort: str = "low"

    def resolved_roles(self) -> dict[str, dict]:
        """Expand only configured roles. The final decision can override any director setting."""
        resolved = {}
        for role, setting in self.roles.items():
            if role not in config.MODEL_ROLES:
                raise ValueError(f"Unknown model role {role!r}.")
            resolved[role] = _role_options(setting)
        if "director" in resolved:
            resolved["final_decision"] = resolved["director"] | resolved.get("final_decision", {})
        return resolved

    @model_validator(mode="after")
    def check_models(self):
        default_effort = self.reasoning_effort if self.native_reasoning else "none"
        for role, values in {"default": {}, **self.resolved_roles()}.items():
            name = values.get("model", self.default)
            if not name.strip() or name != name.strip():
                raise ValueError("Supply a model name without surrounding spaces.")
            if role == "transcription":
                if values.keys() != {"model"}:
                    raise ValueError("Transcription accepts only a speech model name.")
                continue
            effort = values.get("reasoning_effort", default_effort)
            config.reasoning_options(effort != "none", effort, model=name)
            if name.startswith(("gpt-4", "gpt-3")) and "verbosity" in values:
                raise ValueError(f"Unsupported text verbosity for {name}.")
            if name.startswith(("gpt-5.", "gpt-6.2-sol")) and values.get("max_output_tokens", 0) > 128_000:
                raise ValueError(f"Output allowance exceeds 128000 tokens for {name}.")
        return self


class SearchConfig(Settings):
    provider: str = Field(default_factory=config.search_provider)
    allowance: int | None = Field(default=None, ge=0)
    fallback: bool = True
    matched: bool = False

    @model_validator(mode="after")
    def check_provider(self):
        config.search_provider(self.provider)
        return self


class ExecutionPolicy(Settings):
    allow_code: bool = True
    force_best_answer: bool = True
    answer_mode: AnswerMode = Field(
        default_factory=lambda policy: DEFAULT_ANSWER_MODE if policy["force_best_answer"] else "review"
    )

    @model_validator(mode="after")
    def check_review(self):
        if not self.force_best_answer and self.answer_mode != "review":
            raise ValueError("Requiring a verified answer conflicts with disabling answer verification.")
        return self


class AgentConfig(Settings):
    context: ContextConfig = Field(default_factory=ContextConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    execution: ExecutionPolicy = Field(default_factory=ExecutionPolicy)
    profile: str = "low"
    budget: BudgetProfile = Field(default_factory=BudgetProfile)

    @model_validator(mode="before")
    @classmethod
    def apply_profile(cls, settings):
        """A named profile has the same defaults in direct and layered construction."""
        if not isinstance(settings, dict):
            return settings
        name = settings.get("profile", "low")
        if name == "custom" and "budget" in settings:
            return settings
        if not isinstance(name, str) or name not in PROFILES:
            raise ValueError(f"Unknown profile. Choose from {', '.join(PROFILES)}.")
        budget = settings.get("budget", {})
        if isinstance(budget, dict):
            return dict(settings, budget=PROFILES[name].model_dump() | budget)
        return settings

    @model_validator(mode="after")
    def check_minimum(self):
        policy = self.execution
        minimum = required_calls(policy.answer_mode, fallback=policy.force_best_answer)
        if self.budget.max_calls is not None and self.budget.max_calls < minimum:
            raise ValueError(f"{policy.answer_mode} mode requires at least {minimum} model calls.")
        return self

    def _overrides(self):
        """Keep saved overrides when a later invocation selects another profile."""
        layer = self.model_dump()
        if "answer_mode" not in self.execution.model_fields_set:
            layer["execution"].pop("answer_mode")
        if self.profile == "custom":
            layer["profile"] = self.budget
            layer.pop("budget")
        else:
            preset = PROFILES[self.profile].model_dump()
            layer["budget"] = {k: v for k, v in layer["budget"].items() if v != preset[k]}
        return layer

    @classmethod
    def resolve(cls, *layers, profile=None, **explicit):
        """Choose the profile first, then merge shared, agent and invocation overrides."""
        layers = tuple(layer._overrides() if isinstance(layer, cls) else layer or {} for layer in layers)
        if profile is None:
            profile = next((layer["profile"] for layer in reversed(layers) if "profile" in layer), "low")
        if isinstance(profile, BudgetProfile):
            selected, name = profile, "custom"
        elif isinstance(profile, str) and profile in PROFILES:
            selected, name = PROFILES[profile], profile
        else:
            raise ValueError(f"Unknown profile. Choose from {', '.join(PROFILES)}.")
        # A caller can override an environment model or supply its required effort.
        # Validate the selected combination after merging all layers.
        defaults = dict(model=ModelConfig.model_construct().model_dump(), search=SearchConfig().model_dump(),
                        execution=ExecutionPolicy().model_dump(), budget=selected.model_dump())
        context = ContextConfig()
        keys = dict(models=("model", "roles"), default_model=("model", "default"),
                    search_provider=("search", "provider"), max_search_requests=("search", "allowance"))
        for section, values in defaults.items():
            keys.update({key: (section, key) for key in values})
        # Select the implicit mode only after merging the verification requirement.
        defaults["execution"].pop("answer_mode")
        for layer in (*layers, explicit):
            role_settings = []
            for key, value in layer.items():
                if key == "context":
                    context = value if isinstance(value, ContextConfig) else ContextConfig(**value)
                elif key == "profile":
                    continue
                elif key in defaults:
                    if isinstance(value, ExecutionPolicy):
                        values = value.model_dump(exclude_unset=True)
                    else:
                        values = value.model_dump() if isinstance(value, BaseModel) else value
                    for field, setting in values.items():
                        if key == "model" and field == "roles":
                            role_settings.extend(_role_items(setting))
                        else:
                            defaults[key][field] = setting
                elif key in keys:
                    section, field = keys[key]
                    if field == "roles":
                        role_settings.extend(_role_items(value))
                    else:
                        defaults[section][field] = value
                else:
                    raise TypeError(f"Unsupported option {key!r}.")
            _merge_roles(defaults["model"]["roles"], role_settings)
        if os.getenv("SPACE_ID"):
            defaults["execution"]["allow_code"] = False
        return cls(profile=name, context=context, **defaults)

    def effective(self) -> dict:
        """Serialize public preferences only. Never include a service or credential."""
        result = self.model_dump()
        result["model"] = self.model.model_dump(exclude_none=True)
        result["budget"]["recursion_limit"] = self.budget.recursion_limit
        if not self.model.native_reasoning:
            result["model"]["reasoning_effort"] = "none"
        return result
