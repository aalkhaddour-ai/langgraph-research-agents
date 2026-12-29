"""One extensible source of agent names, aliases, requirements and builders."""

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from openai import OpenAI

from .basic import BasicAgent
from .code import CodeAgent
from .llm import LLMAgent


@dataclass(frozen=True)
class AgentBuilder:
    name: str
    builder: Callable
    options: frozenset[str]
    aliases: tuple[str, ...] = ()
    services: tuple[str, ...] = ("model",)
    hosted: bool = True
    defaults: Mapping = field(default_factory=dict)


REGISTRY: dict[str, AgentBuilder] = {}
_ALIASES: dict[str, str] = {}
AGENT_NAMES = REGISTRY.keys()


def register_agent(entry: AgentBuilder):
    names = (entry.name, *entry.aliases)
    if len(set(names)) != len(names) or any(not name or name in _ALIASES for name in names):
        raise ValueError("Agent names and aliases must be unique and nonempty.")
    if set(entry.defaults) - entry.options:
        raise ValueError("An agent default must be a declared option.")
    REGISTRY[entry.name] = entry
    _ALIASES.update(dict.fromkeys(names, entry.name))


def agent_name(name: str | None) -> str:
    """Resolve a registered agent name before loading services or credentials."""
    if name is None:
        return "basic"
    if name not in _ALIASES:
        raise ValueError(f"Choose an agent from {', '.join(AGENT_NAMES)}.")
    return _ALIASES[name]


def create_agent(name: str, client: OpenAI | None = None, **options):
    """Fail before any request or credential lookup on an unsupported option."""
    entry = REGISTRY[agent_name(name)]
    if not entry.hosted and os.getenv("SPACE_ID"):
        raise ValueError(f"{entry.name} requires local Docker execution.")
    if unsupported := options.keys() - entry.options:
        raise TypeError(f"Unsupported options for {entry.name}: {', '.join(sorted(unsupported))}.")
    if client is not None:
        options["client"] = client
    return entry.builder(**{**entry.defaults, **options})


_COMMON = frozenset({"native_reasoning", "reasoning_effort", "trace", "search_provider"})
_WORKFLOW_OPTIONS = _COMMON | {
    "models", "max_calls", "timeout", "force_best_answer", "allow_code",
    "cache_dir", "answer_mode", "disabled_features",
    "profile", "budget", "default_model", "max_search_requests", "settings", "shared_settings",
    "agent_settings", "search", "execution", "model", "context", "model_factory", "search_factory", "cancellation",
}


def _basic(**options):
    """Pass only the options that the Basic agent consumes."""
    return BasicAgent(**{k: v for k, v in options.items() if k in _COMMON | {"client", "instructions"}})


register_agent(AgentBuilder("basic", _basic, _WORKFLOW_OPTIONS | {"instructions"}))
register_agent(AgentBuilder("llm", lambda **options: LLMAgent(**options), _WORKFLOW_OPTIONS,
                            services=("model", "search")))
register_agent(AgentBuilder("code", lambda **options: CodeAgent(**options), _WORKFLOW_OPTIONS,
                            hosted=False, services=("model", "search", "docker")))
