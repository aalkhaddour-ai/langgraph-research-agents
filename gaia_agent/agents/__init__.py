"""Solvers with the same Task to Prediction interface and independent graphs."""

from .contracts import Agent, Prediction
from .basic import BasicAgent
from .llm import LLMAgent
from .code import CodeAgent, replay
from .factory import create_agent

__all__ = ["Agent", "Prediction", "BasicAgent", "LLMAgent", "CodeAgent", "create_agent", "replay"]
