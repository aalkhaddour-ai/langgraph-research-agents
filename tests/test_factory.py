"""Verify the public agent selection API with offline model clients."""

import unittest

import httpx
from openai import OpenAI

from gaia_agent import BasicAgent, CodeAgent, LLMAgent, create_agent
from gaia_agent.agents.factory import agent_name


class FactoryTests(unittest.TestCase):
    """Construct real agents and check settings without sending a question."""

    def setUp(self):
        """Any model request while selecting a solver is a test failure."""
        self.client = OpenAI(
            api_key="test", base_url="https://mock.invalid/v1", max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(self.fail)),
        )
        self.addCleanup(self.client.close)

    def test_default_budget(self):
        """Both investigation graphs start with the same per-question ceiling."""
        for name in ("llm", "code"):
            self.assertEqual(create_agent(name, self.client).max_calls, 50)

    def test_select_agent_with_shared_options(self):
        """A single options dictionary works for the baseline and both investigations."""
        for name, cls in (("basic", BasicAgent), ("llm", LLMAgent), ("code", CodeAgent)):
            with self.subTest(name=name):
                solver = create_agent(
                    name, self.client, trace=True, native_reasoning=True,
                    max_calls=10, force_best_answer=False, models={},
                )
                self.assertIs(type(solver), cls)
                self.assertIs(solver.client, self.client)
                self.assertTrue(solver.trace and solver.native_reasoning)
                if name != "basic":
                    self.assertEqual(solver.max_calls, 10)
                    self.assertFalse(solver.force_best_answer)

    def test_only_registered_names_are_accepted(self):
        """Reject unregistered names and invalid options before inference."""
        self.assertEqual(agent_name(None), "basic")
        with self.assertRaisesRegex(ValueError, "Choose an agent"):
            create_agent("adaptive", self.client)
        with self.assertRaisesRegex(ValueError, "Choose an agent"):
            create_agent("unknown", self.client)
        with self.assertRaises(TypeError):
            create_agent("basic", self.client, max_call=5)
