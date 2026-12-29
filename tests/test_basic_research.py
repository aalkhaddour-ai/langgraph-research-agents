"""Verify the basic graph's task boundaries and research handoff without network access."""

import os
import unittest
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage
from openai import OpenAI

from gaia_agent.agents.basic import BasicAgent
from gaia_agent.agents.basic.graph import build_basic_agent_graph
from gaia_agent.agents.research import Page, Result, WebResearch
from gaia_agent.benchmark.course import Task
from gaia_agent.models import BudgetExhausted, Models
from gaia_agent.tools.failures import ToolUnavailable


class BasicResearchTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"PYTHON_DOTENV_DISABLED": "1"}, clear=True))
        client = self.enterContext(OpenAI(
            api_key="synthetic", base_url="https://mock.invalid/v1",
            http_client=httpx.Client(transport=httpx.MockTransport(self.fail)),
        ))
        self.agent = BasicAgent(client, search_provider="public", native_reasoning=True)
        self.task = Task("id", "When did the new timetable start?")
        self.outputs = []
        self.agent.graph = build_basic_agent_graph(self.assistant, self.agent.read_pages)
        self.run_research = self.enterContext(patch.object(WebResearch, "run", autospec=True))

    def assistant(self, state):
        """Ask twice in one task, then capture the tool messages as the assistant sees them."""
        if len(state["messages"]) == 1:
            calls = [dict(id=str(i), name="web_search", args={"query": need})
                     for i, need in enumerate(["publication date", "effective date"])]
            return {"messages": [AIMessage(content="", tool_calls=calls)]}
        self.outputs.extend(state["messages"][-2:])
        return {"messages": [AIMessage(content="<answer>May</answer>")]}

    def test_share_readings_within_one_task_only(self):
        pages = [Page("https://example.org/bulletin", "Published in April.", "f1"),
                 Page("https://example.org/schedule", "Effective in May.", "f2")]
        lead = "https://example.org/archive"
        self.run_research.return_value = Result("Compare dates.", pages, [pages[0].url, lead])
        first = self.agent(self.task)
        self.agent(self.task)
        a, b, c, d = [call.args[0] for call in self.run_research.call_args_list]
        self.assertIs(a, b)
        self.assertIs(c, d)
        self.assertIsNot(a.models, c.models)
        self.assertEqual(a.models.max_calls, 50)
        self.assertNotEqual(a.store.root, c.store.root)
        self.assertEqual(a.models.search_question, self.task.question)
        self.assertEqual(a.models.search_provider, "public")
        self.assertEqual(a.models.reasoning["effort"], "low")
        self.assertIs(c.models.search_events, self.agent.search_events)
        self.assertEqual(first.sources, (pages[0].url, pages[1].url, lead))
        for page in pages:
            self.assertIn(f"{page.url}\nFinding: {page.text}", self.outputs[0].text)
        self.assertIn(f"unverified):\n{lead}", self.outputs[0].text)

    def test_outage_stops_task_and_standalone_lookups_stay_independent(self):
        self.run_research.side_effect = ToolUnavailable("web_search", "rate_limited")
        with self.assertRaises(ToolUnavailable):
            self.agent(self.task)
        with patch.object(Models, "search", return_value=("Found.", [])) as search:
            self.assertEqual(self.agent.web_search.invoke({"query": "timetable"}), "Found.")
            search.assert_called_once_with("timetable")

    def test_budget_exhaustion_gives_assistant_a_recoverable_error(self):
        self.run_research.side_effect = BudgetExhausted
        self.assertEqual(self.agent(self.task).sources, ())
        self.assertEqual(self.outputs[0].status, "error")
        self.assertIn("budget exhausted", self.outputs[0].text)
