"""Use fake services and clocks to distinguish missing evidence from an interrupted trial."""

import json
import unittest
from unittest.mock import Mock, call, patch

import httpx
from openai import APITimeoutError

from gaia_agent import CodeAgent, LLMAgent
from gaia_agent.agents.planning import Plan
from gaia_agent.benchmark.course import Task
from gaia_agent.benchmark.live_search import search
from gaia_agent.memory import EvidenceStore
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.models import Models
from gaia_agent.tools.contracts import ResearchStep
from gaia_agent.tools.failures import ToolFailure, ToolUnavailable
from gaia_agent.tools.toolbox import Toolbox
from gaia_agent.tools.retrieval import retrieve
from gaia_agent.tools.sources import _retry_once
from tests.search_fixture import single_lookup


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.sleep = self.enterContext(patch("gaia_agent.tools.retrieval.sleep"))
        self.models = Models(None, "test", {}, False, 20, 300)
        self.tools = Toolbox(EvidenceStore(), self.models, False)
        self.memory = WorkingMemory()
        self.lookup = ResearchStep(action="web_search", source="", text="public catalog",
                                   video=None, offset=0)

    def test_interruption_can_repeat_but_success_cannot(self):
        failure = ToolFailure("rate_limited", "Busy", retryable=True, retry_after=14)
        self.models.search = Mock(side_effect=[failure, ("Item", ["https://example.org/item"])])
        first = self.tools.run(self.lookup, self.memory)
        self.assertEqual((first.id, first.text), ("e1", "Item"))
        self.sleep.assert_called_once_with(14)
        self.assertEqual(self.tools.searches, ["public catalog"])
        self.assertEqual(self.tools.run(self.lookup, self.memory).error["code"], "duplicate")
        self.assertEqual(self.models.search.call_count, 2)

    @single_lookup()
    def test_no_final_guess_on_persistent_outage_in_either_graph(self):
        """One planner call, no search evidence, no answer, even with force_best_answer."""
        plan = Plan(understanding=dict(domains=["Records"], goal="Find an entry", terms=[],
                                      constraints=[], missing=["entry"]),
                    objective="Check catalog", difficulty="simple", approach="research",
                    actions=4, first_lookup=self.lookup)
        for agent_class in (LLMAgent, CodeAgent):
            outage = ToolFailure("network_error", "Private provider data", retryable=True)
            with (self.subTest(agent=agent_class.__name__),
                  patch.object(Models, "structured", return_value=plan) as llm,
                  patch.object(Models, "search", side_effect=outage) as lookup):
                agent = agent_class(Mock(), force_best_answer=True)
                with self.assertRaises(ToolUnavailable) as stopped:
                    agent(Task("fiction", "Which entry is current?"))
                self.assertEqual((lookup.call_count, stopped.exception.attempts), (3, 3))
                self.assertNotIn("Private", str(stopped.exception))
                self.assertEqual(llm.call_count, 1)
                self.assertEqual(llm.call_args.args[0], "planner")
                self.assertNotIn("read_limits", llm.call_args.args[2])
                self.assertIsNone(agent.last_run)
                self.assertEqual(self.sleep.call_args_list, [call(1), call(2)])
                self.sleep.reset_mock()

    def test_missing_page_and_single_private_url_can_be_replanned(self):
        for status, code in ((404, "not_found"), (410, "not_found"), (403, "access_denied")):
            step = self.lookup.model_copy(update=dict(action="retrieve_webpage",
                                                      source=f"https://example.org/{status}"))
            with patch("gaia_agent.tools.sources.fetch_url",
                       side_effect=ToolFailure(code, "Unavailable", http_status=status)) as fetch:
                self.assertEqual(self.tools.run(step, self.memory).error["code"], code)
                self.assertEqual(self.tools.run(step, self.memory).error["code"], "duplicate")
                fetch.assert_called_once()
        self.sleep.assert_not_called()

    def test_long_delay_or_service_refusal_cannot_spend_the_budget(self):
        for code, wait in (("rate_limited", 3600), ("search_auth", None), ("service_denied", None)):
            fn = Mock(side_effect=ToolFailure(code, "Private", retry_after=wait))
            with self.assertRaises(ToolUnavailable):
                retrieve("web_search", fn, models=self.models)
            fn.assert_called_once()
        self.models.deadline = 0
        with self.assertRaises(ToolUnavailable):
            retrieve("web_search", Mock(side_effect=ToolFailure("rate_limited", "Wait")), models=self.models)
        self.sleep.assert_not_called()

    def test_hosted_timeout_does_not_trigger_final_decision(self):
        problem = APITimeoutError(request=httpx.Request("GET", "https://example.org"))
        operation = Mock(side_effect=[problem, "recovered"])
        self.assertEqual(retrieve("web_search", operation, models=self.models), "recovered")
        self.assertEqual(self.models.tool_retries[0]["code"], "network_error")

    @patch("gaia_agent.tools.webpage.download")
    def test_revision_retries_same_date_and_caches_only_success(self, fetch):
        """A throttle can arrive as either an HTTP error or a MediaWiki JSON response."""
        step = self.lookup.model_copy(update=dict(action="read_wikipedia", as_of="2021-12-31",
                                                  source="https://en.wikipedia.org/wiki/Violin"))
        row = dict(revid=12, timestamp="2021-10-01T10:00:00Z", slots={"main": {"content": "Sample."}})
        page = dict(ns=0, title="Violin", revisions=[row])
        fetch.side_effect = [
            ToolFailure("rate_limited", "Busy", retryable=True, http_status=429, retry_after=12),
            (b'{"error":{"code":"ratelimited"}}', "api.php", "application/json"),
            (json.dumps({"query": {"pages": [page]}}).encode(), "api.php", "application/json"),
        ]
        self.models.ask = Mock(return_value="One entry.")
        self.assertTrue(self.tools.run(step, self.memory).evidence)
        self.assertEqual(len({c.args[0] for c in fetch.call_args_list}), 1)
        self.assertIn("rvstart=2021-12-31", fetch.call_args.args[0])
        self.assertEqual(self.sleep.call_args_list, [call(12), call(10)])
        self.assertEqual(self.tools.run(step, self.memory).error["code"], "duplicate")
        self.models.ask.assert_called_once()
        self.assertEqual(fetch.call_count, 3)

    @patch("gaia_agent.benchmark.live_search.download")
    def test_retry_uses_the_recovering_index_only(self, fetch):
        events = []
        fetch.side_effect = [
            ToolFailure("access_denied", "Denied", http_status=403),
            ToolFailure("rate_limited", "Slow down", http_status=429, retry_after=12),
            (b"<rss><channel><item><link>https://example.org/a</link><title>Catalog</title>"
             b"</item></channel></rss>", "", "text/xml"),
        ]
        _, urls = retrieve("web_search", lambda: search("catalog site:example.org", events=events))
        self.assertEqual(urls, ["https://example.org/a"])
        self.assertEqual([e["provider"] for e in events], ["duckduckgo", "bing", "bing"])
        self.sleep.assert_called_once_with(12)

    def test_standalone_download_retry_does_not_multiply_the_tool_budget(self):
        operation = Mock(side_effect=ToolFailure("network_error", "Offline", retryable=True))
        with self.assertRaises(ToolUnavailable):
            retrieve("acquire_resource", lambda: _retry_once(operation))
        self.assertEqual(operation.call_count, 3)
