"""Test Gradio callbacks with simulated Space users and no model or scoring calls."""

import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr

import app
from gaia_agent import Prediction
from gaia_agent.benchmark.course import Task
from gaia_agent.tools.failures import ToolUnavailable


@patch.dict(os.environ, OPENAI_API_KEY="test-key")
@patch.multiple(app, SPACE_ID="alice/gaia", OWNER="alice")
class AppTests(unittest.TestCase):
    """Simulate a Space owned by Alice and exercise its two buttons."""

    owner = SimpleNamespace(username="alice")

    def setUp(self):
        self.loader = self.enterContext(patch.object(app.config, "project_key", return_value=None))
        self.create_client = self.enterContext(patch.object(app.config, "create_client"))
        self.client = self.create_client.return_value.__enter__.return_value

    @patch("app.course.get_questions")
    def test_public_visitors_cannot_start_paid_runs(self, get_questions):
        """Check access before any question downloads or inference."""
        for profile in (None, SimpleNamespace(username="other")):
            with self.assertRaises(gr.Error):
                list(app.run(True, profile))
        get_questions.assert_not_called()

    @patch.dict(os.environ, GRADIO_ANALYTICS_ENABLED="False")
    @patch("app.gr.LoginButton")
    def test_agent_choices(self, login):
        """Only local browsers can select the code agent."""
        async def build():
            # Give Gradio one managed event loop for all component locks.
            return app.build_demo()

        for space, choices in (("alice/gaia", ["basic", "llm"]), ("", ["basic", "llm", "code"])):
            with self.subTest(space=space), patch.object(app, "SPACE_ID", space):
                demo = asyncio.run(build())
                selector, = [b for b in demo.blocks.values() if isinstance(b, gr.Radio)]
                self.assertEqual([value for _, value in selector.choices], choices)

    @patch("app.course.get_questions", return_value=[Task("a", "One?")])
    @patch("app.create_agent")
    def test_native_reasoning_checkbox(self, agent, questions):
        """Enable reasoning independently of the full-set checkbox."""
        agent.return_value.return_value = Prediction("1")
        list(app.run(False, self.owner, native_reasoning=True))
        agent.assert_called_once_with("basic", client=self.client, native_reasoning=True)
        self.loader.assert_not_called()

    @patch("app.course.get_questions", return_value=[Task("a", "One?")])
    @patch("app.create_agent")
    def test_llm_agent_selection(self, agent, questions):
        """Select the LLM workflow by its registered name."""
        agent.return_value.return_value = Prediction("42")
        _, rows, batch, _ = list(app.run(False, self.owner, agent="llm"))[-1]
        agent.assert_called_once_with("llm", client=self.client, native_reasoning=False)
        list(app.run(False, self.owner, False, "llm"))
        self.assertEqual(agent.call_args_list, [agent.call_args_list[0]] * 2)
        self.assertEqual(rows[0][1], "42")
        self.assertEqual(batch, [])

    @patch("app.course.get_questions")
    @patch("app.create_agent")
    def test_public_space_rejects_code_before_loading_questions(self, agent, questions):
        """Enforce the Space restriction even for a direct callback invocation."""
        with self.assertRaisesRegex(gr.Error, "local"):
            list(app.run(False, self.owner, agent="code"))
        questions.assert_not_called()
        agent.assert_not_called()

    @patch("app.save_results")
    @patch("app.course.get_questions", return_value=[Task("a", "One?")])
    @patch("app.create_agent")
    def test_local_code_agent(self, agent, questions, save_results):
        """Locally the code agent can run and save a review without submission."""
        agent.return_value.return_value = Prediction("42")
        with patch.object(app, "SPACE_ID", ""):
            _, rows, batch, _ = list(app.run(True, None, False, "code"))[-1]
        agent.assert_called_once_with("code", client=self.client, native_reasoning=False)
        self.loader.assert_called_once_with(load_settings=True)
        self.assertEqual(rows[0][1], "42")
        self.assertEqual(batch, [])
        save_results.assert_called_once()

    @patch("app.score")
    @patch("app.course.get_questions", return_value=[Task("a", "One?"), Task("b", "Two?")])
    @patch("app.create_agent")
    def test_outage_disables_submission_even_with_other_answers(self, agent, questions, score):
        """An infrastructure failure cannot silently turn into a leaderboard miss."""
        outage = ToolUnavailable("web_search", "rate_limited", 3)
        agent.return_value.side_effect = [Prediction("42"), outage]
        status, rows, batch, button = list(app.run(True, self.owner))[-1]
        self.assertIn("Nothing submitted", status)
        self.assertIn("tool outage", status)
        self.assertNotIn("earn zero", status)
        self.assertIn(str(outage), rows[1][1])
        self.assertFalse(button.interactive)
        self.assertEqual(batch, [])
        score.assert_not_called()

    @patch("app.score")
    @patch("app.course.get_questions", return_value=[Task("a", "One?"), Task("b", "Two?")])
    @patch("app.create_agent")
    def test_submission_is_a_separate_action_after_full_run(self, agent, questions, score):
        """Only a full run gives the submit button a batch to send."""
        agent.return_value.return_value = Prediction("42", ("https://example.org",))
        # The last update shows the table and batch available after a run finishes.
        _, rows, batch, _ = list(app.run(False, self.owner))[-1]
        self.assertEqual(len(rows), 1)
        self.assertEqual(batch, [])
        with self.assertRaises(gr.Error):
            app.submit(batch, self.owner)

        _, rows, batch, _ = list(app.run(True, self.owner))[-1]
        agent.assert_called_with("basic", client=self.client, native_reasoning=False)
        self.assertEqual(len(rows), 2)
        self.assertIn("https://example.org", rows[0][2])
        score.assert_not_called()
        score.return_value = {"score": 50.0}
        status, cleared, _ = app.submit(batch, self.owner)
        self.assertIn("50.0%", status)
        self.assertEqual(cleared, [])
        score.assert_called_once_with(batch, "alice", "alice/gaia")
