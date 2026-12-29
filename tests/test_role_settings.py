"""Verify the settings on actual SDK requests using a local in-memory transport."""

import json
import os
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI
from pydantic import BaseModel

from gaia_agent import AgentConfig, ModelConfig, create_agent
from gaia_agent.benchmark.course import Task
from gaia_agent.benchmark.trial_models import GPT_MODELS, Trial, TrialModels, QWEN
from gaia_agent.models import BudgetExhausted
from gaia_agent.tracing import expenses


LUNA = "gpt-5.6-luna"
TERRA = "gpt-5.6-terra"
SOL = "gpt-6.2-sol"


class Reading(BaseModel):
    value: str


class RoleSettingsTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"PYTHON_DOTENV_DISABLED": "1"}, clear=True))
        self.requests = []
        self.replies = []
        http = httpx.Client(transport=httpx.MockTransport(self.respond))
        self.client = self.enterContext(OpenAI(
            api_key="fixture", base_url="https://mock.invalid/v1", http_client=http))

    def respond(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        if self.replies:
            return self.replies.pop(0)
        text = '{"value":"complete"}' if body.get("text", {}).get("format") else "complete"
        message = dict(type="message", role="assistant", content=[dict(type="output_text", text=text)])
        return httpx.Response(200, json=dict(status="completed", output=[message]))

    def services(self, agent_name, **settings):
        agent = create_agent(agent_name, self.client, default_model=LUNA, search_provider="public", **settings)
        state, models, _ = agent._new_run(Task("synthetic", "A test question."), None, None, None)
        return state["memory"].context, models

    def test_both_agents_resolve_node_names_and_receiver_specific_settings(self):
        roles = dict(
            director=dict(model=TERRA, reasoning_effort="medium", verbosity="low", max_output_tokens=2100),
            final_decision=dict(reasoning_effort="max", max_output_tokens=1100),
            code_writer=dict(model=LUNA, verbosity="high", reasoning_effort="none"),
            delegated_researcher="research-model", answer_evaluator="review-model",
        )
        for agent_name in ("llm", "code"):
            context, models = self.services(agent_name, native_reasoning=True, model=dict(roles=roles))
            for role, model, effort, verbosity, limit in (
                ("planner", LUNA, "low", None, 4096),
                ("director", TERRA, "medium", "low", 2100),
                ("code_writer", LUNA, "none", "high", 4096),
                ("delegated_researcher", "research-model", "low", None, 4096),
                ("answer_evaluator", "review-model", "low", None, 4096),
                ("final_decision", TERRA, "max", "low", 1100),
            ):
                with self.subTest(agent=agent_name, role=role):
                    reading = models.structured(role, "Read", {}, Reading, final=role == "final_decision")
                    self.assertEqual(reading.value, "complete")
                    request = self.requests[-1]
                    self.assertEqual(request["model"], model)
                    self.assertEqual(request["reasoning"]["effort"], effort)
                    self.assertEqual(request["text"].get("verbosity"), verbosity)
                    self.assertEqual(request["text"]["format"]["type"], "json_schema")
                    self.assertEqual(request["max_output_tokens"], limit)
                    self.assertEqual((models.usage[-1]["role"], models.usage[-1]["model_role"]), (role, role))
                    self.assertEqual(context._model(role), model)
            self.assertEqual(context._model("final_decision"), TERRA)
            self.assertEqual(context._output_tokens("final_decision"), 1100)

    def test_director_override_and_separate_final_model(self):
        context, models = self.services("code", models={"director": "ordinary", "final_decision": TERRA})
        models.structured("final_decision", "Choose", {}, Reading, final=True)
        self.assertEqual(self.requests[-1]["model"], TERRA)
        self.assertEqual(self.requests[-1]["max_output_tokens"], 8192)
        self.assertEqual(context._model("director"), "ordinary")
        self.assertEqual(context._model("final_decision"), TERRA)
        _, inherited = self.services("llm", models={"director": "ordinary"})
        inherited.structured("final_decision", "Choose", {}, Reading, final=True)
        self.assertEqual(self.requests[-1]["model"], "ordinary")

    def test_retired_role_cannot_spend_a_call_or_create_a_receipt(self):
        for agent_name in ("llm", "code"):
            with self.subTest(agent=agent_name):
                _, models = self.services(agent_name)
                with self.assertRaisesRegex(ValueError, "answer_evaluator"):
                    models.structured("evaluator", "Check the answer", {}, Reading)
                self.assertEqual(models.calls, 0)
                self.assertEqual(models.usage, [])
                self.assertEqual(self.requests, [])

    def test_explicit_settings_precede_validation_of_environment_defaults(self):
        with patch.dict(os.environ, {"OPENAI_MODEL": SOL}):
            settings = AgentConfig.resolve(default_model=LUNA)
            self.assertEqual(settings.model.default, LUNA)
            self.assertEqual(AgentConfig.resolve(native_reasoning=True).model.default, SOL)
            with self.assertRaisesRegex(ValueError, "Unsupported reasoning effort"):
                AgentConfig.resolve()

    def test_selection_context_reserves_space_for_its_own_model_and_output(self):
        context, _ = self.services(
            "llm", models={"director": LUNA, "final_decision": dict(model=TERRA, max_output_tokens=200)},
            context=dict(model_tokens={TERRA: 800}, role_tokens={"final_decision": 400}))
        self.assertEqual(context.page("final_decision").token_budget, 400)
        self.assertGreater(context.page("director").token_budget, 400)
        self.assertEqual(context.page("final_decision", expected_output=800).token_budget, 0)

    def test_layering_preserves_previously_selected_options_and_does_not_mutate_saved_settings(self):
        shared = AgentConfig.resolve(models={"code_writer": dict(model=TERRA, verbosity="low")})
        role = dict(reasoning_effort="high", max_output_tokens=3600)
        _, models = self.services("code", settings=shared, agent_settings=dict(models={"code_writer": role}))
        models.structured("code_writer", "Write", {}, Reading)
        body = self.requests[-1]
        self.assertEqual((body["model"], body["text"]["verbosity"]), (TERRA, "low"))
        self.assertEqual(body["reasoning"]["effort"], "high")
        self.assertEqual(body["max_output_tokens"], 3600)
        self.assertEqual(shared.model.resolved_roles(), {"code_writer": dict(model=TERRA, verbosity="low")})
        merged = AgentConfig.resolve(shared, AgentConfig.resolve(models={"code_writer": role}))
        self.assertEqual(merged.effective()["model"]["roles"]["code_writer"],
                         dict(model=TERRA, verbosity="low", **role))

    @patch("gaia_agent.config.create_client")
    def test_invalid_settings_fail_before_credentials_or_dispatch(self, client):
        for settings in (
            dict(models={"diretor": LUNA}),
            dict(models=["director", LUNA]),
            dict(models={"director": LUNA, "assistant": TERRA}),
            dict(models={"planner": LUNA}, model={"roles": {"planner": TERRA}}),
            dict(models={"transcription": dict(max_output_tokens=2000)}),
            dict(models={"research_reader": dict(verbosity="loud")}),
            dict(models={"planner": dict(max_output_tokens=True)}),
            dict(models={"planner": dict(model=LUNA, max_output_tokens=128001)}),
            dict(models={"code_writer": dict(model="gpt-5.4-mini", reasoning_effort="max")}),
            dict(models={"researcher": dict(model=SOL, reasoning_effort="none")}),
            dict(models={"planner": dict(reasoning_efort="low")}),
            dict(default_model=SOL, native_reasoning=False),
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                create_agent("llm", **settings)
        for retired in ("assistant", "compiler", "evaluator", "investigator", "final_selection"):
            with self.subTest(role=retired), self.assertRaisesRegex(ValueError, "Unknown model role"):
                ModelConfig(roles={retired: LUNA})
        client.assert_not_called()
        self.assertFalse(self.requests)

    def test_plain_reader_can_opt_in_to_reasoning_without_changing_other_requests(self):
        _, models = self.services("llm", models={"read_document": dict(verbosity="medium", reasoning_effort="low")})
        self.assertEqual(models.ask("read_document", "Which city?", "A city.", []), "complete")
        models.ask("read_wikipedia", "Which city?", "A city.", [])
        self.assertEqual(self.requests[0]["text"], {"verbosity": "medium"})
        self.assertEqual(self.requests[0]["reasoning"], {"effort": "low", "summary": "auto"})
        self.assertNotIn("text", self.requests[1])
        self.assertEqual(self.requests[1]["reasoning"], {"effort": "none"})

    @patch("gaia_agent.models.sleep")
    def test_explicit_output_limit_is_hard_even_during_recovery(self, sleep):
        _, models = self.services("llm", models={"planner": dict(max_output_tokens=300)})
        self.replies = [
            httpx.Response(503, headers={"Retry-After": "1"}, json={"error": {"message": "retry"}}),
            httpx.Response(200, json=dict(status="incomplete", output=[],
                                          incomplete_details=dict(reason="max_output_tokens"))),
        ]
        with self.assertRaises(BudgetExhausted):
            models.structured("planner", "Plan", {}, Reading)
        self.assertEqual([request["max_output_tokens"] for request in self.requests], [300, 300])
        self.assertEqual(models.calls, 2)
        sleep.assert_called_once()

    def test_local_trial_rejects_unavailable_overrides_before_spending_a_call(self):
        models = TrialModels(Trial(None, "Fixture", 0), QWEN, {"director": LUNA}, False, 10, 30)
        with self.assertRaisesRegex(ValueError, "Local matched trials"):
            models.structured("director", "Choose", {}, Reading)
        self.assertEqual(models.calls, 0)


class PricingTests(unittest.TestCase):
    def test_tier_and_model_specific_rates_for_uncached_reads_and_both_write_lifetimes(self):
        details = dict(cached_tokens=4_000, cache_write_tokens=7_000,
                       cache_write_tokens_details=dict(ttl_30m_tokens=3_000, ttl_12h_tokens=4_000))
        usage = dict(input_tokens=12_000, input_tokens_details=details, output_tokens=1_000)
        for name, expected in ((LUNA, .00423), (TERRA, .0423), (SOL, .0399)):
            with self.subTest(model=name):
                self.assertEqual(expenses.receipt(name + "-2026-01-02", usage)["estimated_usd"], expected)
                self.assertIsNone(expenses.receipt(name, usage, tier="flex")["estimated_usd"])
        self.assertIn(TERRA, GPT_MODELS)
        self.assertNotIn(SOL, GPT_MODELS)
        self.assertEqual(expenses.receipt(TERRA, dict(input_tokens=272_001, output_tokens=1000))["estimated_usd"],
                         1.106004)

    def test_trial_prices_actual_returned_model_and_reports_missing_tool_usage(self):
        trial = Trial(None, "Fixture", 0)
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        data = dict(model=TERRA, usage=dict(input_tokens=1500, output_tokens=1000))
        for status in ("completed", "incomplete"):
            body = dict(data, output=[dict(type="web_search_call", status=status)])
            trial.meter(httpx.Response(200, request=request, json=body))
        self.assertEqual(trial.receipts[0]["estimated_usd"], .025)
        self.assertIsNone(trial.receipts[1]["estimated_usd"])
