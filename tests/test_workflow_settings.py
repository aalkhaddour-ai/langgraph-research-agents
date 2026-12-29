"""Offline acceptance checks for run configuration and atomic admission."""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

from gaia_agent import AgentBuilder, AgentConfig, LLMAgent, create_agent, register_agent
from gaia_agent.agents import factory
from gaia_agent.budget import BudgetExhausted, BudgetProfile, PROFILES, RunBudget, RunCancelled, required_calls


class SettingsTests(unittest.TestCase):
    def test_registration_updates_names_alias_and_dispatch(self):
        with patch.dict(factory.REGISTRY), patch.dict(factory._ALIASES):
            register_agent(AgentBuilder("other", dict, frozenset({"size"}), aliases=("another",),
                                        defaults={"size": 7}))
            self.assertIn("other", factory.AGENT_NAMES)
            self.assertEqual(create_agent("another"), {"size": 7})
            self.assertEqual(create_agent("other", size=12), {"size": 12})
            with self.assertRaises(TypeError):
                create_agent("other", typo=12)

    def test_order_and_isolation(self):
        shared = dict(models={"planner": "reader"}, search_provider="public", timeout=48)
        settings = AgentConfig.resolve(shared, dict(models={"code_writer": "writer"}), profile="high", timeout=52)
        self.assertEqual(settings.budget.max_calls, 150)
        self.assertEqual(settings.budget.timeout, 52)
        self.assertEqual(settings.model.roles, {"code_writer": "writer", "planner": "reader"})
        self.assertNotIn("code_writer", AgentConfig.resolve(shared).model.roles)

    def test_layer_order_never_replaces_an_explicit_budget_with_profile_defaults(self):
        for layer in (dict(profile="medium", timeout=30), dict(timeout=30, profile="medium")):
            with self.subTest(layer=layer):
                settings = AgentConfig.resolve(layer)
                self.assertEqual((settings.budget.max_calls, settings.budget.timeout), (100, 30))
                override = AgentConfig.resolve(layer, profile="persistent")
                self.assertEqual((override.budget.max_calls, override.budget.timeout), (None, 30))
        nested = AgentConfig.resolve(dict(timeout=25), dict(budget={"max_calls": 180}, profile="high"))
        self.assertEqual((nested.budget.max_calls, nested.budget.timeout), (180, 25))

    def test_direct_and_saved_profiles_keep_their_declared_limits(self):
        for name, profile in PROFILES.items():
            self.assertEqual(AgentConfig(profile=name).budget, profile)
        with self.assertRaisesRegex(ValueError, "Unknown profile"):
            AgentConfig(profile="typo")
        base = AgentConfig(profile="medium", budget=dict(timeout=25))
        self.assertEqual(base.budget.max_calls, 100)
        changed = LLMAgent(object(), settings=base, profile="persistent")
        self.assertEqual((changed.max_calls, changed.timeout), (None, 25))
        self.assertEqual(AgentConfig.resolve(AgentConfig.resolve(profile=PROFILES["persistent"])).budget,
                         PROFILES["persistent"])

    def test_saved_settings_override(self):
        base = AgentConfig.resolve(profile="medium", native_reasoning=True)
        agent = LLMAgent(object(), settings=base, agent_settings={"timeout": 350}, max_calls=200)
        self.assertEqual((agent.max_calls, agent.timeout), (200, 350))
        self.assertEqual(base.budget.max_calls, 100)
        self.assertEqual(agent.settings.effective()["model"]["reasoning_effort"], "low")

    def test_disabled_reasoning_does_not_apply_saved_preference(self):
        result = AgentConfig.resolve(reasoning_effort="high", native_reasoning=False)
        self.assertEqual(result.effective()["model"]["reasoning_effort"], "none")

    def test_invalid_reasoning_fails_before_client(self):
        with self.assertRaisesRegex(ValueError, "Unsupported reasoning effort"):
            LLMAgent(native_reasoning=True, reasoning_effort="minimal", default_model="gpt-5.4-mini")

    def test_hosted_restriction_overrides_explicit_settings(self):
        with patch.dict(os.environ, SPACE_ID="example/agent"):
            self.assertFalse(LLMAgent(object(), allow_code=True).allow_code)
            with self.assertRaisesRegex(ValueError, "local Docker"):
                create_agent("code", object(), allow_code=True)

    def test_retired_agent_options_are_rejected(self):
        for name in ("llm", "code"):
            for option in ("max_iterations", "context_chars", "verify_answer"):
                with self.subTest(agent=name, option=option), self.assertRaisesRegex(TypeError, option):
                    create_agent(name, object(), **{option: 1})

    def test_default_final_and_explicit_verification_are_consistent(self):
        for name in ("llm", "code"):
            with self.subTest(agent=name):
                self.assertEqual(create_agent(name, object()).answer_mode, "final")
                self.assertEqual(create_agent(name, object(), answer_mode="review").answer_mode, "review")
                self.assertEqual(create_agent(name, object(), answer_mode="direct").answer_mode, "direct")
                for base in (AgentConfig(), AgentConfig.resolve()):
                    agent = create_agent(name, object(), settings=base, force_best_answer=False)
                    self.assertEqual(agent.answer_mode, "review")
                explicit = AgentConfig.resolve(answer_mode="final")
                with self.assertRaisesRegex(ValueError, "verified answer"):
                    create_agent(name, object(), settings=explicit, force_best_answer=False)

    def test_assignment_limits(self):
        for mode, fallback, minimum in (("direct", True, 3), ("final", True, 3),
                                        ("review", True, 4), ("review", False, 3)):
            with self.subTest(mode=mode, fallback=fallback):
                options = dict(answer_mode=mode, force_best_answer=fallback)
                AgentConfig.resolve(**options, max_calls=minimum)
                with self.assertRaisesRegex(ValueError, f"at least {minimum}"):
                    AgentConfig.resolve(**options, max_calls=minimum - 1)
                self.assertEqual(required_calls(mode, fallback=fallback, generated=True, readers=1, decoder=True),
                                 minimum + 3)


class BudgetTests(unittest.TestCase):
    def test_atomic_search_dispatch(self):
        budget = RunBudget(PROFILES["low"], search_limit=2)
        def charge(_):
            try:
                budget.charge_search_request()
                return 1
            except BudgetExhausted:
                return 0
        with ThreadPoolExecutor(max_workers=5) as pool:
            self.assertEqual(sum(pool.map(charge, range(5))), 2)
        self.assertEqual(budget.remaining_search_requests(), 0)

    def test_admission_reserves_check_and_selection(self):
        budget = RunBudget(BudgetProfile(max_calls=4))
        with budget.reserve_required_calls(2):
            budget.charge_model_request("planner")
            budget.charge_model_request("director")
            self.assertEqual(budget.operation_blocker(), "model_calls")
            with self.assertRaises(BudgetExhausted):
                budget.charge_model_request("researcher")
        budget.charge_model_request("answer_evaluator")
        budget.charge_model_request("final_decision", final=True)
        self.assertEqual(budget.remaining_model_calls(), 0)
        self.assertEqual(budget.operation_blocker(), "finalized")

    def test_wall_time_and_request_timeout(self):
        now = [0]
        budget = RunBudget(PROFILES["high"], clock=lambda: now[0])
        self.assertEqual(budget.charge_model_request("planner"), 120)
        now[0] = 865
        self.assertEqual(budget.charge_model_request("reader"), 5)
        self.assertFalse(budget.can_start_operation(seconds=1, retry=True))
        now[0] = 869
        self.assertFalse(budget.can_start_operation())
        self.assertEqual(budget.operation_blocker(), "time")
        self.assertIsNone(budget.operation_blocker(final=True))
        self.assertTrue(budget.can_start_operation(calls=0))
        with self.assertRaises(BudgetExhausted):
            budget.charge_model_request("reader")
        self.assertEqual(budget.calls, 2)
        now[0] = 885
        self.assertFalse(budget.can_start_operation())
        self.assertEqual(budget.charge_model_request("final_decision", final=True), 15)

    def test_short_request_timeout_and_dispatch_race(self):
        profile = BudgetProfile(timeout=20, request_timeout=1.5, minimum_request_seconds=3)
        budget = RunBudget(profile, clock=iter([0, 16, 16.6]).__next__)
        with self.assertRaises(BudgetExhausted):
            budget.charge_model_request("reader")
        self.assertEqual(budget.calls, 0)
        budget = RunBudget(profile, clock=lambda: 0)
        self.assertEqual(budget.charge_model_request("reader"), 1.5)

    def test_persistent_cancellation_and_external_ceiling(self):
        event = Event()
        budget = RunBudget(PROFILES["persistent"], cancellation=event, search_limit=0)
        self.assertIsNone(budget.remaining_model_calls())
        self.assertIsNone(budget.remaining_time_seconds())
        self.assertEqual(budget.charge_model_request("planner"), 120)
        with self.assertRaises(BudgetExhausted):
            budget.charge_search_request()
        event.set()
        with self.assertRaises(RunCancelled):
            budget.charge_model_request("planner")

    def test_finite_and_persistent_guards(self):
        self.assertEqual(PROFILES["low"].recursion_limit, 432)
        self.assertEqual(PROFILES["persistent"].recursion_limit, 128)
        self.assertEqual(BudgetProfile(max_calls=10, recursion_multiplier=9, overhead_allowance=25).recursion_limit, 115)
        with self.assertRaises(ValueError):
            BudgetProfile(window_steps=16, reassess_at=15)
