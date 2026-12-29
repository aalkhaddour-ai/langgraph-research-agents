"""Exercise both model transports, metering and workspace disposal without a GPU or API."""

import json
import os
import subprocess
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from openai import DefaultHttpxClient
from pydantic import SecretStr

from gaia_agent import config
from gaia_agent.agents.answer_selection import Selection
from gaia_agent.benchmark.trial_models import GPT, QWEN, Trial, TrialModels
from gaia_agent.tools.contracts import FrameBatch, FrameSequence, identity_schema
from gaia_agent.tools.failures import ToolUnavailable
from gaia_agent.tracing import expenses
from scripts import run_trials
from scripts.run_trials import launch, measures


def pin_inputs(root):
    """Prepare a synthetic checksum lock when invoking a worker directly."""
    _, lock = run_trials.read_inputs(root)
    (root / "input-checksums.json").write_text(json.dumps(lock))


class TrialRunnerTests(unittest.TestCase):
    """Simulate the complete launch sequence without starting any subprocesses."""

    def test_quota_classification_never_echoes_arbitrary_provider_data(self):
        from openai import RateLimitError
        from gaia_agent.tools.failures import ToolUnavailable

        def classify(code):
            response = httpx.Response(429, request=httpx.Request("POST", "https://fixture.invalid"))
            return run_trials._quota_reason(RateLimitError("private", response=response, body={"code": code}))

        self.assertEqual(classify("api_key_spend_limit_exceeded"), {"quota_reason": "key_spend_limit"})
        self.assertEqual(classify("insufficient_quota"), {"quota_reason": "insufficient_quota"})
        self.assertEqual(classify("rate_limit_exceeded"), {})
        self.assertEqual(classify("private"), {})
        self.assertEqual(run_trials._quota_reason(ToolUnavailable("reader", "key_spend_limit")),
                         {"quota_reason": "key_spend_limit"})
        self.assertEqual(run_trials._quota_reason(ToolUnavailable("reader", "insufficient_quota")),
                         {"quota_reason": "insufficient_quota"})
        self.assertEqual(run_trials._quota_reason(ToolUnavailable("reader", "rate_limited")), {})

    def test_failure_site_has_only_code_location(self):
        from gaia_agent.agents.formatting import _number

        try:
            _number("synthetic private answer", {"kind": "decimal"})
        except ValueError as exc:
            self.assertRegex(run_trials._failure_site(exc), r"^gaia_agent\.agents\.formatting\._number:\d+$")
        else:
            self.fail("Expected a numeric format rejection.")

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "inputs").mkdir()
        self.manifest = self.root / "inputs/questions.json"
        self.tasks = [dict(task_id=f"task-{i}", question=f"Field {i}?") for i in range(20)]
        self.manifest.write_text(json.dumps(self.tasks))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "old-test-key"}, clear=True))
        self.enterContext(patch.object(run_trials.os, "umask"))
        self.key = SecretStr("new-test-key")
        self.loader = self.enterContext(patch.object(config, "project_key", return_value=self.key))
        self.launch = self.enterContext(patch.object(run_trials, "launch"))

    def run_batch(self, *args):
        with patch("sys.argv", ["run_trials", str(self.root), *args]):
            run_trials.main()

    def test_dynamic_length_and_rotation_beyond_two_digits(self):
        tasks = [dict(task_id=str(i), question=f"Value {i}?") for i in range(103)]
        self.manifest.write_text(json.dumps(tasks))
        self.run_batch("qwen")
        for slot in range(4):
            indices = [c.args[2] for c in self.launch.call_args_list if c.args[3] == slot]
            start = slot * len(tasks) // 4
            self.assertEqual(indices, [*range(start, len(tasks)), *range(start)])
        self.launch.reset_mock()
        self.run_batch("qwen", "--index", "102", "--agent", "code", "--mode", "on")
        self.launch.assert_called_once_with(self.root, "qwen", 102, 3, None)
        # Conditions in high-numbered checkpoints count, even for a short resumption.
        folder = self.root / "attempts/qwen-code-on"
        folder.mkdir()
        (folder / "102.json").write_text(json.dumps(dict(search_provider="brave")))
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self.run_batch("gpt", "--limit", "1")
        self.loader.assert_not_called()

    def test_small_manifest_rejects_out_of_range_before_loading_keys(self):
        self.manifest.write_text(json.dumps(self.tasks[:2]))
        for flag, value in [("--index", "-1"), ("--index", "2"), ("--limit", "0"), ("--limit", "3")]:
            with self.subTest(flag=flag, value=value), patch("sys.stderr"), self.assertRaises(SystemExit):
                self.run_batch("gpt", flag, value)
        self.loader.assert_not_called()
        self.run_batch("gpt")
        self.assertEqual(self.launch.call_count, 8)

    def test_implicit_final_cannot_resume_a_legacy_review_run(self):
        pin_inputs(self.root)
        folder = self.root / "attempts/qwen-llm-off"
        folder.mkdir(parents=True)
        (folder / "00.json").write_text("{}")
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self.run_batch("qwen", "--limit", "1")
        self.launch.assert_not_called()
        self.run_batch("qwen", "--limit", "1", "--answer-mode", "review")
        self.assertEqual(self.launch.call_count, 3)
        self.assertTrue(all(call.kwargs == {"answer_mode": "review"} for call in self.launch.call_args_list))

    def test_answer_verification_is_pinned_before_launch(self):
        self.run_batch("qwen", "--index", "1", "--answer-mode", "direct")
        self.assertEqual(self.launch.call_count, 4)
        self.assertTrue(all(c.kwargs == {"answer_mode": "direct"} for c in self.launch.call_args_list))
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self.run_batch("qwen", "--index", "1")
        self.assertEqual(self.launch.call_count, 4)

    def test_final_mode_is_exclusive_and_pinned_separately_from_direct(self):
        flags = ("qwen", "--index", "1")
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self.run_batch(*flags, "--answer-mode", "final", "--answer-mode", "direct")
        self.launch.assert_not_called()
        self.run_batch(*flags, "--answer-mode", "final")
        self.assertEqual(self.launch.call_count, 4)
        self.assertTrue(all(c.kwargs == {"answer_mode": "final"}
                            for c in self.launch.call_args_list))
        self.run_batch(*flags)
        self.assertEqual(self.launch.call_count, 8)
        for extra in (("--answer-mode", "review"), ("--answer-mode", "direct")):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                self.run_batch(*flags, *extra)
        self.assertEqual(self.launch.call_count, 8)

    def test_final_mode_cannot_resume_a_legacy_direct_row(self):
        pin_inputs(self.root)
        folder = self.root / "attempts/qwen-llm-off"
        folder.mkdir(parents=True)
        (folder / "00.json").write_text(json.dumps({"verify_answer": False}))
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self.run_batch("qwen", "--limit", "1", "--answer-mode", "final")
        self.launch.assert_not_called()
        self.run_batch("qwen", "--limit", "1", "--answer-mode", "direct")
        self.assertEqual(self.launch.call_count, 3)

    def test_all_questions_checked_before_selection_or_key_loading(self):
        row = self.tasks[0]
        linked = self.manifest.parent / "linked"
        linked.symlink_to(self.manifest)
        bad = [[], {}, [row, row], [dict(row, answer="leak")], [dict(row, question=" ")]]
        bad += [[dict(row, file_name=name)] for name in
                ("../private", "/file", ".hidden", "linked", "questions.json", "missing", None)]
        for rows in bad:
            self.manifest.write_text(json.dumps(rows))
            with self.subTest(rows=rows), patch("sys.stderr"), self.assertRaises(SystemExit):
                self.run_batch("gpt", "--index", "0")
        self.loader.assert_not_called()
        self.launch.assert_not_called()

    def test_lock_covers_all_attachment_bytes_and_manifest_order(self):
        rows = [self.tasks[0], dict(self.tasks[1], file_name="image.png")]
        self.manifest.write_text(json.dumps(rows))
        image = self.manifest.parent / "image.png"
        image.write_bytes(b"fixture")
        self.run_batch("qwen", "--limit", "1")
        lock = json.loads((self.root / "input-checksums.json").read_text())
        self.assertEqual(set(lock), {"questions.json", "image.png"})
        image.write_bytes(b"different")
        with self.assertRaises(ValueError):
            run_trials._frozen_file(self.root, image.name, lock)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self.run_batch("gpt", "--limit", "1")
        image.write_bytes(b"fixture")
        self.manifest.write_text(json.dumps(rows[::-1]))
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self.run_batch("gpt")
        self.loader.assert_not_called()

    def test_unpinned_legacy_attempts_cannot_mix_with_new_work(self):
        folder = self.root / "attempts/gpt-llm-off"
        folder.mkdir(parents=True)
        (folder / "00.json").write_text(json.dumps({"vision_model": GPT}))
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self.run_batch("gpt")
        self.loader.assert_not_called()
        self.assertFalse((self.root / "input-checksums.json").exists())

    def test_bad_key_stops_before_parallel_calls(self):
        self.launch.side_effect = RuntimeError("Provider stopped the batch (AuthenticationError).")
        with self.assertRaisesRegex(RuntimeError, "AuthenticationError"):
            self.run_batch("gpt")
        self.loader.assert_called_once_with(load_settings=False)
        self.launch.assert_called_once_with(self.root, "gpt", 0, 0, self.key)

    def test_resume_authenticates_once_on_first_missing_prediction(self):
        pin_inputs(self.root)
        folder = self.root / "attempts/gpt-llm-off"
        folder.mkdir(parents=True)
        (folder / "00.json").write_text(json.dumps({"vision_model": GPT}))
        self.run_batch("gpt", "--limit", "1", "--answer-mode", "review")
        calls = self.launch.call_args_list
        self.assertEqual(calls[0].args[2:4], (0, 1))
        self.assertEqual(sorted(call.args[3] for call in calls), [1, 2, 3])
        self.assertTrue(all(call.args[-1] is self.key for call in calls))
        self.loader.assert_called_once_with(load_settings=False)

    def test_cannot_resume_a_gpt_trial_with_legacy_local_vision(self):
        pin_inputs(self.root)
        folder = self.root / "attempts/gpt-llm-off"
        folder.mkdir(parents=True)
        (folder / "00.json").write_text("{}")
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self.run_batch("gpt", "--limit", "1")
        self.loader.assert_not_called()
        self.launch.assert_not_called()

    def test_model_choice_is_locked_before_first_prediction_and_forwarded(self):
        flags = ("gpt", "--index", "0", "--agent", "code", "--mode", "off")
        self.run_batch(*flags, "--gpt-model", "gpt-5.4-nano")
        self.launch.assert_called_once_with(self.root, "gpt", 0, 2, self.key, gpt_model="gpt-5.4-nano")
        self.loader.reset_mock()
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self.run_batch(*flags)
        self.loader.assert_not_called()

    def test_nano_cannot_reuse_old_mini_predictions_or_select_qwen(self):
        pin_inputs(self.root)
        folder = self.root / "attempts/gpt-llm-off"
        folder.mkdir(parents=True)
        (folder / "00.json").write_text(json.dumps({"model": GPT, "vision_model": GPT}))
        for backend in ("gpt", "qwen"):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                self.run_batch(backend, "--gpt-model", "gpt-5.4-nano")
        self.loader.assert_not_called()
        self.launch.assert_not_called()

    def test_select_one_retest_and_preserve_existing_attempts(self):
        flags = ("gpt", "--index", "0", "--agent", "code", "--mode", "off")
        self.run_batch(*flags)
        self.launch.assert_called_once_with(self.root, "gpt", 0, 2, self.key)
        folder = self.root / "attempts/gpt-code-off"
        folder.mkdir(parents=True)
        (folder / "00.json").write_text(json.dumps(dict(answer_mode="final", verify_answer=False)))
        self.run_batch(*flags)
        self.assertEqual(self.launch.call_count, 1)
        self.assertEqual(self.loader.call_count, 1)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self.run_batch(*flags, "--limit", "3")

    def test_frame_trace_is_opt_in(self):
        self.run_batch("gpt", "--index", "0", "--agent", "llm", "--mode", "off", "--trace-frames")
        self.launch.assert_called_once_with(self.root, "gpt", 0, 0, self.key, trace_frames=True)

    def test_local_and_explicit_process_runs_never_read_project_settings(self):
        self.run_batch("qwen", "--limit", "1")
        self.assertEqual(self.launch.call_count, 4)
        self.assertTrue(all(call.args[-1] is None for call in self.launch.call_args_list))
        self.launch.reset_mock()
        self.run_batch("gpt", "--process-key", "--limit", "1")
        self.assertEqual(self.launch.call_count, 4)
        self.assertTrue(all(call.args[-1] == SecretStr("old-test-key") for call in self.launch.call_args_list))
        self.loader.assert_not_called()

    def test_paused_or_completed_batches_skip_credentials(self):
        (self.root / "PAUSE").touch()
        self.run_batch("gpt")
        (self.root / "PAUSE").unlink()
        for agent, mode in run_trials.CONFIGS:
            folder = self.root / "attempts" / f"gpt-{agent}-{mode}"
            folder.mkdir(parents=True)
            (folder / "00.json").write_text(json.dumps(dict(answer_mode="final", verify_answer=False)))
        self.run_batch("gpt", "--limit", "1")
        self.loader.assert_not_called()
        self.launch.assert_not_called()

    def test_brave_is_explicit_and_shared_by_both_backends(self):
        search_key = SecretStr("search-only")
        with patch.object(config, "brave_key", return_value=search_key) as loader:
            for backend in ("qwen", "gpt"):
                self.run_batch(backend, "--search-provider", "brave", "--process-key", "--limit", "1")
                loader.assert_called_once_with("process")
                loader.reset_mock()
                self.assertEqual(self.launch.call_count, 4)
                for call in self.launch.call_args_list:
                    self.assertIs(call.kwargs["brave_key"], search_key)
                    self.assertEqual(call.args[-1], None if backend == "qwen" else SecretStr("old-test-key"))
                self.launch.reset_mock()
        # A concurrent default run cannot switch providers before the first result is saved.
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self.run_batch("qwen", "--limit", "1")
        self.launch.assert_not_called()
        self.loader.assert_not_called()

    def test_no_fallback_or_mixed_checkpoints(self):
        with patch.object(config, "brave_key", side_effect=ValueError("Missing key")) as loader, patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                self.run_batch("qwen", "--search-provider", "brave")
            loader.assert_called_once_with("auto")
            loader.reset_mock()
            pin_inputs(self.root)
            folder = self.root / "attempts/gpt-llm-off"
            folder.mkdir(parents=True)
            (folder / "00.json").write_text("{}")  # Legacy public checkpoint.
            with self.assertRaises(SystemExit):
                self.run_batch("qwen", "--search-provider", "brave")
            loader.assert_not_called()
        self.launch.assert_not_called()

    def test_auto_requires_a_key_and_a_separate_root_even_for_local_runs(self):
        key = SecretStr("search-only")
        with patch.object(config, "brave_key", side_effect=[ValueError("Missing key"), key, key]) as loader:
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                self.run_batch("qwen", "--search-provider", "auto")
            self.launch.assert_not_called()
            for backend in ("qwen", "gpt"):
                self.run_batch(backend, "--search-provider", "auto", "--limit", "1")
                self.assertEqual(self.launch.call_count, 4)
                for call in self.launch.call_args_list:
                    self.assertEqual(call.kwargs, {"brave_key": key, "fallback": True})
                self.launch.reset_mock()
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                self.run_batch("qwen", "--search-provider", "brave")
            self.assertEqual(loader.call_count, 3)
            self.launch.assert_not_called()


class MatchedTrials(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.home / "runtime").mkdir()
        self.ledger = self.enterContext(patch.object(expenses, "append"))

    def test_alignment_constrains_names_without_copying_them_into_instructions(self):
        trial = Trial(self.home, "Which color?", 0, client=Mock())
        models = TrialModels(trial, GPT, {}, False, 20, 300)
        schema = identity_schema([1], ["color from pixels", "unknown"])
        with patch("gaia_agent.models.Models._parse") as parse:
            models.structured("frame_alignment", "Match names.", {"label": "color from pixels"}, schema)
        _, instructions, payload, _ = parse.call_args.args
        self.assertNotIn("color from pixels", instructions)
        self.assertIn("color from pixels", payload)

    def test_isolated_gpt_request_is_metered_once(self):
        trial = Trial(self.home, "Which color?", 0)

        def reply(request):
            body = json.loads(request.content)
            self.assertEqual(body["model"], GPT)
            self.assertEqual(body["reasoning"]["effort"], "low")
            self.assertNotIn("tools", body)
            self.assertFalse(body["store"])
            self.assertEqual(body["instructions"].splitlines()[0], "Pick one.")
            message = dict(type="message", role="assistant", status="completed", content=[
                dict(type="output_text", text=json.dumps(dict(answer="Blue")))])
            return httpx.Response(200, json=dict(status="completed", model=GPT, output=[message],
                usage=dict(input_tokens=100, output_tokens=20, input_tokens_details=dict(cached_tokens=10),
                           output_tokens_details=dict(reasoning_tokens=5))))

        client = DefaultHttpxClient(transport=httpx.MockTransport(reply), event_hooks={"response": [trial.meter]})
        trial.client = self.enterContext(config.create_client(key=SecretStr("synthetic"), http_client=client))
        model = TrialModels(trial, GPT, {}, True, 20, 300)
        result = model.structured("director", "Pick one.", {"question": trial.question}, Selection)
        self.assertEqual(result.answer, "Blue")
        self.ledger.assert_called_once()
        stats = measures(trial.receipts)
        self.assertEqual(stats["text_calls"], 1)
        self.assertEqual(stats["input_tokens"], 100)
        self.assertEqual(stats["reasoning_tokens"], 5)
        self.assertAlmostEqual(stats["estimated_usd"], (90*.75 + 10*.075 + 20*4.5)/1e6)
        self.assertNotIn("synthetic", str(trial.receipts))
        self.assertNotIn("Blue", str(trial.receipts))

    def test_luna_subtotals_keep_per_request_rates_and_partial_usage(self):
        """Two separate short requests exceed the long-context threshold in aggregate."""
        usage = dict(input_tokens=150_000, input_tokens_details={"cache_write_tokens": 10_000},
                     output_tokens=1_000)
        text = expenses.receipt("gpt-5.6-luna", usage)
        vision = dict(text, images=1)
        failed = expenses.receipt("", {}, status=503)
        stats = measures([text, vision, failed])
        self.assertEqual((stats["cache_write_tokens"], stats["vision_cache_write_tokens"]), (10_000, 10_000))
        self.assertEqual((stats["reported_usd"], stats["full_input_usd"]), (.0634, .0624))
        self.assertIsNone(stats["estimated_usd"])
        self.assertEqual(stats["missing_usage"], 1)

    def test_provider_tool_fees_are_retained_when_pricing_without_cache(self):
        usage = dict(input_tokens=50, output_tokens=10)
        item = expenses.receipt("gpt-5.6-luna", usage, searches=2)
        stats = measures([item])
        self.assertEqual(stats["reported_usd"], stats["full_input_usd"])

    def test_local_slot_is_erased_even_when_task_fails(self):
        trial = Trial(self.home, "Which color?", 2)
        with patch("gaia_agent.benchmark.trial_models.httpx.Client") as mock:
            post = mock.return_value.__enter__.return_value.post
            post.return_value.json.return_value = {"id_slot": 2}
            with self.assertRaisesRegex(ValueError, "Stopped"):
                with trial.server():
                    raise ValueError("Stopped")
            post.assert_called_once_with("/slots/2?action=erase", json={})
            post.return_value.json.return_value = {"id_slot": 0}
            with self.assertRaisesRegex(RuntimeError, "Wrong slot"):
                with trial.server():
                    pass
            self.assertFalse(trial.cleared)

    def test_gpt_uses_responses_for_images_and_video_retries_with_separate_usage(self):
        trial = Trial(self.home, "Which color?", 0)
        calls = []

        def reply(request):
            body = json.loads(request.content)
            self.assertEqual(body["model"], GPT)
            self.assertFalse(body["store"])
            blocks = body["input"][0]["content"]
            calls.append(sum(b["type"] == "input_image" for b in blocks))
            usage = dict(input_tokens=100, output_tokens=20, input_tokens_details=dict(cached_tokens=10),
                         output_tokens_details=dict(reasoning_tokens=5))
            if len(calls) == 2:
                return httpx.Response(200, json=dict(status="incomplete", model=GPT, usage=usage, output=[],
                                      incomplete_details={"reason": "max_output_tokens"}))
            text = "Blue"
            if len(calls) == 3:
                text = json.dumps(dict(image_1="Blue", image_2="Blank"))
            message = dict(type="message", role="assistant", content=[dict(type="output_text", text=text)])
            return httpx.Response(200, json=dict(status="completed", model=GPT, output=[message], usage=usage))

        client = DefaultHttpxClient(transport=httpx.MockTransport(reply), event_hooks={"response": [trial.meter]})
        trial.client = self.enterContext(config.create_client(key=SecretStr("synthetic"), http_client=client))
        model = TrialModels(trial, GPT, {}, True, 20, 300)
        image = [("image/png", b"fixture")]
        with patch.object(trial, "server", side_effect=AssertionError("GPT must never call llama.cpp")):
            model.ask("analyze_image", "Describe", "Image.", image)
            review = model.describe_frames("Describe", image * 2, sequence=FrameSequence((0, 1), (0, 1)))
            self.assertEqual(review["image_1"], "Blue")
            model.ask("retrieve_webpage", "Describe", "Page.", [])
        self.assertEqual(calls, [1, 2, 2, 0])
        stats = measures(trial.receipts)
        self.assertEqual((stats["text_calls"], stats["vision_calls"]), (1, 3))
        self.assertEqual((stats["vision_input_tokens"], stats["vision_output_tokens"]), (300, 60))
        self.assertEqual((stats["vision_cached_tokens"], stats["vision_reasoning_tokens"]), (30, 15))
        self.assertEqual([(r["images"], r["max_output_tokens"], r["truncated"]) for r in stats["vision_usage"]],
                         [(1, 4096, False), (2, 4096, True), (2, 16384, False)])
        self.assertAlmostEqual(stats["estimated_usd"], 4 * (90*.75 + 10*.075 + 20*4.5)/1e6)
        self.assertEqual(self.ledger.call_count, 4)
        self.assertNotIn("Blue", str(stats))

    def test_missing_gpt_client_never_falls_back_to_local_vision(self):
        trial = Trial(self.home, "Which color?", 0)
        model = TrialModels(trial, GPT, {}, False, 20, 300)
        with patch.object(trial, "server") as local, self.assertRaisesRegex(RuntimeError, "OpenAI client"):
            model.ask("read_storyboard", "Describe", "Image.", [("image/png", b"fixture")])
        local.assert_not_called()

    def test_qwen_model_and_local_vision_have_separate_counters(self):
        trial = Trial(self.home, "Which color?", 2, brave_key=SecretStr("search-only"))
        model = TrialModels(trial, QWEN, {}, True, 20, 300)
        local = dict(choices=[dict(message=dict(content='{"answer":"Blue"}', reasoning_content="private"),
                                   finish_reason="stop")],
                     usage=dict(prompt_tokens=30, completion_tokens=21))
        with patch("gaia_agent.benchmark.trial_models.httpx.Client") as mock:
            post = mock.return_value.__enter__.return_value.post
            post.return_value.status_code = 200
            post.return_value.json.side_effect = [local, {"id_slot": 2}, local, {"id_slot": 0}]
            model.structured("director", "Pick one.", {"question": trial.question}, Selection)
            model.ask("image", "Describe", "Image.", [("image/png", b"fixture")])
            text, _, image, _ = [call.kwargs["json"] for call in post.call_args_list]
            self.assertNotIn("search-only", str(post.call_args_list))
            self.assertEqual(text["messages"][0]["content"].splitlines()[0], "Pick one.")
            self.assertFalse(text["cache_prompt"])
            self.assertTrue(text["chat_template_kwargs"]["enable_thinking"])
            self.assertFalse(image["chat_template_kwargs"]["enable_thinking"])
            self.assertEqual((text["id_slot"], image["id_slot"]), (2, 0))
        stats = measures(trial.receipts)
        self.assertEqual(stats["input_tokens"], 30)
        self.assertEqual(stats["vision_input_tokens"], 30)
        self.assertEqual(stats["output_tokens"], 21)
        self.assertEqual(stats["estimated_usd"], 0)
        self.assertIsNone(stats["reasoning_tokens"])
        self.assertNotIn("private", str(trial.receipts))
        self.assertEqual(model.calls, 2)

    def worker_input(self, question):
        (self.home / "inputs").mkdir()
        (self.home / "inputs/questions.json").write_text(json.dumps([dict(question=question, task_id="a")]))
        pin_inputs(self.home)

    def test_worker_separates_credentials_and_keeps_only_safe_search_events(self):
        self.worker_input("Which color?")
        credentials = dict(openai="model-only", brave="search-only")
        event = dict(provider="brave", status=200, outcome="ok", kept=1)

        def fake_agent(agent, trial, **kwargs):
            TrialModels(trial, GPT, {}, False, 20, 300).search("blue", technical=True)
            return Mock(last_run={}, return_value=Mock(answer="model-only search-only"))

        with (patch("sys.stdin", StringIO(json.dumps(credentials))), patch("sys.addaudithook"),
              patch("gaia_agent.memory.EvidenceStore") as store, patch.object(config, "create_client") as client,
              patch("openai.DefaultHttpxClient"), patch("gaia_agent.create_agent", side_effect=fake_agent),
              patch("gaia_agent.benchmark.live_search._get", side_effect=AssertionError("Public fallback")),
              patch("gaia_agent.benchmark.live_search._public_link", return_value=True),
              patch("gaia_agent.tools.search_providers.httpx.stream") as stream, patch("builtins.print") as out):
            hit = dict(title="Blue", url="https://example.org/colors")
            stream.return_value.__enter__.return_value = httpx.Response(200, json={"web": {"results": [hit]}})
            store.return_value.list_artifacts.return_value = []
            run_trials.worker(self.home, "gpt", "llm", "off", 0, 0, "brave")
        self.assertEqual(client.call_args.kwargs["key"], SecretStr("model-only"))
        self.assertEqual(stream.call_args.kwargs["headers"]["X-Subscription-Token"], "search-only")
        self.assertNotIn("model-only", str(stream.call_args))
        row = json.loads(out.call_args.args[0])
        self.assertEqual(row["answer"], "[redacted] [redacted]")
        self.assertEqual(row["search_requests"], 1)
        self.assertNotIn("frame_batches", row)
        self.assertNotIn("method_trace", row)
        self.assertEqual((row["search_provider"], row["searches"], row["search_events"]), ("brave", 1, [event]))

    def test_opt_in_trace_links_plan_and_reader_without_credential_echoes(self):
        from gaia_agent.memory.working_memory import WorkingMemory

        self.worker_input("Which edition?")
        memory = WorkingMemory()
        memory.add("retrieve_webpage", "Blue model-only", urls=["https://example.org/catalog"])
        plan = dict(understanding=dict(goal="Check edition", givens=[], constraints=[], open_questions=[]),
                    output_contract=dict(kind="word"), subgoals=[dict(id="color", target="color",
                    depends_on=[], success_criteria="One color from the edition record")])
        execution = dict(calculator=False, selection_unit="page", selection_rule="Mentions an edition")
        decision = dict(stopped="Limit", searches=["search-only catalog"])

        def fake_agent(agent, trial, **kwargs):
            TrialModels(trial, GPT, {}, False, 20, 300)
            run = dict(memory=memory, plans=[plan], execution=execution, decision_context=decision)
            return Mock(last_run=run, return_value=Mock(answer="Blue"))

        with (patch("sys.stdin", StringIO('{"openai":"model-only","brave":"search-only"}')),
              patch("sys.addaudithook"), patch("gaia_agent.memory.EvidenceStore") as store,
              patch.object(config, "create_client"), patch("openai.DefaultHttpxClient"),
              patch("gaia_agent.create_agent", side_effect=fake_agent), patch("builtins.print") as out):
            store.return_value.list_artifacts.return_value = []
            run_trials.worker(self.home, "gpt", "llm", "off", 0, 0, "brave", trace_methods=True)
        trace = json.loads(out.call_args.args[0])["method_trace"]
        self.assertEqual(trace["methods"], [plan])
        self.assertEqual(trace["execution"], execution)
        self.assertNotIn("calculator", trace["methods"][0])
        self.assertEqual(trace["searches"], ["[redacted] catalog"])
        self.assertEqual(trace["web"], [dict(id="e1", tool="retrieve_webpage", failed=False,
                                            text="Blue [redacted]", urls=["https://example.org/catalog"])])

    def test_final_mode_child_records_candidate_separately_from_final_answer(self):
        from gaia_agent.memory.working_memory import WorkingMemory

        self.worker_input("Which color?")

        def fake_agent(agent, trial, **kwargs):
            self.assertEqual(kwargs["answer_mode"], "final")
            self.assertNotIn("verify_answer", kwargs)
            models = TrialModels(trial, GPT, {}, False, 20, 300)
            models.budget.charge_model_request("director")
            models.budget.charge_model_request("final_decision", final=True)
            run = dict(memory=WorkingMemory(), decision_context=dict(proposal="Blue [details]"))
            return Mock(last_run=run, return_value=Mock(answer="Blue"))

        args = ["run_trials", str(self.home), "gpt", "--child", "0", "0", "--answer-mode", "final", "--trace-methods"]
        with (patch("sys.argv", args), patch("sys.stdin", StringIO('{"openai":"test-key"}')),
              patch("sys.addaudithook"), patch.object(run_trials.os, "umask"),
              patch("gaia_agent.memory.EvidenceStore") as store, patch.object(config, "create_client"),
              patch("openai.DefaultHttpxClient"), patch("gaia_agent.create_agent", side_effect=fake_agent),
              patch("builtins.print") as out):
            store.return_value.list_artifacts.return_value = []
            run_trials.main()
        row = json.loads(out.call_args.args[0])
        self.assertEqual((row["answer_mode"], row["verify_answer"], row["used_final"]), ("final", False, True))
        self.assertEqual(row["calls_by_role"], {"director": 1, "final_decision": 1})
        self.assertEqual(row["calls_by_model_role"], {"director": 1, "final_decision": 1})
        self.assertEqual((row["method_trace"]["proposal"], row["answer"]), ("Blue [details]", "Blue"))

    def test_frame_trace_survives_without_aggregation_and_redacts_credentials(self):
        self.worker_input("Which colors?")
        reply = FrameBatch(rows=[dict(position=2, labels=["blue", "blue"], uncertain=["search-only"],
                                      note="model-only on left"),
                                 dict(position=1, labels=[], uncertain=[], note="")])

        def fake_agent(agent, trial, **kwargs):
            from gaia_agent.tools import toolbox

            TrialModels(trial, GPT, {}, False, 20, 300)
            toolbox.collect_frames()
            return Mock(last_run={}, return_value=Mock(answer="2"))

        def inspect(*, on_batch):
            on_batch("file_1", "colors model-only", [0.2, 0.6], reply)

        with (patch("sys.stdin", StringIO('{"openai":"model-only","brave":"search-only"}')),
              patch("sys.addaudithook"), patch("gaia_agent.memory.EvidenceStore") as store,
              patch.object(config, "create_client"), patch("openai.DefaultHttpxClient"),
              patch("gaia_agent.tools.toolbox.collect_frames", side_effect=inspect),
              patch("gaia_agent.create_agent", side_effect=fake_agent), patch("builtins.print") as out):
            store.return_value.list_artifacts.return_value = []
            run_trials.worker(self.home, "gpt", "llm", "off", 0, 0, "brave", trace_frames=True)
        batch, = json.loads(out.call_args.args[0])["frame_batches"]
        self.assertEqual(batch["query"], "colors [redacted]")
        self.assertEqual(batch["seconds"], [0.2, 0.6])
        self.assertEqual(batch["rows"], [dict(position=2, labels=["blue", "blue"], uncertain=["[redacted]"],
                                               note="[redacted] on left"), reply.rows[1].model_dump()])

    def test_worker_must_use_the_requested_model_for_both_roles(self):
        nano = "gpt-5.4-nano"
        with patch("scripts.run_trials.subprocess.run") as run:
            for text, vision in ((GPT, nano), (nano, GPT)):
                row = dict(slots_erased=True, model=text, vision_model=vision, verify_answer=False,
                           answer_mode="final", error="", calls_by_role={"final_decision": 1})
                run.return_value = subprocess.CompletedProcess([], 0, stdout=json.dumps(row))
                with self.assertRaisesRegex(RuntimeError, "Unexpected GPT model"):
                    launch(self.home, "gpt", 0, 0, SecretStr("synthetic"), gpt_model=nano)
                self.assertEqual(run.call_args.args[0][-4:], ["--gpt-model", nano, "--answer-mode", "final"])
        self.assertFalse(list(self.home.glob("attempts/*/*.json")))

    def test_denied_brave_key_stays_on_stdin_and_leaves_attempt_pending(self):
        event = dict(provider="brave", status=403, outcome="search_auth", kept=0)
        with patch("scripts.run_trials.subprocess.run") as run:
            for backend, provider in (("qwen", "auto"), ("gpt", "brave")):
                row = dict(slots_erased=True, search_provider=provider, search_events=[event],
                           verify_answer=False, answer_mode="final", error="ToolUnavailable")
                run.return_value = subprocess.CompletedProcess([], 0, stdout=json.dumps(row))
                key = SecretStr("model-only") if backend == "gpt" else None
                with self.assertRaisesRegex(RuntimeError, "Brave.*pending"):
                    launch(self.home, backend, 0, 0, key, brave_key=SecretStr("search-only"), fallback=provider == "auto")
                args, options = run.call_args
                self.assertEqual(args[0][-4:], ["--search-provider", provider, "--answer-mode", "final"])
                expected = {"brave": "search-only"}
                if key:
                    expected["openai"] = "model-only"
                self.assertEqual(json.loads(options["input"]), expected)
                for value in expected.values():
                    self.assertNotIn(value, str((args, options["env"])))
        self.assertFalse(list(self.home.glob("attempts/*/*.json")))

    def test_a_search_plan_limit_stops_the_batch_and_leaves_the_attempt_pending(self):
        with patch("scripts.run_trials.subprocess.run") as run:
            for provider, status in (("tavily", 432), ("brave", 402)):
                event = dict(provider=provider, status=status, outcome="search_quota", kept=0)
                row = dict(slots_erased=True, search_provider=provider, search_events=[event],
                           verify_answer=False, answer_mode="final", error="ToolUnavailable")
                run.return_value = subprocess.CompletedProcess([], 0, stdout=json.dumps(row))
                keys = dict(tavily_key=SecretStr("search-only")) if provider == "tavily" else dict(
                    brave_key=SecretStr("search-only"))
                with self.assertRaisesRegex(RuntimeError, f"{provider.title()} search plan limit.*pending"):
                    launch(self.home, "gpt", 0, 0, SecretStr("model-only"), **keys)
        self.assertFalse(list(self.home.glob("attempts/*/*.json")))

    def test_worker_records_outage_and_retry_cost_without_a_prediction(self):
        self.worker_input("Which color?")
        retry = dict(tool="web_search", code="rate_limited", attempt=1, wait_seconds=5)

        def fake_agent(agent, trial, **kwargs):
            models = TrialModels(trial, GPT, {}, False, kwargs["max_calls"], kwargs["timeout"])
            models.tool_retries = [retry]
            trial.receipts.append(dict(model=GPT, input_tokens=100, output_tokens=10, estimated_usd=0.001))
            return Mock(last_run=None, side_effect=ToolUnavailable("web_search", "rate_limited", 2))

        with (patch("sys.stdin", StringIO('{"openai":"test-key"}')), patch("sys.addaudithook"),
              patch("gaia_agent.memory.EvidenceStore") as store, patch.object(config, "create_client"),
              patch("openai.DefaultHttpxClient"), patch("gaia_agent.create_agent", side_effect=fake_agent),
              patch("builtins.print") as out):
            store.return_value.list_artifacts.return_value = []
            run_trials.worker(self.home, "gpt", "code", "off", 0, 2)
        row = json.loads(out.call_args.args[0])
        self.assertEqual(row["max_calls"], 50)
        self.assertEqual((row["error"], row["answer"], row["verified"]), ("ToolUnavailable", "", False))
        self.assertEqual((row["status"], row["failed_tool"], row["tool_error_code"], row["tool_attempts"]),
                         ("tool_unavailable", "web_search", "rate_limited", 2))
        self.assertEqual((row["estimated_usd"], row["tool_retries"]), (0.001, [retry]))

    def test_auto_counts_public_failures_and_the_brave_fallback_as_one_query(self):
        key = SecretStr("search-only")
        trial = Trial(self.home, "Which color?", 0, brave_key=key, fallback=True)
        model = TrialModels(trial, QWEN, {}, False, 20, 300)
        hit = ("Blue", "https://example.org/colors", "")
        with (patch("gaia_agent.benchmark.live_search._get", side_effect=OSError),
              patch("gaia_agent.benchmark.live_search._public_link", return_value=True),
              patch("gaia_agent.tools.search_providers.indexed_hits", return_value=[hit]) as brave):
            _, links = model.search("blue", technical=True)
        brave.assert_called_once_with("blue", key, provider="brave")
        self.assertEqual(links, [hit[1]])
        self.assertEqual(trial.searches, 1)
        self.assertGreater(len(trial.search_events), 1)
        self.assertEqual(trial.search_events[-1]["provider"], "brave")

    def test_each_prediction_starts_empty_and_removes_all_generated_files(self):
        homes = []

        def simulate(args, **options):
            work = Path(options["cwd"])
            self.assertFalse(list(work.iterdir()))
            self.assertNotIn("OPENAI_API_KEY", options["env"])
            self.assertEqual(work, Path(options["env"]["TMPDIR"]))
            homes.append(work)
            (work / "evidence").write_text("never shared")
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps(dict(
                slots_erased=True, error="", calls=3, seconds=2.8, answer_mode="final",
                verify_answer=False, calls_by_role={"final_decision": 1})))

        with patch("scripts.run_trials.subprocess.run", side_effect=simulate), patch("builtins.print"):
            for slot in (0, 1, 0):
                launch(self.home, "qwen", 0, slot, None)
        self.assertEqual(len(set(homes)), 2)
        self.assertFalse(any(work.exists() for work in homes))
        for path in self.home.glob("attempts/*/00.json"):
            self.assertTrue(json.loads(path.read_text())["cache_cleared"])

    def test_unreviewed_worker_must_skip_the_evaluator(self):
        row = dict(slots_erased=True, error="", calls=2, seconds=0.1, verify_answer=False)
        with patch("scripts.run_trials.subprocess.run") as run, patch("builtins.print"):
            for fields in ({"verify_answer": True}, {"verified": True}, {"attempts_reviewed": 1},
                           {"calls_by_role": {"evaluator": 1}}, {"calls_by_role": {"answer_evaluator": 1}}):
                run.return_value = subprocess.CompletedProcess([], 0, stdout=json.dumps(row | fields))
                with self.subTest(fields=fields), self.assertRaisesRegex(RuntimeError, "answer verification"):
                    launch(self.home, "qwen", 0, 0, None, answer_mode="direct")
            run.return_value = subprocess.CompletedProcess([], 0, stdout=json.dumps(row))
            launch(self.home, "qwen", 0, 0, None, answer_mode="direct")
            self.assertEqual(run.call_args.args[0][-2:], ["--answer-mode", "direct"])
            saved = json.loads((self.home / "attempts/qwen-llm-off/00.json").read_text())
            self.assertFalse(saved["verify_answer"])

    def test_default_worker_can_withhold_but_cannot_submit_without_selection(self):
        row = dict(slots_erased=True, error="", calls=2, seconds=0.1, verify_answer=False,
                   answer_mode="final", submission_status="unresolved")
        with patch("scripts.run_trials.subprocess.run") as run, patch("builtins.print"):
            run.return_value = subprocess.CompletedProcess([], 0, stdout=json.dumps(row | {"answer": "guess"}))
            with self.assertRaisesRegex(RuntimeError, "Missing final decision"):
                launch(self.home, "qwen", 0, 0, None)
            run.return_value = subprocess.CompletedProcess([], 0, stdout=json.dumps(row | {"answer": ""}))
            launch(self.home, "qwen", 0, 0, None)
            saved = json.loads((self.home / "attempts/qwen-llm-off/00.json").read_text())
            self.assertEqual((saved["answer"], saved["submission_status"]), ("", "unresolved"))

    def test_final_mode_worker_must_run_a_final_decision(self):
        row = dict(slots_erased=True, error="", calls=3, seconds=0.1, verify_answer=False)
        with patch("scripts.run_trials.subprocess.run") as run, patch("builtins.print"):
            for fields in ({"answer_mode": "direct"}, {"answer_mode": "final"}):
                run.return_value = subprocess.CompletedProcess([], 0, stdout=json.dumps(row | fields))
                with self.subTest(fields=fields), self.assertRaises(RuntimeError):
                    launch(self.home, "qwen", 0, 0, None, answer_mode="final")
            row.update(answer_mode="final", calls_by_role={"final_decision": 1})
            run.return_value = subprocess.CompletedProcess([], 0, stdout=json.dumps(row))
            launch(self.home, "qwen", 0, 0, None, answer_mode="final")
            self.assertEqual(run.call_args.args[0][-2:], ["--answer-mode", "final"])

    def test_rejected_initial_planner_stops_the_batch(self):
        row = dict(slots_erased=True, error="BadRequestError", calls=1, seconds=0.1,
                   verify_answer=False, answer_mode="final",
                   model_errors=[{"role": "planner", "status": 400}])
        with patch("scripts.run_trials.subprocess.run") as run, patch("builtins.print"):
            run.return_value = subprocess.CompletedProcess([], 0, stdout=json.dumps(row))
            with self.assertRaisesRegex(RuntimeError, "initial planner"):
                launch(self.home, "gpt", 0, 0, SecretStr("synthetic"))
        self.assertTrue((self.home / "attempts/gpt-llm-off/00.json").exists())

    def test_disconnect_stops_the_batch_and_preserves_partial_usage(self):
        destination = self.home / "attempts/gpt-llm-on/00.json"
        with patch("scripts.run_trials.subprocess.run") as run, patch("builtins.print"):
            for replies, message in [(0, "still pending"), (1, "Saved the interrupted attempt")]:
                row = dict(slots_erased=True, error="APIConnectionError", calls=replies + 1,
                           verify_answer=False, answer_mode="final",
                           text_calls=replies, seconds=2, input_tokens=100 * replies)
                run.return_value = subprocess.CompletedProcess([], 0, stdout=json.dumps(row))
                with self.assertRaisesRegex(RuntimeError, message):
                    launch(self.home, "gpt", 0, 1, SecretStr("synthetic"))
                self.assertEqual(destination.exists(), bool(replies))
            self.assertEqual(json.loads(destination.read_text())["input_tokens"], 100)
