"""Model-aware evidence sizing, request accounting and shared workflow behavior."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from pydantic import BaseModel

from gaia_agent import CodeAgent, ContextConfig, LLMAgent
from gaia_agent.agents.answer_selection import final_input
from gaia_agent.agents.code.controller import CodeAgentController
from gaia_agent.agents.llm.controller import LLMAgentController
from gaia_agent.benchmark.course import Task
from gaia_agent.benchmark.trial_models import Trial
from gaia_agent.memory import WorkingMemory
from gaia_agent.memory.summaries import Excerpts
from gaia_agent.memory.tokens import counting_method, token_count
from gaia_agent.models import Models


MODEL = "gpt-5.6-luna"


class Reply(BaseModel):
    answer: str


def manager():
    return Models(Mock(), MODEL, {}, False, 50, 300)


class TokenTests(unittest.TestCase):
    def test_empty_registry_and_no_downloads_even_on_first_use(self):
        # A fresh process is important. Other tests may already have loaded a vocabulary.
        check = """
import sys
def offline(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo'):
        raise AssertionError('The tokenizer needs to work offline')
sys.addaudithook(offline)
from tiktoken import registry
from gaia_agent.memory.tokens import token_count
registry.ENCODINGS.clear()
print(token_count('The red light is still on and there are two additional references to it.', 'gpt-5.6-luna'))
print(token_count('Hello, world!', 'gpt-4'))
"""
        result = subprocess.run([sys.executable, "-B", "-c", check], check=True, capture_output=True,
                                text=True, timeout=30, cwd=Path(__file__).resolve().parents[1],
                                env={"PYTHON_DOTENV_DISABLED": "1", "TIKTOKEN_CACHE_DIR": ""})
        self.assertEqual(result.stdout.split(), ["15", "4"])

    def test_ordinary_unicode_including_special_token_literals_and_escaped_json(self):
        # Counts verified against tiktoken's o200k_base.encode_ordinary.
        value = {"note": "سلام\t🚙\nZoë, 缺失. <|endoftext|>", "rows": [2, 4]}
        self.assertEqual(token_count(value, MODEL), 30)
        self.assertEqual(token_count('世界 😀 española \r\n"\t', MODEL), 6)
        self.assertEqual(token_count(value, "private-deployment"), 67)
        self.assertEqual(counting_method("private-deployment"), "utf8_bytes")
        self.assertEqual(counting_method("gpt-4"), "cl100k_base")

    def test_count_sources_beyond_both_reader_and_request_limits_before_trimming(self):
        # A large source needs sizing before the builder can choose an excerpt.
        for model in (MODEL, "gpt-4"):
            with self.subTest(model=model):
                self.assertEqual(token_count(" available" * 111_000, model), 111_000)
                self.assertEqual(token_count(" /" * 220_000, model), 220_000)

    def test_window_overrides_snapshots_and_unknown_deployments(self):
        config = ContextConfig(model_tokens={MODEL: 28_000, "gpt-5.4-mini": 2_000_000})
        self.assertEqual(config.capacity(MODEL + "-2026-02-01"), 28_000)
        self.assertEqual(config.capacity("gpt-5.4-mini"), 400_000)
        self.assertEqual(config.capacity("other"), 128_000)
        self.assertEqual(ContextConfig(default_capacity=40_000).capacity(MODEL), 40_000)
        for kwargs in ({"initial_tokens": 0}, {"role_targets": {"planner": False}}, {"adaptive": 1},
                       {"model_tokens": {"local": 0}}, {"output_tokens": -300}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ContextConfig(**kwargs)

    def test_overhead_is_charged_once_and_role_maximum_reserves_retries(self):
        models = manager()
        models.overrides["director"] = "private-deployment"
        models.role_options["director"] = {"max_output_tokens": 700}
        memory = WorkingMemory(models=models, question="Why?" * 300,
                               context=ContextConfig(default_capacity=24_000))
        builder = memory.context
        prompt = {"question": memory.question, "attachments": [{"name": "table.ods"}]}
        args = dict(instructions="Read carefully.", schema=Reply, attachments=prompt["attachments"])
        self.assertEqual(builder.evidence_budget("director", **args),
                         builder.evidence_budget("director", other_inputs=prompt, **args))
        director = builder.evidence_budget("director", **args)
        final = builder.evidence_budget("final_decision", **args)
        self.assertEqual(director - final, 16_384 - 700)
        self.assertEqual(builder.evidence_budget("final_decision", other_inputs={"large": "Ω" * 8000}), 0)
        self.assertEqual(builder.page("final_decision").rows.allocation["counter"], "utf8_bytes")


class AdaptiveContextTests(unittest.TestCase):
    def test_selected_quote_is_measured_independently_of_the_rest_of_the_source(self):
        models = manager()
        quote = " station" * 280
        models.structured = Mock(return_value=Excerpts(passages=[quote]))
        memory = WorkingMemory(models=models, question="Identify the station.")
        memory.add("notice", "🌊" * 2600 + quote)
        page = memory.context.page("director", token_budget=600)
        self.assertEqual(page.rows[0]["text"], quote)
        self.assertTrue(page.rows[0]["partial"])
        self.assertLessEqual(page.tokens_used, 600)
        models.structured.assert_called_once()

    def test_expansion_precedes_summary_and_only_depends_on_this_request(self):
        models = manager()
        memory = WorkingMemory(models=models, question="What was received?")
        source = memory.add("read_document", " item" * 23_000 + " final invoice.")
        other = memory.add("read_document", "First shipment signed.")
        with patch.object(models, "structured", side_effect=AssertionError("Unnecessary summary")):
            for role, base in (("planner", 8000), ("researcher", 16_000), ("director", 16_000),
                               ("final_decision", 32_000), ("code_writer", 16_000)):
                with self.subTest(role=role):
                    page = memory.context.page(role)
                    self.assertEqual(page.token_budget, 32_000)
                    self.assertEqual(page.tokens_used, token_count(page.rows, MODEL))
                    self.assertEqual([r["text"] for r in page.rows], [source.text, other.text])
                    small = memory.context.page(role, ids=[other.id])
                    self.assertEqual(small.token_budget, base)
                    self.assertEqual(small.rows.allocation["available"], 1)
                    self.assertEqual(small.rows[0]["id"], other.id)

    def test_same_memory_under_fixed_and_adaptive_ceilings(self):
        memory = WorkingMemory(models=manager())
        item = memory.add("record", " orchard" * 54_000)
        for adaptive, limit, clipped in ((False, 50_000, True), (False, 60_000, False),
                                         (True, 60_000, False), (True, 40_000, True)):
            with self.subTest(adaptive=adaptive, limit=limit):
                memory.context.config = ContextConfig(adaptive=adaptive, default_tokens=limit)
                page = memory.context.page("final_decision")
                self.assertEqual(page.token_budget, limit)
                self.assertEqual(page.rows[0]["partial"], clipped)
                self.assertLessEqual(page.tokens_used, limit)
                self.assertEqual(page.rows.allocation["shortened"], int(clipped))
                if not clipped:
                    self.assertEqual(page.rows[0]["text"], item.text)
        self.assertEqual(memory.get(item.id).text, item.text)

    def test_duplicate_text_and_search_failures_do_not_buy_a_larger_page(self):
        memory = WorkingMemory(models=manager())
        for index in range(6):
            memory.add("reader", " receiver" * 7000, files=[str(index)])
        memory.add("search", " unavailable" * 15_000, failed=True)
        memory.add("reader", "Received.")
        with patch.object(memory.store, "read", wraps=memory.store.read) as read:
            page = memory.context.page("director", summarize=False)
        self.assertEqual(page.token_budget, 16_000)
        self.assertTrue(page.omitted_ids)
        self.assertEqual(sum(call.args[0] == memory.entries[0].raw_result_id for call in read.call_args_list), 1)
        self.assertEqual(page.rows[-1]["text"], "Received.")
        self.assertEqual(len(page.omitted_ids) + len(page.rows), len(memory.entries))

    def test_conflict_and_short_citation_survive_an_oversized_neighbour(self):
        for later in (True, False):
            with self.subTest(later=later):
                memory = WorkingMemory(models=manager())
                if later:
                    memory.add("audit", "Closed under the revised schedule.", kind="contradiction")
                memory.add("schedules", " available" * 111_000)
                if not later:
                    memory.add("audit", "Closed under the revised schedule.", kind="contradiction")
                for role in ("director", "researcher", "final_decision"):
                    page = memory.context.page(role, summarize=False)
                    self.assertEqual(page.omitted_ids, ())
                    self.assertGreater(page.tokens_used, 80_000)
                    self.assertLessEqual(page.tokens_used, 96_000)
                    finding = next(row for row in page.rows if row["tool"] == "audit")
                    self.assertFalse(finding["partial"])
                    self.assertEqual(finding["kind"], "contradiction")

    def test_comparable_long_readings_get_both_references_above_ceiling(self):
        memory = WorkingMemory(models=manager())
        for source in ("north", "south"):
            memory.add("archive", source + " record" * 58_000, files=[source])
        page = memory.context.page("final_decision")
        self.assertEqual([r["id"] for r in page.rows], ["e1", "e2"])
        self.assertEqual([r["continuation"]["source"] for r in page.rows], ["e1", "e2"])
        self.assertEqual(page.rows.allocation["shortened"], 2)
        self.assertLessEqual(page.tokens_used, page.token_budget)

    def test_role_window_and_explicit_limit_cannot_be_bypassed_by_expansion(self):
        models = manager()
        config = ContextConfig(role_tokens={"director": 19_000}, model_tokens={MODEL: 31_000})
        memory = WorkingMemory(models=models, context=config)
        source = memory.add("catalogue", " edition" * 30_000)
        for role, limit, expected in (("director", None, 19_000), ("director", 1700, 1700),
                                      ("researcher", 80_000, 31_000 - 8192),
                                      ("final_decision", None, 31_000 - 16_384)):
            with self.subTest(role=role, limit=limit):
                page = memory.context.page(role, token_budget=limit, summarize=False)
                self.assertLessEqual(page.token_budget, expected)
                self.assertLessEqual(page.tokens_used, page.token_budget)
                self.assertEqual(page.rows[0]["continuation"]["source"], source.id)

    def test_project_before_sizing_and_never_promote_expired_or_unassigned_inputs(self):
        memory = WorkingMemory(models=manager())
        old = memory.add("reader", " previous" * 25_000)
        retained = memory.add_observation("reader", "Latest revision", supersedes=old.id)
        memory.add("reader", " unrelated" * 35_000)
        reviewed = memory.context.page("program_reviewer", ids=[old.id, retained.id])
        self.assertEqual(reviewed.rows.allocation["available"], 1)
        self.assertEqual(reviewed.rows[0]["id"], retained.id)
        self.assertEqual(reviewed.token_budget, 16_000)
        projected = memory.context.page("code_writer", project_row=lambda row: dict(row, text=row["text"][:24]))
        self.assertEqual(projected.token_budget, 16_000)
        self.assertEqual(len(projected.rows), 2)


def completed():
    return dict(status="completed", output=[
        dict(type="message", role="assistant", content=[dict(type="output_text", text='{"answer":"ok"}')])],
                usage=dict(input_tokens=1024, output_tokens=7, total_tokens=1031), model=MODEL)


class WorkflowContextTests(unittest.TestCase):
    def test_both_agents_expand_the_actual_question_and_final_evidence_views(self):
        for agent_class, controller_class, role in (
                (LLMAgent, LLMAgentController, "director"), (CodeAgent, CodeAgentController, "researcher")):
            with self.subTest(agent=agent_class.__name__), patch(
                    "gaia_agent.agents.code.controller.PythonWorkspace") as workspace:
                workspace.return_value.wheels = {}
                client = Mock()
                parse = client.with_options.return_value.responses.with_raw_response.parse
                parse.return_value.http_response.json.return_value = completed()
                agent = agent_class(client=client, default_model=MODEL, search_provider="public")
                task = Task("batch", "Compare the recorded dates.")
                state, models, toolbox = agent._new_run(task, None, None, None)
                state.update(plan={}, requirements={})
                controller = controller_class(models, toolbox)
                earlier = state["memory"].add("archive", "Opening" + " record" * 21_000 + " in June.")
                latest = state["memory"].add("reader", "Review" + " entry" * 15_000 + " in August.")
                context = controller._context(state, role, instructions="Compare.", schema=Reply)
                models.structured(role, "Compare.", context, Reply)
                decision = final_input(state, "June, August", "Complete.")
                models.structured("final_decision", "Decide.", decision, Reply, final=True)
                self.assertEqual(len(models.usage), 2)
                for call, usage in zip(parse.call_args_list, models.usage, strict=True):
                    self.assertNotIn("evidence_context", call.kwargs)
                    prompt = json.loads(call.kwargs["input"])
                    self.assertNotIn("evidence_context", prompt)
                    self.assertEqual([r["text"] for r in prompt["evidence"]], [earlier.text, latest.text])
                    trace = usage["evidence_context"]
                    self.assertEqual(trace["allocated"], 64_000)
                    self.assertEqual(trace["ceiling"], 96_000)
                    self.assertEqual(trace["sent"], token_count(prompt["evidence"], MODEL))
                    self.assertEqual(trace["included"], 2)
                    self.assertEqual((trace["shortened"], trace["omitted"]), (0, 0))
                    self.assertEqual(usage["input_tokens"], 1024)  # authoritative provider receipt

    def test_each_attempt_carries_accounting_without_changing_request_or_cost(self):
        models = manager()
        memory = WorkingMemory(models=models)
        memory.add("lookup", "The report was filed on Tuesday.")
        readings = memory.context.rows("final_decision")
        interrupted = dict(status="incomplete", output=[], incomplete_details={"reason": "max_output_tokens"})
        parse = models.client.with_options.return_value.responses.with_raw_response.parse
        parse.return_value.http_response.json.side_effect = [interrupted, completed()]
        self.assertEqual(models.structured("final_decision", "Choose", {"evidence": readings},
                                           Reply, final=True).answer, "ok")
        self.assertEqual([row["max_output_tokens"] for row in models.usage], [8192, 16_384])
        self.assertEqual(models.usage[0]["evidence_context"], models.usage[1]["evidence_context"])
        self.assertEqual(parse.call_args_list[0].kwargs["input"], parse.call_args_list[1].kwargs["input"])
        trial = Trial(Path(), "", 0)
        trial.models = models
        trial.meter(httpx.Response(200, json=completed(), request=httpx.Request("POST", "https://mock.invalid/")))
        self.assertEqual(trial.receipts[0]["evidence_context"], models.usage[-1]["evidence_context"])
        self.assertEqual(trial.receipts[0]["input_tokens"], 1024)

    def test_no_evidence_budget_is_visible_without_losing_the_original(self):
        models = manager()
        models.overrides["planner"] = "mock-window"
        memory = WorkingMemory(models=models, context=ContextConfig(model_tokens={"mock-window": 1500}))
        original = memory.add("note", "Two amendments remain unsigned.")
        rows = memory.context.findings("planner")
        self.assertEqual(rows[0]["omitted_records"], 1)
        self.assertEqual(rows.allocation["allocated"], 0)
        self.assertEqual(rows.allocation["omitted"], 1)
        self.assertEqual(rows.allocation["counter"], "utf8_bytes")
        self.assertEqual(memory.context.rows("director")[0]["text"], original.text)

    def test_share_only_complete_text_keep_every_source_and_check_originals(self):
        models = manager()
        memory = WorkingMemory(models=models, question="Identify the issuing records.")
        sources = [memory.add("reader", " same notice" * 4100, files=[str(index)],
                              provenance={"issuer": str(index)}) for index in range(10)]
        for role in ("director", "researcher"):
            view = memory.context.findings(role, summarize=False)
            self.assertEqual(len(view), len(sources))
            self.assertEqual(view.allocation["allocated"], 16_000)
            self.assertEqual([row["id"] for row in view], [item.id for item in sources])
            self.assertTrue(all(row["same_text_as"] == "e1" for row in view[1:]))
            self.assertEqual([row["provenance"]["issuer"] for row in view], [str(i) for i in range(10)])
            self.assertLessEqual(token_count(view, MODEL), view.allocation["allocated"])
        state = dict(question=memory.question, memory=memory, plan={}, requirements={}, attempts=[], steps=10)
        context = final_input(state, "", "Compare")
        self.assertEqual(len(context["evidence"]), len(sources))
        for item, row in zip(sources, context["evidence"], strict=True):
            self.assertEqual(row["text"], item.text)
            self.assertEqual(row["files"], item.files)
        with patch.object(models, "_parse") as serialize:
            models.structured("final_decision", "Compare.", context, Reply, final=True)
        request = json.loads(serialize.call_args.args[2])
        self.assertTrue(all(row["same_text_as"] == "e1" for row in request["evidence"][1:]))
        self.assertEqual(serialize.call_args.kwargs["evidence_context"]["shared"], 9)
        self.assertLess(serialize.call_args.kwargs["evidence_context"]["sent"], 16_000)
        independent = memory.context.page("code_writer", token_budget=16_000)
        self.assertTrue(independent.omitted_ids)
        self.assertTrue(all(row.get("text") for row in independent.rows))

    def test_no_alias_to_clipped_or_inactive_record_and_no_cross_page_references(self):
        memory = WorkingMemory(models=manager(), context=ContextConfig(default_tokens=2600))
        for index in range(4):
            memory.add("notice", " entry" * 4000, files=[str(index)])
        memory.reject_observation("e1", "Withdrawn.")
        cursor = 0
        seen = set()
        while cursor is not None:
            rows = memory.context.findings("director", cursor=cursor, summarize=False)
            self.assertTrue(all(row.get("text_truncated") and "same_text_as" not in row for row in rows))
            for row in rows:
                self.assertNotIn(row["id"], seen)
                seen.add(row["id"])
            cursor = rows[-1].get("next_cursor")
        self.assertEqual(seen, {"e2", "e3", "e4"})
