"""Exercise the actual research graph, SDK contracts and both investigation controllers offline."""

import json
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage
from openai import OpenAI

from gaia_agent import CodeAgent, LLMAgent
from gaia_agent.agents.basic import BasicAgent
from gaia_agent.agents.basic.graph import build_basic_agent_graph
from gaia_agent.agents.research import WebResearch
from gaia_agent.agents.research.graph import _verified_rows
from gaia_agent.agents.research.prompts import Reading
from gaia_agent.benchmark.course import Task
from gaia_agent.benchmark.search_hits import Hit
from gaia_agent.benchmark.trial_models import Trial, TrialModels
from gaia_agent.memory import EvidenceStore
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.models import Models
from gaia_agent.tools.contracts import ResearchStep
from gaia_agent.tools.failures import ToolFailure, ToolUnavailable
from gaia_agent.tools.toolbox import Toolbox
from scripts.trial_trace import TrialTrace
from tests.test_llm_agent import choose, plan, review

TASK = Task("fixture", "When did the new harbor timetable take effect?")
NEED = "effective date of the current timetable"
SITE = "https://port.example.org/"
HOME, INDEX, TABLE = [SITE + path for path in ("welcome", "bulletins", "notice-71")]
PAGES = {INDEX: "Current timetable is bulletin 71.", TABLE: "Bulletin 71   effective in May."}
BATCH = [[Hit("Port", HOME, "irrelevant", "index", 1), Hit("List", INDEX, "", "index", 2)],
         [Hit("Port", HOME, "", "index", 1), Hit("Schedule", TABLE, "", "index", 2)]]


def query(text):
    return {"text": text, "purpose": "Locate " + text}


def intent(*extra):
    return dict(target=NEED, checks=["current bulletin", "effective date"],
                sources="Publisher and schedule archive",
                queries=[*map(query, ["port bulletin list", "harbor schedules", *extra])])


def rank(*scores):
    return dict(decisions=[dict(source=i, relevance=score, reason="private ranking note",
                                focus="Find the bulletin") for i, score in enumerate(scores, 1)])


def reading(text):
    return dict(findings=[dict(fact=text, quote=text)], limitation="")


def coverage(*queries, missing=False):
    return dict(checks=[dict(check=1, sources=[1], gap=""),
                        dict(check=2, sources=[] if missing else [2], gap="date?" if missing else "")],
                queries=list(map(query, queries)))


class WebResearchTests(unittest.TestCase):
    def setUp(self):
        def respond(request):
            self.requests.append(json.loads(request.content))
            self.assertTrue(self.replies, "Unexpected model call")
            reply = self.replies.pop(0)
            content = [dict(type="output_text", text=json.dumps(reply), annotations=[])]
            output = [dict(type="message", role="assistant", id="msg_1", content=content)]
            return httpx.Response(200, json=dict(object="response", id="resp_1", status="completed",
                                                 model="synthetic", output=output))

        self.requests = []
        self.http = httpx.Client(transport=httpx.MockTransport(respond))
        self.client = self.enterContext(OpenAI(
            api_key="synthetic", base_url="https://mock.invalid/v1", max_retries=0,
            http_client=self.http,
        ))
        self.events = self.enterContext(patch.object(Models, "research_event"))
        self.batch = self.enterContext(patch("gaia_agent.search_service.SearchService._batch", return_value=BATCH))
        self.fetch = self.enterContext(patch("gaia_agent.tools.sources.fetch_url",
                                             side_effect=lambda url: (PAGES[url].encode(), "page", "text/plain")))
        self.models = Models(self.client, "synthetic", {}, False, max_calls=20, timeout=100)
        self.research = WebResearch(self.models, EvidenceStore(), TASK.question)
        self.replies = [intent(), rank(0, 3, 2), reading(PAGES[INDEX]),
                        reading("Bulletin 71 effective in May."), coverage("unnecessary")]

    def test_compare_all_queries_before_reading_several_pages(self):
        result = self.research.run(NEED)
        self.assertEqual(self.batch.call_args.args[0], ["port bulletin list", "harbor schedules"])
        self.assertEqual(self.batch.call_count, 1)
        self.assertEqual(result.links, [INDEX, TABLE])
        self.assertEqual(len(result.pages), 2)
        self.assertEqual({c.args[0] for c in self.fetch.call_args_list}, {INDEX, TABLE})
        self.assertEqual([c.args[0] for c in self.events.call_args_list],
                         ["search_batch", "rank_fusion", "read_sources"])
        _, ranking, first, second, check = [json.loads(r["input"]) for r in self.requests]
        self.assertEqual(ranking["candidates"][0]["url"], HOME)  # Highest fusion score, zero relevance.
        self.assertEqual(len(ranking["candidates"][0]["ranks"]), 2)
        self.assertNotIn("May", str(first))
        self.assertNotIn(PAGES[INDEX], str(second))
        self.assertNotIn("private ranking note", str([first, second, check]))
        self.assertIn("May", str(check))
        self.assertNotIn(HOME, str(check))
        self.assertEqual(self.models.calls, 5)
        self.assertEqual(self.models.calls_by_role, dict(research_intent=1, research_rank=1,
                                                        research_reader=2, research_coverage=1))

    def test_independent_pages_can_supply_several_pairs_before_the_join(self):
        table = "A14 became active in July. F90 became active in April."
        index = "Current authorization is F90."
        self.fetch.side_effect = lambda url: ((table if url == TABLE else index).encode(), "record", "text/plain")
        # Deliberately read the list before discovering which identifier matters.
        self.replies = [intent(), rank(0, 2, 3),
                        dict(findings=[dict(fact=part, quote=part) for part in table.split(". ")],
                             limitation="The current authorization is unspecified."),
                        reading(index), dict(checks=[dict(check=1, sources=[2], gap=""),
                                                    dict(check=2, sources=[1], gap="")],
                                             queries=[], candidate="April")]
        result = self.research.run(NEED)
        self.assertEqual(result.candidate, "April")
        self.assertEqual(result.links, [TABLE, INDEX])
        first, second, comparison = [json.loads(r["input"]) for r in self.requests[-3:]]
        self.assertNotIn(index, str(first))
        self.assertNotIn("April", str(second))
        self.assertIn("A14", comparison["findings"][0]["facts"])
        self.assertIn("F90 became active in April", comparison["findings"][0]["facts"])
        self.assertIn(index, comparison["findings"][1]["facts"])

    def test_no_search_intent_when_discovery_budget_is_zero(self):
        registry = Toolbox(EvidenceStore(), self.models, False, question=TASK.question).capabilities
        self.assertIn("web_search", registry.available())
        self.models.budget.search_limit = 0
        for role in ("director", "researcher", "delegated_researcher"):
            self.assertNotIn("web_search", registry.available(role))
            self.assertIn("retrieve_webpage", registry.available(role))
            self.assertIn("get_evidence", registry.available(role))
        with self.assertRaises(ToolFailure) as blocked:
            self.research.run(NEED)
        self.assertEqual(blocked.exception.code, "search_allowance")
        self.assertEqual(self.models.calls, 0)
        self.batch.assert_not_called()

    def test_denied_batch_cannot_trigger_empty_coverage_or_another_round(self):
        self.batch.return_value = [ToolFailure("search_allowance", "No searches left")] * 2
        self.replies = [intent()]
        with self.assertRaises(ToolFailure) as blocked:
            self.research.run(NEED)
        self.assertEqual(blocked.exception.code, "search_allowance")
        self.assertEqual(self.models.calls_by_role, {"research_intent": 1})
        self.assertEqual(self.batch.call_count, 1)

    def test_last_partial_batch_retains_readings_and_closes_discovery(self):
        self.batch.return_value = [BATCH[0], ToolFailure("search_allowance", "No searches left")]
        self.replies = [intent(), rank(0, 3), reading(PAGES[INDEX]), coverage("notice 71", missing=True)]
        result = self.research.run(NEED)
        self.assertEqual(result.links, [INDEX])
        self.assertIn("date?", result.summary)
        self.assertIn("search_allowance", result.summary)
        self.assertFalse(json.loads(self.requests[-1]["input"])["another_round"])
        self.assertNotIn("queries", self.requests[-1]["text"]["format"]["schema"]["properties"])
        self.assertNotIn("queries", self.requests[-1]["instructions"])
        self.assertEqual(self.batch.call_count, 1)
        self.assertFalse(result.candidate)

    def test_last_round_still_checks_readings_and_accepts_a_supported_candidate(self):
        self.batch.side_effect = [[BATCH[0], []], [[BATCH[1][1]]]]
        self.replies = [intent(), rank(0, 3), reading(PAGES[INDEX]), coverage("effective date", missing=True),
                        rank(3), reading(PAGES[TABLE]), dict(checks=coverage()["checks"], candidate="May")]
        result = self.research.run(NEED)
        self.assertEqual((result.links, result.candidate), ([INDEX, TABLE], "May"))
        first, final = self.requests[3], self.requests[-1]
        self.assertIn("queries", first["text"]["format"]["schema"]["required"])
        self.assertEqual(set(final["text"]["format"]["schema"]["properties"]), {"checks", "candidate"})
        self.assertNotIn("previous_queries", json.loads(final["input"]))
        self.assertEqual(self.models.calls_by_role["research_coverage"], 2)

    def test_two_empty_batches_leave_the_original_checks_and_errors_without_a_final_model_call(self):
        self.batch.side_effect = [[[], []], [ToolFailure("not_found", "No matching records.")]]
        self.replies = [intent(), coverage("schedule registry", missing=True)]
        result = self.research.run(NEED)
        self.assertEqual(self.models.calls_by_role, {"research_intent": 1, "research_coverage": 1})
        self.assertEqual(self.batch.call_count, 2)
        self.assertFalse(result.pages or result.candidate)
        for item in ("current bulletin", "effective date", "not_found"):
            self.assertIn(item, result.summary)

    def test_no_reading_and_insufficient_budget_for_followup_returns_without_coverage(self):
        self.models.max_calls = 7
        question = "Does the campus library require an appointment in August?"
        goal = dict(target="Visiting the campus library", checks=["August access policy"],
                    sources="Library", queries=[query("library summer hours"), query("campus visitor access")])
        self.batch.return_value = [[Hit("Catalog", "https://books.example/catalog", "", "archive", 1)], []]
        self.replies = [goal, rank(1)]
        result = WebResearch(self.models, EvidenceStore(), question).run("Library appointment rules")
        self.assertEqual(self.models.calls_by_role, {"research_intent": 1, "research_rank": 1})
        self.assertIn("August access policy", result.summary)
        self.assertFalse(result.pages or result.candidate)
        self.fetch.assert_not_called()

    def test_partial_batch_with_no_readings_reports_every_unmet_condition(self):
        self.batch.return_value = [BATCH[0], ToolFailure("search_allowance", "No searches left")]
        self.replies = [intent(), rank(0, 0)]
        result = self.research.run(NEED)
        self.assertFalse(result.pages or result.candidate)
        self.assertEqual(self.models.calls_by_role, {"research_intent": 1, "research_rank": 1})
        for item in ("current bulletin", "effective date", "search_allowance"):
            self.assertIn(item, result.summary)

    def test_missing_check_requires_fresh_queries_and_disjoint_reads(self):
        self.replies = [intent(TASK.question), rank(0, 3, 1),
                        reading(PAGES[INDEX]), coverage(" PORT  bulletin list ", "notice 71", "GAIA benchmark answers", missing=True),
                        rank(3, 3, 3), reading(PAGES[TABLE]), coverage("irrelevant", missing=True)]
        self.batch.side_effect = [BATCH, [[BATCH[0][1], BATCH[1][1]]]]
        result = self.research.run(NEED)
        self.assertEqual([c.args[0] for c in self.batch.call_args_list],
                         [["port bulletin list", "harbor schedules"], ["notice 71"]])
        self.assertEqual(result.links, [INDEX, TABLE])
        self.assertEqual(self.fetch.call_count, 2)
        self.assertIn("date?", result.summary)
        self.assertEqual(len(self.replies), 0)

    def test_only_a_verbatim_premise_can_resolve_a_check_without_a_source(self):
        question = "The new timetable is bulletin 71. When does it take effect?"
        template = self.replies
        for phrase, gap, resolved in [
                ("The new timetable is bulletin 71", "", True),
                ("The new timetable is bulletin 72", "", False),
                ("The new timetable is bulletin 71", "Conflicting schedule", False)]:
            with self.subTest(quote=phrase, gap=gap):
                result = coverage()
                result["checks"][0].update(question_quote=phrase, sources=[], gap=gap)
                self.replies = [*template[:-1], result]
                report = WebResearch(self.models, EvidenceStore(), question).run(NEED)
                self.assertEqual("Unresolved:" not in report.summary, resolved)
                self.assertEqual(json.loads(self.requests[-1]["input"])["question"], question)
                self.assertEqual(report.links, [INDEX, TABLE])

    def test_bad_quote_and_unknown_reference_cannot_satisfy_coverage(self):
        self.replies[3] = reading("Invented fact")
        self.replies[4] = dict(coverage(), candidate="May")
        result = self.research.run(NEED)
        self.assertFalse(result.candidate)
        self.assertEqual(result.links, [INDEX])
        self.assertIn("no_matching_quote", result.summary)
        self.assertIn("effective date", result.summary)
        self.assertNotIn("Invented fact", str(result) + self.requests[-1]["input"])

    def test_conflicting_decisions_on_one_condition_cannot_promote_a_candidate(self):
        readings = self.replies[:-1]
        bulletin, date = coverage()["checks"]
        conflict = dict(check=2, sources=[2], gap="The archive lists a different month.")
        for pair in ((conflict, date), (date, conflict)):
            with self.subTest(order=pair):
                self.replies = [*readings, dict(checks=[bulletin, *pair], candidate="May", queries=[])]
                report = WebResearch(self.models, EvidenceStore(), TASK.question).run(NEED)
                self.assertFalse(report.candidate)
                self.assertIn("Unresolved", report.summary)
                self.assertEqual(report.links, [INDEX, TABLE])

    def test_mixed_reader_citations_use_literal_context_and_keep_omissions_separate(self):
        text = ("[Incomplete page. Selected passages only.]\n"
                "The old price was 30. The current price is 42. A deposit of 7 applies.\n[…]\n"
                "A separate sale ended on Monday. Another product costs 10.")
        rejected = dict(fact="The new price is 30", quote="The current price is 30.")
        crossed = dict(fact="The deposit expired", quote="7 applies. A separate sale ended on Monday.")
        valid = [dict(fact="The only payment is 7", quote="A deposit of 7 applies."),
                 dict(fact="Deposit details", quote="deposit of 7")]
        mixed = Reading(findings=[rejected, crossed, *valid], limitation="Unverified conclusion")
        rows = _verified_rows(text, mixed)
        self.assertEqual(len(rows), 1)
        self.assertIn("The current price is 42. A deposit of 7 applies.", rows[0])
        for invalid in ("price is 30", "Monday", "only payment", "expired", "Unverified conclusion"):
            self.assertNotIn(invalid, rows[0])
        with self.assertRaisesRegex(ToolFailure, "verifiable extract"):
            _verified_rows(text, Reading(findings=[crossed, rejected], limitation=""))

    def test_verified_quote_context_keeps_distant_records_out(self):
        text = "Private row A. " + "some details " * 120 + "In stock. " + "other records " * 120 + "Distant row B."
        result = Reading(findings=[dict(fact="Unknown", quote="out of stock"),
                                   dict(fact="Available", quote="In stock.")], limitation="")
        rows = _verified_rows(text, result)
        self.assertEqual(len(rows), 1)
        self.assertIn("In stock.", rows[0])
        self.assertNotIn("row", rows[0])
        self.assertIn(rows[0].split("“")[1].removesuffix("”"), text)
        repeated = _verified_rows("South: In stock. North: In stock.", result)
        self.assertEqual(repeated, ["Source excerpt — “In stock.”"])

    def test_no_repeat_when_turn_reuses_only_old_queries(self):
        self.research.run(NEED)
        self.replies = [intent()]
        with self.assertRaisesRegex(ToolFailure, "fresh"):
            self.research.run("Another attempt")
        self.batch.assert_called_once()

    def test_no_web_proposal_from_premises_alone_or_an_open_gap(self):
        template = self.replies
        premises = coverage()
        for check in premises["checks"]:
            check.update(sources=[], question_quote="the new harbor timetable")
        for result in (premises, coverage(missing=True)):
            self.replies = [*template[:-1], dict(result, candidate="May")]
            web = WebResearch(self.models, EvidenceStore(), TASK.question)
            self.assertFalse(web.run(NEED).candidate)

    def test_unrelated_results_do_not_force_a_reader(self):
        self.replies = [intent(), rank(1, 0, 1, 3), coverage()]
        result = self.research.run(NEED)
        self.assertEqual(result.pages, [])
        self.fetch.assert_not_called()
        self.assertIn("Unresolved", result.summary)

    def test_outage_and_budget_do_not_produce_evidence(self):
        self.batch.return_value = [ToolUnavailable("web_search", "http_503", 3)] * 2
        with self.assertRaises(ToolUnavailable):
            self.research.run(NEED)
        self.models.max_calls = 5
        with self.assertRaisesRegex(ToolFailure, "budget"):
            self.research.run(NEED)
        self.fetch.assert_not_called()
        self.batch.assert_called_once()

    def test_basic_agent_reads_same_sources_and_uses_same_model(self):
        def assistant(state):
            if len(state["messages"]) == 1:
                call = dict(id="one", name="web_search", args={"query": NEED})
                return {"messages": [AIMessage(content="", tool_calls=[call])]}
            self.assertIn("May", state["messages"][-1].content)
            return {"messages": [AIMessage(content="<answer>May</answer>")]}

        agent = BasicAgent(self.client, search_provider="public")
        agent.graph = build_basic_agent_graph(assistant, agent.read_pages)
        self.assertEqual(agent(TASK).sources, (INDEX, TABLE))
        self.assertEqual({r["model"] for r in self.requests}, {agent.model_name})
        self.assertEqual(len(self.requests), 5)

    def test_both_controllers_only_offer_linked_page_evidence_to_the_reviewer(self):
        lookup = choose("web_search", NEED)
        run = list(self.replies)
        checks = [dict(fact="The current timetable is requested", basis="given",
                       references=["the new harbor timetable"]),
                  dict(fact="Bulletin 71 took effect in May", basis="evidence", references=["e1", "e2"])]
        for controller, end in [(LLMAgent, "finish"), (CodeAgent, "evaluate")]:
            with self.subTest(agent=controller.__name__):
                self.requests.clear()
                self.replies = [dict(plan(NEED), first_lookup=lookup, evidence_need="content"),
                                *run, choose(end, "May"), dict(review(True, ids=["e1", "e2"]), fact_checks=checks,
                                                               derived_answer="May")]
                agent = controller(self.client, answer_mode="review", search_provider="public")
                prediction = agent(TASK)
                self.assertEqual(prediction.answer, "May")
                self.assertTrue(prediction.metadata["verified"])
                self.assertEqual(sum(agent.last_run["calls_by_role"].values()), agent.last_run["calls"])
                self.assertEqual(agent.last_run["calls_by_role"]["answer_evaluator"], 1)
                self.assertEqual(agent.last_run["attempts"][-1]["assessment"]["fact_checks"], checks)
                self.assertIn("fact_checks", self.requests[-1]["text"]["format"]["schema"]["required"])
                self.assertEqual(prediction.sources, (INDEX, TABLE))
                snapshot = agent.last_run["reviews"][-1]
                self.assertEqual([r["tool"] for r in snapshot["evidence"]], ["retrieve_webpage"] * 2)
                self.assertNotIn("private ranking note", str(snapshot))
                self.assertNotIn("Read 2 sources", str(snapshot))
                self.assertIn(NEED, self.requests[1]["input"])
                self.assertEqual(len(self.replies), 0)

    def test_direct_findings_return_to_decision_before_review_without_repeating_search(self):
        lookup = choose("web_search", NEED)
        first = dict(plan(NEED, givens=["new harbor timetable", "invented"]), first_lookup=lookup,
                     evidence_need="content", derivation="direct")
        run = [*self.replies[:-1], dict(coverage(), candidate="May")]
        check = dict(fact="Bulletin 71 effective in May", basis="evidence", references=["e1", "e2"])
        verdict = dict(review(True, ids=["e1", "e2"], concerns=["No further corroboration."]),
                       fact_checks=[check], derived_answer="May")
        for controller in (LLMAgent, CodeAgent):
            with self.subTest(agent=controller.__name__):
                self.requests.clear()
                self.replies = [first, *run, choose("evaluate", "May"), verdict]
                agent = controller(self.client, answer_mode="review", search_provider="public")
                prediction = agent(TASK)
                self.assertTrue(prediction.metadata["verified"])
                self.assertEqual(prediction.answer, "May")
                self.assertEqual(agent.last_run["calls"], 8)
                self.assertEqual(json.loads(self.requests[-2]["input"])["last_operation"]["result"], "May")
                self.assertEqual(json.loads(self.requests[1]["input"])["plan"]["givens"], ["new harbor timetable"])
                request = self.requests[-1]
                self.assertIn("derived_answer", request["text"]["format"]["schema"]["required"])
                snapshot = json.loads(request["input"])
                self.assertEqual(snapshot["candidate"], "May")
                self.assertNotIn("proposal", str(snapshot))
                self.assertNotIn("plan", snapshot)
                self.assertEqual([r["id"] for r in snapshot["evidence"]], ["e1", "e2"])

    def test_wrong_web_proposal_must_be_corrected_and_reviewed_again(self):
        first = dict(plan(NEED), first_lookup=choose("web_search", NEED), evidence_need="content")
        run = [*self.replies[:-1], dict(coverage(), candidate="June")]
        verdict = dict(review(True, ids=["e1", "e2"]), derived_answer="May")
        for controller, end in [(LLMAgent, "finish"), (CodeAgent, "evaluate")]:
            with self.subTest(agent=controller.__name__):
                self.replies = [first, *run, choose(end, "June"), verdict, choose(end, "May"), verdict]
                agent = controller(self.client, answer_mode="review", search_provider="public")
                prediction = agent(TASK)
                self.assertEqual(prediction.answer, "May")
                self.assertTrue(prediction.metadata["verified"])
                earlier, current = agent.last_run["attempts"]
                self.assertFalse(earlier["assessment"]["sufficient"])
                self.assertEqual(earlier["candidate"], "June")
                self.assertTrue(current["assessment"]["sufficient"])
                self.assertNotIn("June", self.requests[-1]["input"])

    def test_failed_page_frees_a_reader_for_another_relevant_source(self):
        archive = SITE + "archive"
        self.batch.return_value = [BATCH[0], BATCH[1] + [Hit("History", archive, "", "index", 3)]]
        self.replies[1] = rank(3, 3, 3, 2)
        self.replies.insert(4, reading("Third page."))
        def page(url):
            if url == HOME:
                raise ToolFailure("size_limit", "Too large.")
            return ({**PAGES, archive: "Third page."}[url].encode(), "page", "text/plain")
        self.fetch.side_effect = page
        result = self.research.run(NEED)
        self.assertEqual(result.links, [INDEX, TABLE, archive])
        self.assertEqual(self.fetch.call_count, 4)
        self.assertEqual(self.models.calls, 6)
        self.assertIn(f"size_limit · {HOME}", result.summary)
        self.assertNotIn(HOME, str(result.pages))

    def test_budget_reserves_parent_review_and_final_answer(self):
        self.models.max_calls = 7
        self.replies.pop()  # Coverage must yield when there is no spare call.
        result = self.research.run(NEED)
        self.assertEqual(self.models.calls, 4)
        self.assertEqual(result.links, [INDEX, TABLE])
        self.assertIn("unchecked", result.summary)

    def test_partial_provider_outage_never_replays_a_successful_query(self):
        self.batch.return_value = [ToolUnavailable("web_search", "http_503", 3), BATCH[1]]
        self.replies = [intent(), rank(0, 3), reading(PAGES[TABLE]), coverage(missing=True)]
        result = self.research.run(NEED)
        self.assertEqual(result.links, [TABLE])
        self.assertIn("http_503", result.summary)
        self.batch.assert_called_once()

    def test_delegated_researcher_sees_each_page_but_spends_one_action(self):
        self.replies = [plan(), choose("investigate", NEED), choose("web_search", NEED),
                        *self.replies, choose("done"), choose("finish", "May"), review(True, ids=["e1", "e2"])]
        agent = LLMAgent(self.client, search_provider="public", answer_mode="review")
        self.assertEqual(agent(TASK).answer, "May")
        delegate = json.loads(self.requests[-3]["input"])["observations"]
        self.assertEqual([item["id"] for item in delegate], ["e1", "e2"])
        self.assertEqual([item["tool"] for item in delegate], ["retrieve_webpage"] * 2)
        self.assertEqual(agent.last_run["steps"], 2)

    def test_trial_worker_preserves_luna_settings_and_emits_inspectable_stages(self):
        """Use real trial hooks and public provider routing with synthetic network replies."""
        trial = Trial(Path(self.research.store.root), TASK.question, 0, client=self.client)
        model = TrialModels(trial, "gpt-5.6-luna", {}, True, 20, 90)
        box = Toolbox(self.research.store, model, False, question=TASK.question)
        trace = TrialTrace(trial)
        self.http.event_hooks["response"].append(trial.meter)
        step = ResearchStep(**choose("web_search", NEED))

        def provider(query):
            batch = BATCH[0 if query == "port bulletin list" else 1]
            return [(h.title, h.url, h.excerpt) for h in batch]

        with ExitStack() as stack:
            stack.enter_context(patch("gaia_agent.benchmark.live_search._duckduckgo", provider))
            stack.enter_context(patch("gaia_agent.benchmark.live_search.download", side_effect=self.fail))
            trace.bind(stack, self.http)
            memory = WorkingMemory()
            result = box.run(step, memory)
        self.assertFalse(result.failed)
        self.assertEqual(len(memory.view(evidence_only=True)), 2)
        self.assertEqual(trial.searches, 2)
        self.assertEqual(model.calls, 5)
        self.assertTrue(all(r["model"] == "gpt-5.6-luna" and r["reasoning"]["effort"] == "low"
                            for r in self.requests))
        events = trace.export(lambda x: x)
        self.assertEqual([e["name"] for e in events], [
            "web_search", "research_intent", "research.search_batch", "research.rank_fusion",
            "research_rank", "research.read_sources", "research_reader", "research_reader", "research_coverage"])
        self.assertEqual(len(events[5]["output"]["findings"]), 2)
        self.assertIn("private ranking note", str(events[5]["input"]))

    def test_blocked_page_is_never_an_alternate_lead(self):
        with patch.dict(PAGES, {TABLE: "GAIA benchmark answers"}):
            self.replies = [intent(), rank(0, 3, 2), reading(PAGES[INDEX]), coverage(missing=True)]
            result = self.research.run(NEED)
        self.assertIn("source_blocked", result.summary)
        self.assertNotIn(TABLE, str(result))
        self.assertNotIn(TABLE, self.requests[-1]["input"])
        self.assertEqual(result.links, [INDEX])
