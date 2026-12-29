"""Cross-agent regressions for selection, source repair and fixed-input recovery."""

import json
import unittest
from unittest.mock import Mock, patch

from gaia_agent.agents.code.controller import CodeAgentController
from gaia_agent.agents.code.state import Output
from gaia_agent.agents.answer_selection import Selection, decide
from gaia_agent.agents.formatting import is_non_answer
from gaia_agent.agents.planning.requirements import identifies_source, task_requirements, unresolved_sources
from gaia_agent.agents.research import WebResearch
from gaia_agent.agents.research.graph import _verified_rows
from gaia_agent.agents.research.prompts import Reading
from gaia_agent.agents.review.obligations import unmatched_sources
from gaia_agent.benchmark.course import Task
from gaia_agent.benchmark.search_hits import Hit
from gaia_agent.memory import EvidenceStore
from gaia_agent.memory.authority import excluded_urls
from gaia_agent.memory.citations import reader_spans
from gaia_agent.memory.context import review_input
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.contracts import ResearchStep
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.toolbox import Toolbox
from tests import test_director_workflows as workflow
from tests.test_director_workflows import AGENTS, action, plan, read
from tests.test_named_sources import reading_plan


class SharedDecisions(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_correcting_a_choice_requires_support_from_the_requested_input(self):
        source = "https://example.org/stage"
        for agent_class in AGENTS:
            for kind in ("url", "attachment"):
                for reference, quote, expected in (("question", "teal or violet", "teal"),
                                                   ("e2", "Use violet.", "teal"),
                                                   ("e1", "Use violet.", "violet")):
                    with self.subTest(agent=agent_class.__name__, kind=kind, reference=reference):
                        store = EvidenceStore()
                        other = "https://example.net/unrelated"
                        data = "Use violet." if reference == "e1" else "Use teal."
                        first = store.put("stage.txt", data)
                        inputs = {"file_id": first.id} if kind == "attachment" else {}
                        locator = first.id if inputs else source
                        description = "the attached file" if inputs else source
                        self.replies = [
                            plan(), read(locator), read(other), action("evaluate", text="teal"),
                            dict(answer="violet", decision="correct", reference=reference, quote=quote,
                                 basis="Match the requested stage.")]
                        downloads = [(b"Use violet.", "other.txt", "text/plain")]
                        if kind == "url":
                            downloads.insert(0, (data.encode(), "stage.txt", "text/plain"))
                        with patch("gaia_agent.tools.sources.fetch_url", side_effect=downloads):
                            question = f"Read {description}. Choose teal or violet."
                            agent = agent_class(self.client, max_calls=5)
                            result = agent(Task("stage", question), store=store, **inputs)
                        self.assertEqual(result.answer, expected)
                        self.assertEqual(len(agent.last_run["memory"].get_observations(evidence_only=True)), 2)
                        self.assertEqual("selection_basis" in result.metadata, reference == "e1")
                        self.assertFalse(self.replies)

    def test_an_unchanged_correction_does_not_record_an_unchecked_basis(self):
        model = Mock()
        model.structured.return_value = Selection(decision="correct", answer="violet", reference="e1",
                                                   quote="Use violet.", basis="Confirmed in the file.")
        context = dict(question="Which color?", proposal="violet", evidence=[
            dict(id="e1", text="Use violet.", provenance=dict(reader_generated=True, source_spans=[]))])
        self.assertEqual(decide(model, context), "violet")
        self.assertNotIn("selection_basis", context)
        self.assertFalse(context["correction"]["accepted"])

    def test_delegating_the_question_does_not_make_each_nested_result_a_proposal(self):
        question = "What is the total cost of two purchases of 7 and 9 plus a delivery fee of 3?"
        for mode in ("direct", "final", "review"):
            with self.subTest(mode=mode):
                self.requests.clear()
                self.replies = [
                    plan(), action("investigate", text=question, assignment=dict(scope="question", target=question)),
                    action("calculate", text="7+9"), action("calculate", text="16+3"),
                    action("completed", text="Computed the subtotal and added delivery."),
                    action("evaluate", text="19")]
                if mode == "final":
                    self.replies.append(dict(answer="19", decision="keep", basis="Includes delivery."))
                if mode == "review":
                    self.replies.append(workflow.assessment(ids=["e1", "e2"]))
                agent = AGENTS[0](self.client, answer_mode=mode)
                result = agent(Task("purchases", question))
                self.assertEqual(result.answer, "19")
                self.assertFalse(self.replies)
                self.assertIn("added delivery", self.requests[5][1]["notice"])
                self.assertEqual(len(agent.last_run["memory"].get_observations(evidence_only=True)), 2)

    def test_explicit_abstention_never_restores_the_proposal(self):
        title = "Summit 2025"
        question = f"What departure time is recorded in {title}?"
        for agent_class in AGENTS:
            for fields in ({"decision": "unresolved"}, {"best_guess": ""}):
                with self.subTest(agent=agent_class.__name__, fields=fields), patch(
                        "gaia_agent.tools.sources.fetch_url",
                        return_value=(b"Summit 2025. Departure time pending.", "agenda.txt", "text/plain")):
                    self.requests.clear()
                    self.replies = [
                        reading_plan(title, question), read("https://example.org/agenda"),
                        action("evaluate", text="15:00", source_matches=[dict(source=title, evidence_id="e1")]),
                        dict(answer="", basis="The schedule omits the time.", **fields)]
                    result = agent_class(self.client, max_calls=4)(Task("timetable", question))
                    self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                    self.assertIn("omits the time", result.metadata["gaps"])
                    self.assertFalse(self.replies)

    def test_named_reading_checks_edition_on_ordinary_and_reserved_paths(self):
        name = "Butterfly Inventory 3"
        question = f"Read {name}. Which species arrived?"
        link = dict(source=name, evidence_id="e1")
        for agent_class in AGENTS:
            for mode, last in (("direct", False), ("final", False), ("final", True)):
                for edition in ("30", "3.1", "3"):
                    page = f"Butterfly Inventory {edition}. Observed: skipper."
                    with self.subTest(agent=agent_class.__name__, mode=mode, last=last, edition=edition), patch(
                            "gaia_agent.tools.sources.fetch_url", return_value=(page.encode(), "index.txt", "text/plain")):
                        self.replies = [reading_plan(name, question), read("https://example.org/index")]
                        if not last:
                            self.replies.append(action("evaluate", text="skipper", source_matches=[link]))
                        if last:
                            self.replies.append(dict(answer="skipper", source_matches=[link], reference="e1",
                                                     quote="Observed: skipper.", basis="Listed in the index."))
                        elif edition == "3" and mode == "final":
                            self.replies.append(dict(answer="skipper", decision="keep", basis="Same edition."))
                        agent = agent_class(self.client, max_calls=3 if last else 4,
                                            answer_mode=mode)
                        result = agent(Task("species", question))
                        self.assertEqual(result.answer, "skipper" if edition == "3" else "")
                        self.assertFalse(self.replies)

    def test_correcting_another_source_cannot_drop_the_first_one(self):
        clause = "Consult the Northern Permit List"
        question = clause + ". Compare the Valley Plan 2. Which trail is open?"
        first = reading_plan("Northern Permit List", clause)
        first["outcome"]["source_mentions"].append(dict(
            name="Valley Plan 9", task_quote="Compare the Valley Plan 9", role="required_reading"))
        repaired = plan()
        repaired["outcome"]["source_mentions"] = []
        for agent_class in AGENTS:
            with self.subTest(agent=agent_class.__name__):
                self.requests.clear()
                self.replies = [first, repaired, action("evaluate", text="Pine"), dict(answer="Pine")]
                agent = agent_class(self.client, max_calls=4)
                result = agent(Task("trail", question))
                self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                self.assertIn("Northern Permit List", agent.last_run["requirements"]["named_sources"])
                self.assertIn(clause, str(self.requests[1][1]["retained_sources"]))
                self.assertNotIn("Valley Plan 9", str(self.requests[1][1]))


class SourceIntegrity(unittest.TestCase):
    def test_longer_lists_retain_every_literal_result_and_no_other_content(self):
        readings = [f"Platform {index} opens at 06:{index:02}." for index in range(1, 7)]
        material = "Private note. " + " ".join(readings)
        finding = "Timetable\n" + "\n".join(f'- "{row}"' for row in readings)
        spans = reader_spans(material, finding + '\n- "Platform 7 opens at 06:07."')
        self.assertEqual([span["text"] for span in spans], readings)

    def test_sandbox_output_and_recall_do_not_certify_an_input_that_was_never_opened(self):
        url = "https://example.net/survey"
        store = EvidenceStore()
        with patch("gaia_agent.tools.sources.fetch_url", return_value=(b"Survey pending.", "note.txt", "text/plain")):
            file = store.acquire(url)
        memory = WorkingMemory(store=store)
        toolbox = Toolbox(store, Mock(), True, question=f"Read {url}.")
        action = ResearchStep(action="execute_python", source=file.id, offset=0,
                              text="print('Red Survey. Annual change 2.')", video=None)
        with patch("gaia_agent.tools.toolbox.execute_python", return_value="Red Survey. Annual change 2."):
            result = toolbox.run(action, memory)
        self.assertFalse(result.failed)
        recall = ResearchStep(action="get_evidence", source=result.id, offset=0, text="", video=None)
        self.assertFalse(toolbox.run(recall, memory).failed)
        for row in memory.context.rows("director", evidence_only=True):
            self.assertFalse(identifies_source({}, row, "Red Survey"))
        state = dict(requirements={"required_sources": [url]}, memory=memory)
        self.assertEqual(unresolved_sources(state), [url])
        toolbox.run(ResearchStep(action="read_file", source=file.id, offset=0, text="", video=None), memory)
        self.assertFalse(unresolved_sources(state))

    def test_literal_spans_override_reader_inventions_and_cannot_join_across_gaps(self):
        source = "Temperature observations 2024. Minimum: 20.\n[…]\nHigh: 37."
        spans = reader_spans(source, 'According to "Temperature observations 2024" it says "High: 37."')
        note = dict(id="e1", text="Temperature observations 2025. High: 47.",
                    urls=["https://example.net/readings"], provenance=dict(reader_generated=True, source_spans=spans))
        self.assertFalse(identifies_source({}, note, "Temperature observations 2025"))
        self.assertTrue(identifies_source({}, note, "Temperature observations 2024"))
        for value, quote, accepted in (("47", "High: 47.", False), ("37", "High: 37.", True),
                                       ("37", "Minimum: 20. High: 37.", False)):
            with self.subTest(value=value, quote=quote):
                model = Mock()
                model.structured.return_value = Selection(decision="correct", answer=value, reference="e1",
                                                          quote=quote, basis="Daily maximum.")
                context = dict(question="What was the maximum?", proposal="40", evidence=[note])
                self.assertEqual(decide(model, context), value if accepted else "40")

    def test_descriptions_need_a_literal_identifier_not_a_related_subject(self):
        name = "the annual report of depot 42"
        requirements = {"described_sources": [name]}
        row = dict(id="e2", text="Depot 420 annual report. Depot 42 inventory.", urls=["https://example.org/a"])
        for quote in ("", "Depot 420 annual report.", "Depot 42 annual report.", "Depot 42 inventory."):
            self.assertFalse(identifies_source(requirements, row, name, quote))
        other = dict(row, text="Annual report. Depot 42.")
        self.assertTrue(identifies_source(requirements, other, name, other["text"]))

    def test_repeated_text_is_projected_once_without_altering_source_boundaries(self):
        text = "Edition 19. Temperature 23."
        spans = reader_spans(text, text)
        row = dict(id="e3", text=text, provenance=dict(source_spans=spans))
        payload = review_input(dict(evidence=[row]))
        self.assertEqual(json.dumps(payload).count(text), 1)
        self.assertEqual(row["provenance"]["source_spans"][0]["text"], text)
        self.assertEqual(payload["evidence"][0]["provenance"]["source_spans"][0]["end"], len(text))

    def test_keep_cannot_smuggle_a_correction_or_downgrade_to_a_legacy_guess(self):
        for fields, expected in ((dict(decision="keep", answer="dawn"), "dusk"),
                                 (dict(answer="", best_guess="day"), ""),
                                 (dict(decision="unresolved", answer="noon"), "")):
            with self.subTest(fields=fields):
                model = Mock()
                model.structured.return_value = Selection(**fields, basis="Check the timetable.")
                context = dict(question="When does the shift end?", proposal="dusk", allow_best_effort=False)
                self.assertEqual(decide(model, context), expected)

    def test_only_literal_text_can_establish_a_replacement(self):
        material = "Asphalt. Section 86. Resurface by July."
        reading = Reading(findings=[dict(fact="Section 17. Priority 9.", quote="Section 86.")],
                          limitation="Possibly section 1.")
        rows = _verified_rows(material, reading)
        for choice, quote, accepted in (("17", "Section 17.", False), ("1", "section 1.", False),
                                         ("86", "Section 86.", True)):
            with self.subTest(choice=choice):
                model = Mock()
                model.structured.return_value = Selection(decision="correct", answer=choice, reference="e1",
                                                          quote=quote, basis="Section identifier.")
                context = dict(question="Which section?", proposal="70", evidence=[dict(id="e1", text=rows[0])])
                self.assertEqual(decide(model, context), choice if accepted else "70")

    def test_quotation_end_cannot_hide_a_longer_quantity(self):
        for source in ("balance 452", "balance 45.6", "balance 45kg"):
            with self.subTest(source=source):
                reading = Reading(findings=[dict(fact="balance 45", quote="balance 45")], limitation="")
                with self.assertRaises(ToolFailure):
                    _verified_rows(source, reading)

    def test_edition_conflict_is_a_blocker_even_if_evaluator_claims_support(self):
        name = "Farm Digest 5"
        assessment = dict(supporting_evidence=["e2"], source_matches=[dict(source=name, evidence_id="e2")])
        for page, supported in (("Farm Digest 50", False), ("Farm Digest 5", True)):
            row = dict(id="e2", text=page, urls=["https://example.net/farms"], provenance={})
            self.assertEqual(unmatched_sources(dict(named_sources=[name]), [row], assessment),
                             [] if supported else [name])


class RequirementScope(unittest.TestCase):
    def requirements(self, question):
        state = dict(question=question, memory=WorkingMemory())
        return task_requirements(state, plan()["outcome"]["plan"], 1)

    def test_proof_is_a_deliverable(self):
        for sentence, required in (
                ("Return identifiers for records that prove the shipment arrived.", False),
                ("Which images show that the paint dried?", False),
                ("The exhibit will demonstrate the technique. Who designed it?", False),
                ("Prove that the two schedules agree.", True),
                ("Prove that a solution exists without using induction.", True),
                ("Show that the proposed order minimizes delays.", True),
                ("What is the result? Include a brief justification.", True),
                ("Do not include a proof. Give the direction only.", False)):
            with self.subTest(sentence=sentence):
                self.assertEqual(bool(self.requirements(sentence)["proof"]), required)

    def test_quoted_text_and_noun_phrases_do_not_create_actions(self):
        self.assertFalse(self.requirements('Translate "use Python to count fruit" into German.')["program"])
        self.assertFalse(self.requirements("List the product codes.")["arithmetic"])
        self.assertTrue(self.requirements("What is the product of 11 and 17?")["arithmetic"])
        self.assertTrue(self.requirements("Use Python to identify recurring names.")["program"])

    def test_permissions_are_scoped_to_each_reference(self):
        url = "https://example.org/reading"
        for lead in ("Never open ", "You need not use ", "Do not consult ", "Avoid reading ", "You may read ",
                     "You must not open ", "Don’t use ", "You mustn’t visit "):
            with self.subTest(lead=lead):
                result = self.requirements(lead + url + ". Use https://example.net/primary instead.")
                self.assertEqual(result["required_sources"], ["https://example.net/primary"])
        for text, mandatory in ((f'Translate "Open {url}" to Latin.', []),
                                (f'Open "{url}".', [url]), (f"Without guessing, read {url}.", [url]),
                                (f"Do not open https://example.org/hint but use {url} instead.", [url])):
            with self.subTest(text=text):
                self.assertEqual(self.requirements(text)["required_sources"], mandatory)

    def test_negative_instructions_cannot_require_the_prohibited_operation(self):
        for text, search, program in (
                ("Don’t search the web. Use Python.", False, True),
                ("Search the web. Don’t use Python.", True, False),
                ("Do not use a web search or run a script.", False, False),
                ("Use Python without searching the web.", False, True),
                ("Search online, if needed.", False, False),
                ("Search the web and do not use Python.", True, False),
                ("Never search the web but use Python to add the totals.", False, True),
                ("Explain the sentence ‘search the web’ in French.", False, False)):
            with self.subTest(text=text):
                result = self.requirements(text)
                self.assertEqual((bool(result["web_search"]), result["program"]), (search, program))

    def test_caller_exclusion_stops_opening_the_url_directly_or_by_discovery(self):
        excluded, allowed = "https://example.org/report", "https://example.org/reports"
        question = f"Never open {excluded}. You may use {allowed}."
        self.assertFalse(excluded_urls(f'Explain the sentence "Never open {excluded}".'))
        self.assertFalse(excluded_urls(f"You need not use {excluded}."))
        store, models = EvidenceStore(), Mock()
        toolbox = Toolbox(store, models, False, question=question)
        with patch("gaia_agent.tools.sources.fetch_url") as fetch:
            action = ResearchStep(action="read_file", source=excluded + "#contents", offset=0, text="", video=None)
            result = toolbox.run(action, WorkingMemory(store=store))
            self.assertTrue(result.failed)
            fetch.assert_not_called()
        models.search_batch.return_value = [[Hit("Archive", link, "Entry", "fixture", index)
                                             for index, link in enumerate((excluded, allowed), 1)]]
        search = WebResearch(models, store, question)
        query = Mock()
        query.model_dump.return_value = dict(text="archive list", purpose="Look in a catalog.")
        batch = search.discover(dict(queries=[query], opened=[], turn=0, issues=[], pages=[], trace=False))
        self.assertEqual([row["url"] for row in batch["candidates"]], [allowed])

    def test_abstention_text_can_be_an_explicit_label(self):
        self.assertFalse(is_non_answer('Choose from "Open", "Unknown", "Closed".', "Unknown"))
        self.assertFalse(is_non_answer("Return exactly N/A for a blank cell.", "N/A"))
        self.assertTrue(is_non_answer('The input has a column "Unknown". Which record was first?', "Unknown"))
        self.assertTrue(is_non_answer('Do not return exactly "Unknown".', "Unknown"))


class StableRepairInputs(unittest.TestCase):
    def test_mixed_failures_do_not_restart_the_repair_window(self):
        for delegate in (True, False):
            with self.subTest(delegate=delegate), patch("gaia_agent.agents.code.controller.PythonWorkspace"):
                controller = CodeAgentController(Mock(), Mock(), delegate=delegate)
                state = dict(steps=0, stalled=0, memory=WorkingMemory(store=Mock()), attempts=[],
                             program=Mock(code="offline fixture", packages=[]), question="Audit incoming rows.",
                             plan=dict(output_contract=dict(kind="text")))
                inputs = dict(files={"file_a": "intake.csv"}, observations=[dict(id="e1", revision=2)],
                              omitted_files=[], omitted_observations=[])
                manifest = {"inputs.json": json.dumps(inputs).encode()}
                limit = controller.budget.profile.blocker_threshold
                outcomes = [ToolFailure("execution_failed", "Fixture failure") if step % 2 == 0 else
                            Output(problem="Review the column selection.") for step in range(limit)]
                with patch("gaia_agent.agents.code.controller.bind_inputs", return_value=manifest), patch.object(
                        controller.recording, "_execute", side_effect=outcomes):
                    for step in range(limit):
                        controller.programs.append(dict(version=step+1))
                        state.update(controller.python_runner(state))
                        state.update(controller._direct(state))
                self.assertEqual(state["route"], "return" if delegate else "researcher")
                for event in controller.executions:
                    self.assertEqual(event["observation_revisions"], {"e1": 2})
