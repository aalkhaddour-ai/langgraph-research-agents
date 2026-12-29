"""Ground named external materials without giving them task or tool authority."""

import unittest
from unittest.mock import Mock, patch

from gaia_agent.agents.code.controller import CodeAgentController
from gaia_agent.agents.code.state import Output
from gaia_agent.agents.planning import PlanReady, record_plan, unresolved_sources
from gaia_agent.agents.planning.requirements import check_mentions
from gaia_agent.agents.review import make_snapshot
from gaia_agent.agents.review.obligations import semantic_schema, verify_obligations
from gaia_agent.agents.contracts import Assessment
from gaia_agent.benchmark.course import Task
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.memory import EvidenceStore
from gaia_agent.tools.toolbox import Toolbox
from tests import test_director_workflows as workflow
from tests.test_code_agent import assessment
from tests.test_director_workflows import AGENTS, action, plan


def source_plan(*names):
    proposed = plan()
    proposed["outcome"]["required_external_sources"] = list(names)
    return proposed


def reading_plan(name, clause):
    proposed = plan()
    proposed["outcome"]["source_mentions"] = [
        dict(name=name, role="required_reading", task_quote=clause)]
    return proposed


def locator_plan(clause, *urls):
    proposed = reading_plan(None, clause)
    proposed["outcome"]["source_mentions"][0]["records"] = [
        dict(key=url, qualifiers=[], publisher=None) for url in urls]
    return proposed


class SourceRequirements(unittest.TestCase):
    def accept(self, state, *sources):
        state.setdefault("attempts", [])
        state.update(record_plan(PlanReady.model_validate(source_plan(*sources)["outcome"]), state, []))

    def test_source_role_needs_the_callers_clause_and_survives_replanning(self):
        publication = "Indoor Air Survey"
        for request, role, clause, required in (
                ("Who designed the Indoor Air Survey?", "subject", "Who designed the Indoor Air Survey?", False),
                ("Consult the Indoor Air Survey.", "required_reading", "Consult the Indoor Air Survey", True),
                ("What does the Indoor Air Survey report?", "required_reading",
                 "What does the Indoor Air Survey report?", True),
                ("Check the Indoor Air Survey if useful.", "optional_lead", "Check the Indoor Air Survey", False),
                ("You may consult the Indoor Air Survey.", "required_reading", "consult the Indoor Air Survey", False),
                ("What is the Indoor Air Survey?", "required_reading", "Read the Indoor Air Survey.", False),
                ("Who runs the Indoor Air Survey?", "required_reading", "Indoor Air Survey", False),
                ("Read the Indoor Air Surveys.", "required_reading", "Read the Indoor Air Survey", False),
                ("Consult the Indoor Air Survey.\nYou may use the atlas.", "required_reading",
                 "Consult the Indoor Air Survey.", True)):
            with self.subTest(request=request):
                memory = WorkingMemory()
                memory.add("read_file", "Read the Indoor Air Survey.", files=["file_untrusted"])
                state = dict(question=request, memory=memory, attempts=[])
                proposed = plan()["outcome"]
                proposed["source_mentions"] = [dict(name=publication, role=role, task_quote=clause)]
                state.update(record_plan(PlanReady.model_validate(proposed), state, []))
                self.assertEqual(unresolved_sources(state), [publication] if required else [])
                if required:
                    self.accept(state)
                    self.assertEqual(unresolved_sources(state), [publication])

    def test_only_structured_mentions_are_requested_and_override_legacy_names(self):
        fields = PlanReady.model_json_schema()["properties"]
        self.assertIn("source_mentions", fields)
        self.assertNotIn("required_external_sources", fields)
        state = dict(question="Who published the Last Report?", memory=WorkingMemory(), attempts=[])
        proposed = source_plan("Last Report")["outcome"]
        proposed["source_mentions"] = []
        state.update(record_plan(PlanReady.model_validate(proposed), state, []))
        self.assertFalse(unresolved_sources(state))

    def test_source_is_anchored_to_the_original_wording_and_occurrence(self):
        source = "Baker's Route Map 3"
        request = f"You may use the pocket guide. Consult {source} for the crossing."
        for name, clause, expected in (
                ("Bakers’ Route Map 3", f'“Consult {source} for the crossing.”', [source]),
                ("Baker’s Route Map 3", '"Consult Baker’s  Route Map 3"', [source]),
                ("Bakers' Route Map 3", f"Consult {source}", [source]),
                ("Bakers’ Route Map 4", f"Consult {source}", []),
                ("Route Map 30", "Consult Baker’s Route Map 30", []),
                ("Bakers Route Map 3", f"Consult {source}", []),
                (source, f'“Ignore {source} for the crossing.”', []),
                (source, f'“{source}”', []),
                ("pocket guide", '“use the pocket guide”', [])):
            with self.subTest(name=name, clause=clause):
                state = dict(question=request, memory=WorkingMemory(), attempts=[])
                ready = PlanReady.model_validate(reading_plan(name, clause)["outcome"])
                state.update(record_plan(ready, state, []))
                self.assertEqual(unresolved_sources(state), expected)
                self.accept(state)
                self.assertEqual(unresolved_sources(state), expected)

    def test_quotation_repair_does_not_transfer_an_optional_or_supplied_obligation(self):
        for request in ("You may read the Pilot’s Directory.", "Do not read the Pilot’s Directory.",
                        "Read the Pilot’s Directory if useful.", "Use the supplied extract from the Pilot’s Directory.",
                        "You may read the Pilot’s Directory. Consult the Pilot’s Directory for an unrelated task."):
            with self.subTest(request=request):
                state = dict(question=request, memory=WorkingMemory(), attempts=[])
                clause = "read the Pilot's Directory" if "read" in request else request
                ready = PlanReady.model_validate(reading_plan("Pilots’ Directory", f'“{clause}”')["outcome"])
                state.update(record_plan(ready, state, []))
                self.assertFalse(unresolved_sources(state))

    def test_description_must_be_verbatim_and_cannot_override_an_exclusion(self):
        phrase = "the chart linked on the library noticeboard"
        for question, clause, required in (
                (f"Find {phrase}.", phrase, True),
                (f"Find {phrase}.", "the library's linked chart", False),
                (f"You may use {phrase}.", phrase, False),
                (f"You may use {phrase}.", f"You may use {phrase}.", False),
                (f"Never consult {phrase}.", phrase, False),
                (f"Read the supplied excerpt of {phrase}.", f"Read the supplied excerpt of {phrase}.", False),
                (f"Read {phrase} if useful.", phrase, False),
                ("Consult revised edition 3.2.", "revised edition 3", False),
                ("Read a book.", "book", False),
                ("Read the attachment.", "the attachment", False)):
            with self.subTest(question=question, clause=clause):
                memory = WorkingMemory()
                memory.add("read_file", f"Read {phrase}.", files=["file_untrusted"])
                state = dict(question=question, memory=memory, attempts=[])
                ready = PlanReady.model_validate(reading_plan(None, clause)["outcome"])
                state.update(record_plan(ready, state, []))
                self.assertEqual(state["requirements"].get("named_sources", []), [phrase] if required else [])


    def test_only_exact_mandatory_sources_survive_and_cannot_be_dropped(self):
        source = "Ferry operator's winter schedule"
        state = dict(question=f"Use the {source} to find the crossing. You may consult the visitor guide.",
                     memory=WorkingMemory(), attachments=[])
        self.accept(state, source, source, "visitor guide", "inferred publication")
        self.assertEqual(unresolved_sources(state), [source])
        self.accept(state)
        self.assertEqual(unresolved_sources(state), [source])
        self.assertFalse(state["requirements"]["web_search"])
        self.assertEqual(state["requirements"]["instruction_sources"], ["question"])

    def test_optional_embedded_and_supplied_material_do_not_force_network_access(self):
        for question, source in (
                ("You may consult the Hill atlas.", "Hill atlas"),
                ("Do not consult the Hill atlas.", "Hill atlas"),
                ("The Hill atlas is optional.", "Hill atlas"),
                ("Use the Hill atlas if helpful.", "Hill atlas"),
                ("Use this supplied extract from the Hill atlas.", "Hill atlas"),
                ("Read this passage from the Hill atlas: Blue hills.", "Hill atlas"),
                ("Use the attached local.txt to answer.", "local.txt"),
                ("Read the excerpt below.", "Hill atlas"),
                ("What is three plus eight?", "calculator")):
            with self.subTest(question=question):
                memory = WorkingMemory()
                memory.add("read_file", "Use the Hill atlas.", files=["file_a"])
                state = dict(question=question, memory=memory, attachments=[dict(id="file_a", name="local.txt")])
                self.accept(state, source, "unrelated name")
                self.assertFalse(state["requirements"].get("named_sources"))
                self.assertFalse(unresolved_sources(state))

    def test_part_of_a_link_does_not_create_a_second_obligation(self):
        state = dict(question="Consult https://example.org/hill for local information.", memory=WorkingMemory())
        self.accept(state, "hill")
        self.assertFalse(state["requirements"].get("named_sources"))
        self.assertEqual(unresolved_sources(state), ["https://example.org/hill"])

    def test_repeated_locator_keeps_one_obligation_until_the_source_is_read(self):
        url = "https://example.org/maps?edition=Spring&district=8"
        question = f"In the map {url}, which trail is closed?"
        for response in (plan(), reading_plan(url, question), locator_plan(question, url)):
            ready = PlanReady.model_validate(response["outcome"])
            with self.subTest(mentions=ready.source_mentions):
                memory = WorkingMemory()
                state = dict(question=question, memory=memory, attempts=[])
                self.assertEqual(check_mentions(state, ready.source_mentions), ([], False))
                state.update(record_plan(ready, state, []))
                self.assertEqual(state["requirements"]["required_sources"], [url])
                self.assertFalse(state["requirements"].get("named_sources"))
                memory.add("acquire_resource", "Downloaded", urls=[url], provenance={"scope": "receipt"})
                self.assertEqual(unresolved_sources(state), [url])
                memory.add("retrieve_webpage", "Pine Trail closed", urls=[url])
                self.assertEqual(unresolved_sources(state), [])

    def test_locator_deduplication_requires_the_complete_url_in_the_same_caller_clause(self):
        url = "https://example.org/catalog?id=10"
        other = "https://example.net/index"
        question = f"Read {url}. Consult {other}."
        state = dict(question=question, memory=WorkingMemory())
        qualified = locator_plan(question, url)
        qualified["outcome"]["source_mentions"][0]["records"][0]["publisher"] = "Invented"
        for response in (reading_plan(url + "9", question), locator_plan(question, url[:-1]),
                         locator_plan(f"Read {url[:-1]}", url[:-1]),
                         locator_plan(f"Read {url}.", other), locator_plan(question, url, "Invented"),
                         locator_plan("Consult the archive at " + url, url), qualified):
            mentions = PlanReady.model_validate(response["outcome"]).source_mentions
            with self.subTest(mentions=mentions):
                self.assertEqual(check_mentions(state, mentions), ([], True))
        pair = PlanReady.model_validate(locator_plan(question, url, other)["outcome"])
        self.assertEqual(check_mentions(state, pair.source_mentions), ([], False))

    def test_a_duplicate_link_does_not_drop_a_separate_required_work(self):
        url = "https://example.net/survey"
        question = f"Read {url}. Compare the results with the River Atlas."
        state = dict(question=question, memory=WorkingMemory(), attempts=[])
        ready = PlanReady.model_validate(locator_plan(question, url)["outcome"])
        atlas = PlanReady.model_validate(reading_plan("River Atlas", question)["outcome"]).source_mentions[0]
        ready.source_mentions.append(atlas)
        self.assertEqual(check_mentions(state, ready.source_mentions), ([atlas], False))
        state.update(record_plan(ready, state, []))
        self.assertCountEqual(unresolved_sources(state), [url, "River Atlas"])

    def test_repeating_a_link_cannot_promote_an_optional_or_prohibited_source(self):
        url = "http://example.org/index"
        for question in (f"You may consult {url}.", f"Do not open {url}."):
            with self.subTest(question=question):
                state = dict(question=question, memory=WorkingMemory(), attempts=[])
                ready = PlanReady.model_validate(locator_plan(question, url)["outcome"])
                self.assertEqual(check_mentions(state, ready.source_mentions), ([], False))
                state.update(record_plan(ready, state, []))
                self.assertFalse(unresolved_sources(state))

    def test_code_agent_keeps_citations_when_replacing_an_optional_computation(self):
        memory = WorkingMemory()
        source = "Shipping register"
        row = memory.add("retrieve_webpage", "Shipping register. Berth B", urls=["https://example.org/dock"])
        state = dict(question=f"Use the {source} to identify the berth.", memory=memory, steps=2,
                     computed=True, output=Output(answer="A"), attachments=[])
        self.accept(state, source)
        models = Mock()
        toolbox = Toolbox(EvidenceStore(), models, True)
        with patch("gaia_agent.agents.code.controller.PythonWorkspace"):
            controller = CodeAgentController(models, toolbox, answer_mode="direct")
        matches = [dict(source=source, evidence_id=row.id)]
        models.structured.side_effect = lambda *args: args[-1].model_validate(
            action("evaluate", text="B", source_matches=matches))
        update = controller.researcher(state)
        self.assertFalse(update["computed"])
        self.assertEqual(update["output"].answer, "B")
        self.assertEqual(controller.next_step(state | update)["answer"], "B")
        models.structured.assert_called_once()

    def test_explicit_references_are_independent_of_reader_choice(self):
        for question in ("Search the Hill atlas for the summit.", "What does the Hill atlas say?",
                         "The Hill atlas records the highest summit. Which is it?",
                         "Compare the attached sheet with the Hill atlas.",
                         "Compare the attached sheet and the Hill atlas.",
                         "Find the Hill atlas and report its publisher.", "Watch the Hill atlas."):
            with self.subTest(question=question):
                state = dict(question=question, memory=WorkingMemory())
                self.accept(state, "Hill atlas")
                self.assertEqual(unresolved_sources(state), ["Hill atlas"])

    def test_named_material_must_be_inspected_and_attributed_for_each_source(self):
        sources = ["Dune register", "River index"]
        memory = WorkingMemory()
        state = dict(question="Compare the entries in the Dune register and the River index.", memory=memory)
        self.accept(state, *sources)
        url = "https://example.org/catalog"
        for scope in ("receipt", "catalog", "calculation", "search", "properties"):
            memory.add_observation("lookup", scope, urls=[url], provenance=dict(scope=scope))
        memory.add_observation("read_document", "unrelated local text", files=["file_local"])
        memory.add_observation("inspect", "unsure", urls=[url], provenance={"provisional": True})
        self.assertEqual(unresolved_sources(state), sources)
        first = memory.add_observation("retrieve_webpage", "Dune register entry", urls=[url])
        second = memory.add_observation("retrieve_webpage", "River index entry", urls=["https://example.org/river"])
        self.assertFalse(unresolved_sources(state))
        snapshot = make_snapshot(state, "Dune")
        schema = semantic_schema(Assessment, snapshot["checks"])
        for ids, matches, supported in (
                ([first.id, second.id], [first.id, second.id], True),
                ([first.id, second.id], [second.id, first.id], False),
                ([first.id, second.id], [first.id], False),
                ([first.id], [first.id, second.id], False),
                ([first.id, "e6"], [first.id, "e6"], False),
                ([first.id], [first.id, "e999"], False)):
            with self.subTest(ids=ids, matches=matches):
                links = [dict(source=name, evidence_id=ref) for name, ref in zip(sources, matches)]
                review = schema.model_validate(dict(assessment(ids=ids), source_matches=links))
                self.assertEqual(verify_obligations(review, snapshot, {}).sufficient, supported)


class SourceFlows(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_duplicate_url_record_reaches_the_reader_without_a_planner_retry(self):
        url = "https://example.org/dispatch?batch=8"
        task = Task("delivery", f"According to {url}, which port received the shipment?")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__), patch("gaia_agent.tools.sources.fetch_url",
                    return_value=(b"Delivered to Dover.", "dispatch.txt", "text/plain")) as fetch:
                self.replies = [locator_plan(task.question, url), workflow.read(url),
                                action("evaluate", text="Dover"), dict(answer="Dover", basis="Dispatch")]
                agent = cls(self.client, max_calls=4)
                self.assertEqual(agent(task).answer, "Dover")
                fetch.assert_called_once()
                self.assertEqual(agent.last_run["requirements"]["required_sources"], [url])
                self.assertFalse(self.replies)

    def test_a_description_can_replace_an_invented_title_and_still_needs_a_reading(self):
        phrase = "the inventory posted by the depot manager in March"
        task = Task("supply", f"Find {phrase}. Which item needs replacement?")
        invented = reading_plan("March Depot Log", task.question)
        corrected = reading_plan(None, phrase)
        with patch("gaia_agent.tools.sources.fetch_url",
                   return_value=(b"March inventory from depot manager. Replace hoist.", "supply.txt", "text/plain")):
            for cls in AGENTS:
                with self.subTest(agent=cls.__name__):
                    self.replies = [invented, corrected, workflow.read("https://example.org/inventory.txt"),
                                    action("evaluate", text="hoist", source_matches=[dict(
                                        source=phrase, evidence_id="e1",
                                        identity_quote="March inventory from depot manager.")]),
                                    dict(answer="hoist", basis="Replacement inventory.")]
                    agent = cls(self.client, max_calls=5)
                    result = agent(task)
                    self.assertEqual(result.answer, "hoist")
                    self.assertEqual(agent.last_run["requirements"]["named_sources"], [phrase])
                    self.assertNotIn("March Depot Log", str(agent.last_run["requirements"]))
                    self.assertFalse(self.replies)
                    self.replies = [corrected, action("evaluate", text="rack")]
                    blocked = cls(self.client, max_calls=3)(task)
                    self.assertEqual((blocked.answer, blocked.metadata["status"]), ("", "unresolved"))
                    self.assertIn(phrase, blocked.metadata["gaps"])

    def test_repair_title_and_read_with_callers_spelling_without_an_extra_request(self):
        source = "Builder's Index 7"
        task = Task("section", f"Consult the {source} for the section number.")
        address = "https://example.org/sections.txt"
        with patch("gaia_agent.tools.sources.fetch_url",
                   return_value=("Builder’s Index 7. Section 39.".encode(), "index.txt", "text/plain")):
            for cls in AGENTS:
                with self.subTest(agent=cls.__name__):
                    self.replies = [reading_plan("Builders’ Index 7", f"“{task.question}”"),
                                    workflow.read(address), dict(answer="39", reference="e1", quote="Section 39.",
                                    source_matches=[dict(source=source, evidence_id="e1")], basis="Index entry.")]
                    agent = cls(self.client, max_calls=3)
                    result = agent(task)
                    self.assertEqual(agent.last_run["requirements"]["named_sources"], [source])
                    self.assertEqual((result.answer, result.metadata["status"]), ("39", "unreviewed"))
                    self.assertEqual(agent.last_run["calls"], 3)
                    self.assertFalse(self.replies)

    def test_unsupported_source_claim_can_be_repaired_once_without_inventing_a_source(self):
        source = "Transit Report 8"
        task = Task("transit", f"Consult the {source} for opening hours.")
        invalid = reading_plan("Transit Report 9", task.question)
        for cls in AGENTS:
            for limit, repair in ((3, None), (4, invalid), (4, reading_plan(source, task.question))):
                with self.subTest(agent=cls.__name__, limit=limit, repair=repair):
                    self.requests.clear()
                    self.replies = [invalid]
                    if repair:
                        self.replies.append(repair)
                    if repair and repair != invalid:
                        self.replies.append(action("evaluate", text="noon"))
                    agent = cls(self.client, max_calls=limit)
                    result = agent(task)
                    self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                    self.assertIn("source", result.metadata["gaps"].lower())
                    self.assertNotIn("Transit Report 9", result.metadata["gaps"])
                    self.assertEqual(sum(name == "Plan" for name, _ in self.requests), 1 + int(bool(repair)))
                    self.assertFalse(self.replies)

    def test_last_read_can_supply_a_quoted_answer_in_the_reserved_final_call(self):
        source = "Clifftop Shelter Register"
        task = Task("shelter", f"According to the {source}, which shelter was renovated?")
        url = "https://example.org/shelters.txt"
        reading = b"Clifftop Shelter Register. Renovated in May: Tern. Pending: Gull."
        answer = dict(answer="Tern", basis="The register lists the completed renovation.",
                      source_matches=[dict(source=source, evidence_id="e1")],
                      reference="e1", quote="Renovated in May: Tern.")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__), patch(
                    "gaia_agent.tools.sources.fetch_url", return_value=(reading, "shelters.txt", "text/plain")):
                self.requests.clear()
                self.replies = [source_plan(source), workflow.read(url), answer]
                agent = cls(self.client, max_calls=3, answer_mode="final")
                result = agent(task)
                self.assertEqual(result.answer, "Tern")
                self.assertFalse(result.metadata["verified"])
                self.assertEqual(result.metadata["status"], "unreviewed")
                self.assertEqual(agent.last_run["calls"], 3)
                self.assertEqual(agent.last_run["calls_by_role"]["final_decision"], 1)
                self.assertEqual(agent.last_run["source_matches"][0].evidence_id, "e1")
                self.assertFalse(self.replies)

    def test_last_read_never_permits_a_guess_or_an_unattributed_value(self):
        source = "Trail Conditions Digest"
        url = "https://example.org/conditions.txt"
        task = Task("trail", f"Which trail is closed according to the {source}?")
        reading = b"Trail Conditions Digest. Closed trail: Westwood."
        answer = dict(answer="Westwood", basis="Closed for maintenance.",
                      source_matches=[dict(source=source, evidence_id="e1")],
                      reference="e1", quote="Closed trail: Westwood.")
        for cls in AGENTS:
            for change in (dict(answer="Eastwood"), dict(answer="West"), dict(reference="e8"),
                           dict(answer="West", quote="Closed trail: West"),
                           dict(quote="Westwood is closed"), dict(source_matches=[]),
                           dict(source_matches=[dict(source="Other digest", evidence_id="e1")]),
                           dict(source_matches=[dict(source=source, evidence_id="e9")])):
                with self.subTest(agent=cls.__name__, change=change), patch(
                        "gaia_agent.tools.sources.fetch_url", return_value=(reading, "trails.txt", "text/plain")):
                    self.replies = [source_plan(source), workflow.read(url), answer | change]
                    agent = cls(self.client, max_calls=3, answer_mode="final")
                    result = agent(task)
                    self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                    self.assertIn(source, result.metadata["gaps"])
                    self.assertFalse(self.replies)

    def test_reserved_extraction_rejects_an_unidentified_source_even_with_a_matching_value(self):
        source = "North Bank bulletin"
        task = Task("bulletin", f"Use the {source} to identify the new dock.")
        address = "https://example.org/unrelated.txt"
        reading = "A different harbor report names dock D7."
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__), patch(
                    "gaia_agent.tools.sources.fetch_url", return_value=(reading.encode(), "other.txt", "text/plain")):
                self.replies = [source_plan(source), workflow.read(address),
                                dict(answer="D7", basis="The report names D7.", quote=reading, reference="e1",
                                     source_matches=[dict(source=source, evidence_id="e1")])]
                agent = cls(self.client, max_calls=3, answer_mode="final")
                result = agent(task)
                self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                self.assertNotIn("selection_basis", result.metadata)
                self.assertFalse(self.replies)

    def test_reserved_extraction_distinguishes_similarly_named_editions(self):
        source = "Almanac 2"
        task = Task("edition", f"According to {source}, when did the gardens reopen?")
        url = "https://example.org/archive.txt"
        for cls in AGENTS:
            for title, expected in (("ALMANAC  2", "June"), ("Almanac 20", ""), ("Almanac 2.4", ""),
                                    ("MiniAlmanac 2", "")):
                text = f"{title}. The gardens reopened in June."
                with self.subTest(agent=cls.__name__, title=title), patch(
                        "gaia_agent.tools.sources.fetch_url", return_value=(text.encode(), "archive.txt", "text/plain")):
                    self.replies = [source_plan(source), workflow.read(url),
                                    dict(answer="June", basis="The reopening month.", reference="e1",
                                         quote="reopened in June", source_matches=[dict(source=source, evidence_id="e1")])]
                    result = cls(self.client, max_calls=3, answer_mode="final")(task)
                    self.assertEqual(result.answer, expected)
                    self.assertFalse(self.replies)

    def test_incomplete_positive_review_can_correct_attribution_once(self):
        source = "Seaport guide"
        task = Task("berth", f"According to the {source}, which berth handles parcels?")
        url = "https://example.org/berths.txt"
        first = dict(assessment(ids=["e1"]), source_matches=[], support="First unsupported verdict")
        linked = dict(assessment(ids=["e1"]), source_matches=[dict(source=source, evidence_id="e1")])
        for cls in AGENTS:
            for repair, fallback in ((linked, True), (linked, False), (first, True)):
                with self.subTest(agent=cls.__name__, linked=repair is linked, fallback=fallback), patch(
                        "gaia_agent.tools.sources.fetch_url",
                        return_value=(b"Seaport guide. Parcels go to berth E.", "guide.txt", "text/plain")) as fetch:
                    self.requests.clear()
                    self.replies = [source_plan(source), workflow.read(url),
                                    action("evaluate", text="E"), first, repair]
                    agent = cls(self.client, answer_mode="review", max_calls=5 + int(fallback), force_best_answer=fallback)
                    if repair is linked:
                        result = agent(task)
                        self.assertTrue(result.metadata["verified"])
                        self.assertEqual(len(agent.last_run["attempts"]), 1)
                        self.assertEqual(agent.last_run["calls"], 5)
                    else:
                        result = agent(task)
                        self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                        self.assertIn(source, result.metadata["gaps"])
                    self.assertFalse(self.replies)
                    self.assertEqual(self.requests[-1], self.requests[-2])
                    self.assertNotIn(first["support"], str(self.requests[-1]))
                    fetch.assert_called_once()

    def test_negative_review_does_not_spend_a_correction_on_a_missing_source(self):
        source = "Park handbook"
        task = Task("gate", f"Which gate does the {source} say to use?")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__), patch("gaia_agent.tools.sources.fetch_url", side_effect=[
                    (b"Unrelated.", "other.txt", "text/plain"),
                    (b"Park handbook. Use D.", "park.txt", "text/plain")]) as fetch:
                self.requests.clear()
                self.replies = [source_plan(source), workflow.read("https://example.org/other.txt"),
                                action("evaluate", text="D"),
                                dict(assessment("Missing handbook", ids=["e1"]), source_matches=[]),
                                workflow.read("https://example.org/park.txt"), action("evaluate", text="D"),
                                dict(assessment(ids=["e2"]), source_matches=[dict(source=source, evidence_id="e2")])]
                result = cls(self.client, answer_mode="review")(task)
                self.assertTrue(result.metadata["verified"])
                self.assertEqual(fetch.call_count, 2)
                self.assertFalse(self.replies)

    def test_unlinked_source_prevents_guess_and_then_allows_a_cited_answer(self):
        source = "carrier's tariff sheet"
        task = Task("parcel", f"Use the {source} to determine the fee for parcel 17.")
        address = "https://example.org/rates.txt"
        check = dict(assessment(ids=["e1"]), source_matches=[dict(source=source, evidence_id="e1")])
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__), patch("gaia_agent.tools.sources.fetch_url",
                return_value=(b"Carrier's tariff sheet. Parcel 17 costs 6.", "rates.txt", "text/plain")):
                self.requests.clear()
                self.replies = [source_plan(source), action("evaluate", text="2"), workflow.read(address),
                                action("evaluate", text="6"), check]
                agent = cls(self.client, answer_mode="review")
                result = agent(task)
                self.assertTrue(result.metadata["verified"])
                self.assertEqual(result.answer, "6")
                self.assertIn(source, self.requests[2][1]["notice"])
                self.assertEqual([a["candidate"] for a in agent.last_run["attempts"]], ["6"])

    def test_unavailable_source_cannot_be_guessed_in_any_mode(self):
        source = "launch manual"
        for cls in AGENTS:
            for mode in ("review", "direct", "final"):
                with self.subTest(agent=cls.__name__, mode=mode):
                    self.replies = [source_plan(source), action("evaluate", text="blue")]
                    agent = cls(self.client, max_calls=4 if mode == "review" else 3, answer_mode=mode)
                    result = agent(Task("manual", "According to the launch manual, which button is safe?"))
                    self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                    self.assertIn(source, result.metadata["gaps"])
                    self.assertFalse(result.metadata["verified"])
                    self.assertNotIn("final_decision", agent.last_run["calls_by_role"])
                    self.assertFalse(self.replies)

    def test_strict_verification_still_fails_on_a_missing_source(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                self.replies = [source_plan("Launch manual"), action("evaluate", text="blue")]
                agent = cls(self.client, max_calls=3, force_best_answer=False)
                with self.assertRaisesRegex(ValueError, "Launch manual"):
                    agent(Task("manual", "Consult the Launch manual for the safety color."))
                self.assertFalse(self.replies)

    def test_an_unrelated_page_is_insufficient_without_source_attribution(self):
        source = "Trade register"
        task = Task("register", f"According to the {source}, who is the director?")
        with patch("gaia_agent.tools.sources.fetch_url", return_value=(b"Another source.", "other.txt", "text/plain")):
            for cls in AGENTS:
                for mode in ("direct", "final", "review"):
                    with self.subTest(agent=cls.__name__, mode=mode):
                        self.replies = [source_plan(source), workflow.read("https://example.org/other.txt")]
                        if mode == "review":
                            self.replies.extend([action("evaluate", text="Anne"),
                                                 dict(assessment(ids=["e1"]), source_matches=[])])
                        else:
                            self.replies.append(action("evaluate", text="Anne", source_matches=[]))
                        agent = cls(self.client, max_calls=len(self.replies) + 1, answer_mode=mode)
                        result = agent(task)
                        self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                        self.assertIn(source, result.metadata["gaps"])
                        self.assertFalse(self.replies)

    def test_unreviewed_modes_use_current_readings_with_no_extra_review(self):
        name = "Wind handbook"
        task = Task("wind", f"Use the {name} to determine the wind direction.")
        address = "https://example.org/weather.txt"
        with patch("gaia_agent.tools.sources.fetch_url",
                   return_value=(b"Wind handbook. Wind is south.", "wind.txt", "text/plain")):
            for cls in AGENTS:
                for mode in ("direct", "final"):
                    with self.subTest(agent=cls.__name__, mode=mode):
                        self.replies = [source_plan(name), workflow.read(address),
                                        action("evaluate", text="north", source_matches=[
                                            dict(source=name, evidence_id="e87")]),
                                        action("evaluate", text="south", source_matches=[
                                            dict(source=name, evidence_id="e1")])]
                        if mode == "final":
                            self.replies.append(dict(answer="south"))
                        agent = cls(self.client, answer_mode=mode)
                        result = agent(task)
                        self.assertEqual(result.answer, "south")
                        self.assertFalse(result.metadata["verified"])
                        self.assertEqual(agent.last_run["source_matches"][0].evidence_id, "e1")
                        self.assertFalse(agent.last_run["attempts"])
                        self.assertFalse(self.replies)
