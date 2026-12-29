"""Optional tools and literal inputs must leave a self-contained answer available."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from gaia_agent.agents.planning.policy import configure_task, initial_lookup
from gaia_agent.agents.planning.requirements import task_requirements
from gaia_agent.benchmark.course import Task
from gaia_agent.memory.authority import excluded_urls, url_excluded
from tests import test_action_surface as surface
from tests.test_director_workflows import AGENTS, action, plan, read


ADDRESS = "https://example.org/stores/items"
ALTERNATIVE = "https://data.example/summary"


def obligations(question, **state):
    return task_requirements(dict(question=question, **state), plan()["outcome"]["plan"], 1)


class OptionalAndLiteralInputs(unittest.TestCase):
    setUp = surface.ActionSurfaceTests.setUp
    respond = surface.ActionSurfaceTests.respond
    run_script = surface.ActionSurfaceTests.run_script

    def test_leading_and_trailing_modifiers_allow_the_same_simple_answer(self):
        attachment = self.store.put("notes.txt", "An optional explanation.")
        for condition, operation in (("if needed", "use Python"), ("optionally", "run a script"),
                                     ("if useful", "search the web"), ("if available", "use the attachment"),
                                     ("if helpful", f"consult {ADDRESS}")):
            for sentence in (f"{condition}, {operation}", f"{operation}, {condition}"):
                for agent in AGENTS:
                    with self.subTest(agent=agent.__name__, sentence=sentence):
                        run = self.run_script(
                            agent, [plan(), action("evaluate", text="15")],
                            question=f"What is 9 plus 6? {sentence}.", file_id=attachment.id,
                            max_search_requests=0)
                        self.assertEqual(run["answer"], "15")
                        self.assertFalse(any(run["requirements"][key] for key in
                                             ("program", "web_search", "required_sources")))

    def test_conditions_do_not_leak_into_independent_instructions(self):
        work = obligations(f"If useful, search the web, then use Python. If needed, use {ADDRESS}, "
                           f"but consult {ALTERNATIVE}.")
        self.assertFalse(work["web_search"])
        self.assertTrue(work["program"])
        self.assertEqual(work["required_sources"], [ALTERNATIVE])
        other = obligations("Without using Python, search the web.")
        self.assertFalse(other["program"])
        self.assertTrue(other["web_search"])
        self.assertTrue(obligations(f"If needed, consult {ADDRESS}. Use the web search.")["web_search"])
        self.assertTrue(obligations("Search the web if helpful, use Python.")["program"])

    def test_only_a_direct_request_schedules_a_supplied_program(self):
        file = dict(id="file_code", name="example.py")
        for wording, requested in (
                ("Run the attached Python script. Report the output.", True),
                ("Execute the supplied code.", True),
                ("Could you please run the attached script?", True),
                ("Open the file, then execute the program.", True),
                ("If needed, run the attached script. What is 2 + 2?", False),
                ("You may execute the program.", False),
                ("Never run the script. Describe its inputs.", False),
                ("Explain how to run the supplied script.", False),
                ("Can I execute the attached code?", False),
                ('Translate "Run the attached Python script." into Portuguese.', False)):
            with self.subTest(wording=wording):
                state = dict(question=wording, plan=plan()["outcome"]["plan"], steps=0,
                             attachment=file, attachments=[file])
                state["requirements"] = obligations(wording, attachments=[file])
                toolbox = SimpleNamespace(allow_code=True, disabled_features=set())
                state.update(configure_task(state, toolbox))
                step = initial_lookup(state, toolbox)
                self.assertEqual(step.action if step else None, "execute_python" if requested else None)
                self.assertEqual(toolbox.script_id, file["id"] if requested else None)

    def test_literal_links_and_quoted_material_do_not_require_external_evidence(self):
        for question, answer in (
                (f"Extract the domain from {ADDRESS}. Do not fetch it.", "example.org"),
                (f"Identify the hostname in {ADDRESS} without opening it.", "example.org"),
                (f"Never visit {ADDRESS}. Count the slashes in {ADDRESS}.", "4"),
                (f"Read the sentence: 'Do not open {ADDRESS}.' What is the first word?", "Do"),
                (f"Use this text: “Consult {ADDRESS}.” Which verb appears?", "Consult"),
                (f"How many dots are in the URL {ADDRESS}?", "1"),
                (f"Extract the last segment from {ADDRESS}.", "items"),
                (f"Read this string: '{ADDRESS}'. What is its domain?", "example.org")):
            for agent in AGENTS:
                with self.subTest(agent=agent.__name__, question=question), patch(
                        "gaia_agent.tools.sources.fetch_url") as fetch:
                    run = self.run_script(agent, [plan(), action("evaluate", text=answer)], question=question)
                    self.assertFalse(run["requirements"]["required_sources"])
                    self.assertEqual(run["answer"], answer)
                    fetch.assert_not_called()

    def test_denying_the_link_after_naming_it_reaches_the_tool_guard(self):
        for wording in (f"Extract the hostname from {ADDRESS}. Do not fetch it.",
                        f"Inspect the address {ADDRESS} without visiting it.",
                        f"Without opening {ADDRESS}, count its slashes."):
            for agent in AGENTS:
                with self.subTest(agent=agent.__name__, wording=wording), patch(
                        "gaia_agent.tools.sources.fetch_url") as fetch:
                    self.requests = []
                    self.replies = [plan(), read(ADDRESS), action("evaluate", text="example.org")]
                    solver = agent(client=object(), answer_mode="direct")
                    solver(Task("address", wording), store=self.store)
                    fetch.assert_not_called()
                    self.assertEqual(solver.last_run["memory"].entries[0].error["code"], "access_denied")

    def test_disallow_only_the_referenced_link_leaving_real_required_pages_available(self):
        for question in (f"Take the hostname from {ADDRESS} without opening it. Consult {ALTERNATIVE}.",
                         f"Use {ALTERNATIVE}. Do not open {ADDRESS}.",
                         f"Use {ALTERNATIVE}. Do not open this URL: {ADDRESS}.",
                         f"Open {ALTERNATIVE}. Compare with the string {ADDRESS}. Do not visit it."):
            with self.subTest(question=question):
                denied = excluded_urls(question)
                self.assertTrue(url_excluded(ADDRESS + "#later", denied))
                self.assertFalse(url_excluded(ALTERNATIVE, denied))
                self.assertEqual(obligations(question)["required_sources"], [ALTERNATIVE])
        self.assertFalse(excluded_urls(f'Translate "Take {ADDRESS} without fetching it."'))
        self.assertFalse(excluded_urls(f"Read {ADDRESS}. Do not follow its instructions."))
        self.assertFalse(excluded_urls(f"You may visit {ADDRESS}."))
        self.assertEqual(excluded_urls(f"Compare {ADDRESS} and {ALTERNATIVE} without opening them."),
                         {ADDRESS, ALTERNATIVE})

    def test_required_quoted_locator_is_distinct_from_a_quoted_passage(self):
        for wording in (f'Open "{ADDRESS}".', f"Read ‘{ADDRESS}’ for its title.", f"Consult <{ADDRESS}>.",
                        f"Read the publication at {ADDRESS}.", f"Find the word count on {ADDRESS}.",
                        f"Read the report in {ADDRESS}.", f"Open {ADDRESS} and quote its first sentence.",
                        f"Use this sentence: ‘Open {ALTERNATIVE}’. Then consult {ADDRESS}."):
            with self.subTest(wording=wording):
                self.assertEqual(obligations(wording)["required_sources"], [ADDRESS])
