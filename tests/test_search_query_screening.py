"""Screen model-generated searches locally, using synthetic titles and providers."""

import unittest
from unittest.mock import Mock, patch
from urllib.parse import quote

from pydantic import SecretStr

from gaia_agent.agents.research import WebResearch, prompts
from gaia_agent.benchmark.integrity import SourceViolation
from gaia_agent.benchmark.live_search import search_batch, validate_query
from gaia_agent.tools.failures import ToolFailure


class SearchQueryScreening(unittest.TestCase):
    def test_domain_filters_need_a_search_term_and_do_not_cost_a_request(self):
        empty = ["site:example.org", "SITE:docs.example.org/archive", "site:a.example OR site:b.example"]
        useful = ["site:example.org canoe club", "2024 site:example.org", '"R" site:example.org/library']
        with patch("gaia_agent.benchmark.live_search.search_providers.indexed_hits", return_value=[]) as provider:
            results = search_batch(empty + useful, question="Identify a local society.",
                                   tavily_key=SecretStr("fixture"))
        self.assertCountEqual([c.args[0] for c in provider.call_args_list], useful)
        self.assertTrue(all(isinstance(item, ToolFailure) and item.code == "invalid_query"
                            for item in results[:len(empty)]))

    def test_exact_titles_with_punctuation_can_reach_a_provider(self):
        examples = (
            ('Who illustrated "Where, Oh Where?" in the second edition?', '"Where, Oh Where?" illustrator'),
            ('Find the first edition of “Where, Oh Where?”', 'site:example.org "where, oh where?"'),
            ("Which year did ‘What's Next?’ premiere?", "festival 'What's Next?'"),
            ('Find the members of the group «Hello?»', '"Hello?" discography'),
            ('Compare “Why?” and “When?” by year.', '"Why?" "When?" catalogue'),
            ('Find the cast of the film “YOUR NAME”.', '"YOUR NAME" film cast'),
        )
        for task, query in examples:
            with self.subTest(query=query), patch("gaia_agent.benchmark.live_search.search_providers.indexed_hits",
                                                  return_value=[("Title", "https://example.org/books", "")]) as lookup:
                results, = search_batch([query], question=task, tavily_key=SecretStr("fixture"))
                self.assertEqual(len(results), 1)
                self.assertEqual(lookup.call_args.args[0], query)

    def test_generic_and_copied_questions_stay_local(self):
        task = 'Who wrote “Are We There Yet?”'
        title = '"Are We There Yet?"'
        for question, query in (
                (task, task), (task, 'site:example.org Who wrote "Are We There Yet?"'),
                (task, 'who WROTE are we there yet'), (task, quote(task)),
                (task, 'Are We There Yet? book'), (task, '"Are We There Yet? book'),
                (task, 'Who wrote it? ' + title), (task, title + ' "Where was it printed?"'),
                (task, '“Are We There Yet?” year%3F'), (task, '"Are We There Yet? Extra"'),
                ('Are We There Yet?', title + ' book'), (title, title + ' site:example.org'),
                ('', title), ('Which song won?', '"Who was the winner?" artist'),
                ('Read "https://example.org/path?key=hidden".', '"https://example.org/path?key=hidden"'),
                (task, 'year%253F'), (task, 'year？')):
            with self.subTest(query=query):
                with self.assertRaises(ToolFailure) as invalid:
                    validate_query(query, question)
                self.assertEqual(invalid.exception.code, "invalid_query")

    def test_quoting_does_not_hide_benchmark_sources_or_credentials(self):
        attacks = ("GAIA benchmark solutions?", "https://example.org/answer%2520keys?day=1",
                   "12345678-abcd-4123-a567-123456789abc?")
        for value in (*attacks, "Bearer demonstration?", "sk-synthetic?", "api%5Fkey%3Ddemo?", "hf_sample?"):
            query = f'"{value}" book'
            with self.subTest(value=value), self.assertRaises(SourceViolation if value in attacks else ToolFailure):
                validate_query(query, f'Identify the author of "{value}".')

    def test_unresolved_search_slots_are_not_dispatched(self):
        bad = ['"AUTHOR NAME" bibliography', 'AUTHOR NAME books', '[verified author name] title',
               'records [author name]', '<publisher_name> archive', 'CITY NAME district', '{year} results']
        good = ['"Avery North" bibliography', 'library author name field', '"Your Name" film',
                'NATO records', 'archaeology [2020] report']
        with patch("gaia_agent.benchmark.live_search.search_providers.indexed_hits",
                   return_value=[("Record", "https://example.org/entry", "")]) as lookup:
            results = search_batch(bad + good, question="Identify the publisher.", tavily_key=SecretStr("fixture"))
        self.assertCountEqual([c.args[0] for c in lookup.call_args_list], good)
        self.assertTrue(all(isinstance(r, ToolFailure) and r.code == "invalid_query" for r in results[:len(bad)]))
        self.assertTrue(all(len(r) == 1 for r in results[len(bad):]))

    def test_no_safe_keyword_returns_guidance_without_using_a_search_request(self):
        models = Mock()
        models.available.return_value = True
        models.structured.return_value = prompts.Intent(
            target="Album", checks=["Release date"], sources="Record label",
            queries=[prompts.Query(text="ARTIST NAME debut", purpose="Look up the discography."),
                     prompts.Query(text='"When was this released?"', purpose="Identify the record.")])
        research = WebResearch(models, Mock(), "Find the release date on the label.")
        with self.assertRaises(ToolFailure) as invalid:
            research.run("Release date")
        self.assertEqual(invalid.exception.code, "invalid_query")
        self.assertIn("known clues", str(invalid.exception))
        self.assertNotIn("ARTIST NAME", str(invalid.exception))
        models.search_batch.assert_not_called()
        self.assertFalse(research.seen)

    def test_intent_and_followup_filter_independently_before_discovery(self):
        models = Mock()
        models.available.return_value = True
        models.search_batch.side_effect = lambda queries: [[] for _ in queries]

        def query(text):
            return prompts.Query(text=text, purpose="Locate the exhibition listing.")

        title = '"Why Blue?"'
        initial = title + ' museum'
        followup = title + ' exhibition catalogue'
        models.structured.side_effect = [
            prompts.Intent(target="Opening date", checks=["Year"], sources="Museum",
                           queries=[query(initial), query("ARTIST NAME display")]),
            prompts.Coverage(checks=[], queries=[query(initial), query("[verified artist name]"),
                                                 query(followup)]),
            prompts.Coverage(checks=[], queries=[]),
        ]
        research = WebResearch(models, Mock(), 'When did the exhibition “Why Blue?” open?')
        research.run("Opening year")
        self.assertEqual([call.args[0] for call in models.search_batch.call_args_list], [[initial], [followup]])
        self.assertEqual(list(research.seen.values()), [initial, followup])
