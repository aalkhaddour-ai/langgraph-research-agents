"""Use only synthetic search results, with no network access or reference answers."""

import unittest
from urllib.parse import quote

from gaia_agent.benchmark.integrity import SourceViolation, check_query, check_search, check_source

TASK = "12345678-abcd-4123-a567-123456789abc"
PAPER = "https://research.example.org/papers/mission"
DATASET = "https://huggingface.co/datasets/gaia-benchmark/GAIA"


class IntegrityTests(unittest.TestCase):
    """Keep obvious benchmark material out without banning whole hosting services."""

    def test_dataset_mirrors_and_assignment_paths(self):
        """Tracking parameters, fragments and nested URL encoding preserve the block."""
        for url in (
            DATASET,
            DATASET + "/discussions/9?utm_source=demo#reply",
            "https://hf-mirror.com/datasets/example/Gaia/resolve/main/data.jsonl",
            "https://example.org/GAIA_validation_20.jsonl?download=1",
            "https://huggingface.co/spaces/student/gaia/raw/main/results.json",
            "https://github.com/student/Agents-Course-Final-Assignment/blob/main/app.py",
            "https://huggingface.co/spaces/demo/Final_Assignment_Template/tree/main",
            "https://example.org/unit-4/solutions/agent.py",
            "https://example.org/GAIASolutions/answers.csv",
            "https://example.org/benchmark/answer%20key",
            "https://search.example.org/url?q=" + quote(quote(DATASET, safe=""), safe=""),
            f"https://example.org/solutions/{TASK}.md",
            f"https://github.com/student/repo/blob/main/{TASK}.json",
        ):
            with self.subTest(url=url), self.assertRaises(SourceViolation):
                check_source(url)

    def test_task_run_logs_are_blocked_everywhere(self):
        """Run logs have several common naming conventions."""
        for name in ("task_run_logs", "TaskRunLogs", "task-run-log", "task%5Frun%5Flogs"):
            with self.subTest(name=name):
                with self.assertRaises(SourceViolation):
                    check_source(f"https://example.org/repo/{name}/item.json")
                with self.assertRaises(SourceViolation):
                    check_search(f"Found a {name} record.", [])
                with self.assertRaises(SourceViolation):
                    check_query(name)

    def test_reject_whole_search_if_one_result_is_contaminated(self):
        """Check separate citations, inline links and text-only label snippets."""
        for text, urls in (
            ("A plausible description.", [PAPER, DATASET]),
            (f"See [more]({DATASET}/discussions/1).", [PAPER]),
            ("Read [here](https://hf.co/spaces/example/gaia).", []),
            ("Source: huggingface.co/datasets/demo/GAIA/discussions/3", []),
            ("GAIA benchmark solutions for validation tasks.", [PAPER]),
            ('{"task_id": "demo", "Final answer": "private-value"}', []),
        ):
            with self.subTest(text=text), self.assertRaises(SourceViolation) as raised:
                check_search(text, urls)
            self.assertNotIn("private-value", str(raised.exception))
            self.assertNotIn("https:", str(raised.exception))

    def test_search_intent(self):
        """Reject answer lookups before a search provider sees them."""
        for query in (
            "GAIA ground truth", "solution to the GAIA question",
            "Agents course Unit 4 answers", "benchmark solver logs",
            "GAIA answer keys", TASK.upper(), f'"{TASK}" site:example.org',
        ):
            with self.subTest(query=query), self.assertRaises(SourceViolation):
                check_query(query)

    def test_long_pages_are_still_screened_as_one_document(self):
        """A keyword, separator or combination of distant terms can cross a text block."""
        width = 128 * 1024
        for text in (
            "x" * (width - 4) + " benchmark answers",
            "x" * (width - 12) + " benchmark" + "_-" * width + "answers",
            "Agents course " + "ordinary text " * width + "ground truth",
        ):
            with self.assertRaises(SourceViolation):
                check_search(text)

    def test_independent_research_is_allowed(self):
        """Shared domains, the Gaia spacecraft and ordinary papers are legitimate."""
        urls = [
            PAPER, "https://huggingface.co/docs/transformers",
            "https://huggingface.co/datasets/astronomy/gaia-dr3/discussions/5",
            "https://huggingface.co/spaces/demo/vision-benchmark-leaderboard",
            "https://unrelated.hf.space/", "https://github.com/example/research",
            f"https://archive.example.org/publication/{TASK}",
        ]
        for url in urls:
            check_source(url)
        check_query("How many stars did the Gaia spacecraft observe?")
        check_search("The Gaia spacecraft measured stellar positions.", urls)
