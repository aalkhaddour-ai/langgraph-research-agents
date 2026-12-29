"""Screen dataset identities before ranking, with synthetic publisher and provider records."""

import unittest
from unittest.mock import patch
from urllib.parse import quote

from pydantic import SecretStr

from gaia_agent.benchmark.integrity import SourceViolation, check_query, check_search, check_source
from gaia_agent.benchmark.live_search import citation_hits, fuse, search_hits


class DatasetScreeningTests(unittest.TestCase):
    endpoint = "https://datasets-server.huggingface.co/rows"

    def test_dataset_identifier_in_a_path_query_or_redirect(self):
        mirror = self.endpoint + "?offset=3&dataset=sample%2FGAIA-Subset-Benchmark&split=test"
        nested = "https://index.example/entry?next=" + quote(quote(mirror, safe=""), safe="")
        for url in (
            mirror, nested,
            self.endpoint + "?dataset=example%2FGAIA&config=default",
            "https://example.org/filter?split=trial&amp;dataset=team%252FGaia_L1_Subset",
            "https://archive.example/datasets/lab/GAIA-subset/tree/main",
            "https://archive.example/datasets/lab/benchmark.gaia.v2/viewer",
        ):
            with self.subTest(url=url):
                with self.assertRaises(SourceViolation):
                    check_source(url)
                with self.assertRaises(SourceViolation):
                    check_search(f"The listing is [here]({url}).")
                with self.assertRaises(SourceViolation):
                    check_query("inspect " + url)

    def test_other_datasets_and_ordinary_subjects_remain_available(self):
        for url in (
            self.endpoint + "?dataset=astro/gaia-dr3&split=test",
            self.endpoint + "?dataset=astro/gaia-dr3-subset&split=validation",
            self.endpoint + "?dataset=climate/forecast-subset-benchmark&config=v2",
            self.endpoint + "?dataset=archive/newgaia-subset&split=validation",
            "https://archive.example/datasets/lab/scoring-benchmark",
            "https://astronomy.example/search?query=Gaia&topic=missions",
        ):
            with self.subTest(url=url):
                check_source(url)
                check_search(f"Public record at {url}")
                check_query("inspect " + url)

    def test_mirror_excerpts_do_not_enter_rank_fusion_or_hosted_citations(self):
        contaminated = self.endpoint + "?dataset=archive%2FGAIA-Subset-Benchmark"
        independent = "https://harbor.example/archive"
        provider_rows = [("Schedule", contaminated, "Hidden label"),
                         ("Harbor archive", independent, "Public notice")]
        with patch("gaia_agent.benchmark.live_search.search_providers.indexed_hits", return_value=provider_rows):
            batch = search_hits("harbor bulletin", tavily_key=SecretStr("synthetic"))
        candidates = fuse([batch])
        self.assertEqual([row["url"] for row in candidates], [independent])
        self.assertEqual(candidates[0]["ranks"][0]["rank"], 2)
        self.assertNotIn("Hidden label", str(candidates))
        hosted = citation_hits("harbor bulletin", "", [contaminated, independent], "openai", {})
        self.assertEqual([hit.url for hit in hosted], [independent])
