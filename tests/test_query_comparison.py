"""Offline A/B/C integration using real selection, fake networks and model scores."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock

import httpx
import numpy as np

from src.verification.query_comparison import (compare_case, interleave, plans, reference_scores,
                                                review_items, review_scores, summarize)
from src.verification.rerank import CrossEncoderReranker
from src.verification.schemas import SearchResult
from src.verification.search import SearchProviderError, TavilySearch
from src.verification.semantic import SemanticEvidenceSelector
from src.verification.sources import SourceRegistry

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = SourceRegistry.from_file(ROOT / "configs/verification_sources.json")
CLAIM = "Mars has four natural moons."
QUERIES = ["Mars moon count", "Mars satellites list"]
BASE = "https://science.nasa.gov/"


def result(path):
    return SearchResult(title="Mars", url=BASE + path)


class QueryComparisonTests(IsolatedAsyncioTestCase):
    def test_plans_and_budget(self):
        self.assertEqual(plans(CLAIM, [CLAIM, "  ", "Mars moon count", "MARS MOON COUNT!"]),
                         dict(A=[CLAIM], B=QUERIES[:1], C=[CLAIM, QUERIES[0]]))
        self.assertFalse(plans(CLAIM, [])["C"])
        items = interleave([[result(str(i)) for i in range(12)], [result("0#test"), result("b")]])
        self.assertEqual(len(items), 10)
        self.assertEqual(str(items[2].url), BASE + "b")

    async def test_shared_search_shared_page_and_resume(self):
        calls, reads = [], []
        provider = TavilySearch(REGISTRY, api_key="unused")

        async def search(client, query, limit, domains):
            self.assertEqual(limit, 10)
            self.assertEqual(domains, REGISTRY.domains_for(CLAIM))
            calls.append(query)
            if len(calls) == 2:
                raise SearchProviderError("simulated interruption")
            return [result("common"), result(str([CLAIM, *QUERIES].index(query)))]

        provider._request = search

        def respond(req):
            if req.url.path == "/robots.txt":
                return httpx.Response(404)
            reads.append(req.url.path)
            text = ("Mars has two natural satellites named Phobos and Deimos. "
                    "Both were discovered through observations of the planets. "
                    "The red planet is known for its rocks and craters and the two moons are small. "
                    "Mission report number " + str(len(reads)) + ".")
            return httpx.Response(200, text=text)

        encoder, cross = Mock(), Mock()
        encoder.encode.side_effect = lambda texts, **kw: np.ones((len(texts), 2)) / 2
        cross.predict.side_effect = lambda pairs, **kw: list(range(len(pairs)))
        with TemporaryDirectory() as folder:
            args = ("av:1", CLAIM, QUERIES, provider, SemanticEvidenceSelector(_model=encoder),
                    CrossEncoderReranker(_model=cross), Path(folder))
            opts = dict(transport=httpx.MockTransport(respond))
            with self.assertRaises(SearchProviderError):
                await compare_case(*args, "test", **opts)
            case = await compare_case(*args, "test", **opts)
            self.assertEqual(case, await compare_case(*args, "test", **opts))
            with self.assertRaises(ValueError):
                await compare_case(*args, "different", **opts)
        self.assertEqual(calls, [CLAIM, QUERIES[0], *QUERIES])
        self.assertCountEqual(reads, ["/common", "/0", "/1", "/2"])
        self.assertEqual(case["spec"]["plan"], dict(A=[CLAIM], B=QUERIES, C=[CLAIM, QUERIES[0]]))
        self.assertEqual(len(cross.predict.call_args_list), 3)
        for call in cross.predict.call_args_list:
            self.assertEqual({pair[0] for pair in call.args[0]}, {CLAIM})
        self.assertNotIn(BASE + "0", case["arms"]["B"]["urls"])
        self.assertNotIn(BASE + "2", case["arms"]["C"]["urls"])
        self.assertEqual(case["arms"]["A"]["ranking_method"], "hybrid_reranked_cap2")
        gold = dict(questions=[dict(answers=[dict(source_url=BASE + "2", answer_type="Extractive",
                                                answer="Mars has two natural satellites")])])
        scores = reference_scores(case, gold, REGISTRY)
        self.assertEqual(scores["A"]["url_hit_at_5"], 0)
        self.assertEqual(scores["B"]["url_hit_at_5"], 1)
        self.assertGreater(scores["C"]["best_excerpt_f1_at_5"], 0)
        gold["questions"][0]["answers"][0]["source_url"] = "https://example.org/a"
        missing = reference_scores(case, gold, REGISTRY)
        self.assertEqual(summarize([scores, missing])["A"]["url_hit_at_5"]["n"], 1)
        items = list(review_items([case]))
        self.assertEqual(len(items), 4)
        self.assertFalse(review_scores([case], {}))
        grades = {i["key"]: 2 if i["url"] == BASE + "2" else 0 for i in items}
        self.assertEqual(review_scores([case], grades)["B"]["direct_precision_at_5"]["mean"], .2)
