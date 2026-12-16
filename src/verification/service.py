"""Shared retrieval pipeline used by the API and Colab experiments."""
from __future__ import annotations
import asyncio
from time import perf_counter
from datetime import datetime, timezone

from .coverage import analyze_coverage
from .extract import ArticleExtractor, ExtractionError
from .ranking import diversify
from .search import TavilySearch
from .rerank import RerankerError
from .schemas import (VerificationRequest, VerificationResponse,
                      RetrievalResponse, FetchOutcome)


class VerificationService:
    def __init__(self, *, search, extractor, selector, verifier, reranker=None, candidate_pool_size=20, hybrid=False):
        self.search, self.extractor = search, extractor
        self.selector, self.verifier = selector, verifier
        self.hybrid = hybrid
        self._selection_lock = asyncio.Lock()
        if not 10 <= candidate_pool_size <= 100:
            raise ValueError('candidate_pool_size must be between 10 and 100')
        self.reranker = reranker
        self.candidate_pool_size = candidate_pool_size

    async def _fetch(self, results):
        async def one(result, client=None):
            start = perf_counter()
            try:
                options = {"client": client} if client is not None else {}
                article = await self.extractor.extract(result, **options)
                if article is None:
                    raise ExtractionError("insufficient_article_body")
                outcome = FetchOutcome(url=result.url, status="ok", final_url=article.url,
                                       content_type=article.content_type)
            except ExtractionError as exc:
                article = None
                outcome = FetchOutcome(url=result.url, status="skipped", reason=str(exc))
            outcome.seconds = perf_counter() - start
            return article, outcome

        if isinstance(self.extractor, ArticleExtractor):
            async with self.extractor.client() as client:
                pairs = await asyncio.gather(*(one(result, client) for result in results))
        else:
            pairs = [await one(result) for result in results]
        articles = {}
        for article, _ in pairs:
            if article:
                articles.setdefault(article.url.split("#")[0], article)
        return list(articles.values()), [outcome for _, outcome in pairs]

    async def retrieve(self, request: VerificationRequest) -> RetrievalResponse:
        start = perf_counter()
        claim, k = request.claim, request.max_sources
        queries, warnings = [claim], []
        if isinstance(self.search, TavilySearch):
            results, queries, warnings = await self.search.search_with_report(claim, k * 2)
        else:
            results = await self.search.search(claim, max_results=k * 2)
        timings = {"search": perf_counter() - start}
        unique = {}
        for result in results:
            unique.setdefault(str(result.url).split("#")[0], result)
        start = perf_counter()
        articles, fetch_report = await self._fetch(unique.values())
        timings["fetch_extract"] = perf_counter() - start

        dense, hybrid, ranked, selected = [], [], [], []
        method = "embedding_only"
        failure = None
        if articles:
            async with self._selection_lock:
                limit = self.candidate_pool_size if self.reranker or self.hybrid else k
                start = perf_counter()
                try:
                    if self.hybrid:
                        pool = await asyncio.to_thread(self.selector.select_pool, claim, articles, limit=limit)
                        dense, hybrid = pool.dense, pool.hybrid
                        method = "hybrid"
                    else:
                        dense = await asyncio.to_thread(self.selector.select, claim, articles, limit=limit)
                except (ImportError, OSError, RuntimeError, ValueError) as error:
                    failure = "embedding_unavailable"
                    warnings.append(f"Embedding unavailable ({type(error).__name__})")
                timings["selection"] = perf_counter() - start
                candidates = hybrid if self.hybrid else dense
                selected = candidates
                if self.reranker and candidates:
                    start = perf_counter()
                    try:
                        ranked = await asyncio.to_thread(self.reranker.rank, claim, candidates)
                        selected = diversify(ranked) if self.hybrid else ranked
                        method = "hybrid_reranked_cap2" if self.hybrid else "reranked"
                    except RerankerError as error:
                        failure = "reranker_unavailable"
                        warnings.append(f"{error}. Using {method} fallback.")
                    timings["rerank"] = perf_counter() - start
        status = failure or ("evidence_found" if selected else "no_search_results" if not results
                             else "no_usable_articles" if not articles else "no_usable_passages")
        response = RetrievalResponse(
            claim=claim, status=status, search_results=len(results), fetch_report=fetch_report,
            evidence=selected[:k], embedding_model=self.selector.model_name,
            retrieved_at=datetime.now(timezone.utc).isoformat(), queries=queries, timings=timings,
            reranker_model=self.reranker.model_name if self.reranker else None,
            ranking_method=method, embedding_candidates=dense, embedding_only_evidence=dense[:k],
            hybrid_candidates=hybrid, reranked_candidates=ranked, reranked_evidence=ranked[:k],
            selected_candidates=selected, rerank_seconds=timings.get("rerank"))
        if not failure:
            response.coverage = analyze_coverage(claim, selected)
            response.coverage_top_k = analyze_coverage(claim, selected[:k])
        if warnings:
            response.warning = " ".join(warnings)
        return response

    async def verify(self, request: VerificationRequest) -> VerificationResponse:
        retrieved = await self.retrieve(request)
        if retrieved.status in ('embedding_unavailable', 'reranker_unavailable'):
            from .deepseek import VerificationModelError
            raise VerificationModelError(retrieved.warning)
        if not retrieved.evidence:
            return VerificationResponse(claim=request.claim,
                verdict='insufficient_evidence', confidence='low',
                reason='No usable evidence was retrieved. This is not evidence that the claim is false.',
                source_ids=[], evidence=[], model='not_called')
        output = await self.verifier.verify(request.claim, retrieved.evidence)
        return VerificationResponse(claim=request.claim, **output.model_dump(),
                                    evidence=retrieved.evidence, model=self.verifier.model)
