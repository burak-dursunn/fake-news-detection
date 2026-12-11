"""Shared retrieval pipeline used by the API and Colab experiments."""
from __future__ import annotations
import asyncio
from time import perf_counter
from datetime import datetime, timezone

from .coverage import analyze_coverage
from .extract import ExtractionError
from .rerank import RerankerError
from .schemas import (VerificationRequest, VerificationResponse,
                      RetrievalResponse, FetchOutcome)


class VerificationService:
    def __init__(self, *, search, extractor, selector, verifier, reranker=None, candidate_pool_size=20):
        self.search, self.extractor = search, extractor
        self.selector, self.verifier = selector, verifier
        self._selection_lock = asyncio.Lock()
        if not 10 <= candidate_pool_size <= 100:
            raise ValueError('candidate_pool_size must be between 10 and 100')
        self.reranker = reranker
        self.candidate_pool_size = candidate_pool_size

    async def retrieve(self, request: VerificationRequest) -> RetrievalResponse:
        results = await self.search.search(request.claim, max_results=request.max_sources * 2)
        unique = {}
        for result in results:
            unique.setdefault(str(result.url).split('#')[0], result)
        articles, fetch_report = [], []
        # Sequential fetches are deliberately conservative for a small prototype.
        for result in unique.values():
            try:
                article = await self.extractor.extract(result)
                if article is None:
                    raise ExtractionError('insufficient_article_body')
                articles.append(article)
                fetch_report.append(FetchOutcome(url=result.url, status='ok'))
            except ExtractionError as error:
                fetch_report.append(FetchOutcome(url=result.url, status='skipped', reason=str(error)))
        embedding_error = None
        rerank_error = None
        candidates, baseline, reranked, ranked = [], [], [], []
        rerank_seconds = None
        if articles:
            # Avoid concurrent initialization/inference on one local model instance.
            async with self._selection_lock:
                try:
                    candidates = await asyncio.to_thread(self.selector.select, request.claim,
                        articles, limit=self.candidate_pool_size if self.reranker else request.max_sources)
                    baseline = candidates[:request.max_sources]
                    evidence = baseline
                    if self.reranker and candidates:
                        start = perf_counter()
                        try:
                            ranked = await asyncio.to_thread(self.reranker.rank, request.claim, candidates)
                            reranked = ranked[:request.max_sources]
                            evidence = reranked
                        except RerankerError as error:
                            rerank_error = str(error)
                        finally:
                            rerank_seconds = perf_counter() - start
                except (ImportError, OSError) as error:
                    evidence = []
                    embedding_error = type(error).__name__
        else:
            evidence = []
        status = ('embedding_unavailable' if embedding_error else 'reranker_unavailable' if rerank_error else 'evidence_found' if evidence else
                  'no_search_results' if not results else
                  'no_usable_articles' if not articles else 'no_usable_passages')
        response = RetrievalResponse(claim=request.claim, status=status,
            search_results=len(results), fetch_report=fetch_report, evidence=evidence,
            embedding_model=self.selector.model_name,
            retrieved_at=datetime.now(timezone.utc).isoformat())
        response.reranker_model = self.reranker.model_name if self.reranker else None
        response.ranking_method = 'reranked' if reranked else 'embedding_only'
        response.embedding_candidates = candidates
        response.embedding_only_evidence = baseline
        response.reranked_evidence = reranked
        response.reranked_candidates = ranked
        if not embedding_error and not rerank_error:
            response.coverage = analyze_coverage(request.claim, ranked or candidates)
        response.rerank_seconds = rerank_seconds
        if rerank_error:
            response.warning = rerank_error + '; evidence contains embedding-only fallback, not reranked output.'
        if embedding_error:
            response.warning = f'Embedding runtime unavailable ({embedding_error}). No semantic selection was performed.'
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
