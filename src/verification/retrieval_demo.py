"""Retrieval-only regression scenarios. No LLM or verdict generation."""
from datetime import datetime, timezone
from pathlib import Path

from .search import TavilySearch
from .sources import SourceRegistry
from .extract import ArticleExtractor
from .semantic import SemanticEvidenceSelector
from .rerank import CrossEncoderReranker
from .service import VerificationService
from .schemas import VerificationRequest

CASES = [
    ('baseline', 'WHO declared mpox a public health emergency of international concern on 14 August 2024.'),
    ('wrong_date', 'WHO declared the 2024 mpox public health emergency of international concern on 14 July 2024.'),
    ('opposite_claim', 'WHO decided on 14 August 2024 that the mpox outbreak did not constitute a public health emergency of international concern.'),
    ('synthetic_unverifiable', 'On 14 August 2024, WHO approved Project Silver Lantern 742 to distribute mpox vaccines on the Moon.'),
]

async def run_cases(root: Path, cases=None):
    registry = SourceRegistry.from_file(root / 'configs/verification_sources.json')
    search, extractor = TavilySearch(registry), ArticleExtractor(registry)
    selector = SemanticEvidenceSelector()
    reranker = CrossEncoderReranker()
    service = VerificationService(search=search, extractor=extractor, selector=selector,
        verifier=None, reranker=reranker, candidate_pool_size=20)
    reports = []
    for case_id, claim in (CASES if cases is None else cases):
        print('\nCASE:', case_id, '\nCLAIM:', claim, flush=True)
        report = {'case_id': case_id, 'claim': claim, 'evidence': [], 'fetch_report': []}
        try:
            retrieval = await service.retrieve(VerificationRequest(claim=claim, max_sources=5))
            report.update(retrieval.model_dump(mode='json'))
            print('STATUS:', retrieval.status, '| METHOD:', retrieval.ranking_method)
            if retrieval.status == 'reranker_unavailable':
                print(retrieval.warning)
            if retrieval.coverage:
                check = retrieval.coverage
                print('COVERAGE:', check.status, '| passages:', len(check.checks))
                print('Missing names / numbers / dates:', check.missing_names,
                      check.missing_numbers, check.missing_dates)
                print('Other dates (review context):', check.other_full_dates)
            for fetch in retrieval.fetch_report:
                print(fetch.status, fetch.reason or '', fetch.url)
            for label, evidence in [('EMBEDDING ONLY', retrieval.embedding_only_evidence),
                                    ('AFTER RERANKER', retrieval.reranked_evidence)]:
                print('\n' + label)
                for e in evidence:
                    score = f'{e.reranker_score:.4f}' if e.reranker_score is not None else 'n/a'
                    print(f'\nRANK {e.source_id} | embedding rank={e.embedding_rank} | cosine={e.relevance_score:.4f} | reranker={score} | published={e.published_at}')
                    print(e.url, '\n', e.text, flush=True)
            if retrieval.reranked_evidence:
                old_ids = {e.passage_id for e in retrieval.embedding_only_evidence}
                report['comparison'] = {
                    'top_k_overlap_count': sum(e.passage_id in old_ids for e in retrieval.reranked_evidence),
                    'rank_changes': [{'passage_id': e.passage_id, 'embedding_rank': e.embedding_rank,
                                      'reranked_rank': e.source_id} for e in retrieval.reranked_candidates],
                }
            if not retrieval.evidence:
                print('No usable passage selected.')
        except Exception as error:
            report['error_type'] = type(error).__name__
            print('Case failed:', type(error).__name__, flush=True)
        reports.append(report)
    return {'schema_version': 5, 'retrieved_at': datetime.now(timezone.utc).isoformat(),
            'embedding_model': selector.model_name, 'reranker_model': reranker.model_name,
            'settings': {'candidate_pool_size': 20, 'top_k': 5, 'coverage_limit': 10,
                         'reranker_max_length': reranker.max_length, 'reranker_batch_size': reranker.batch_size},
            'cases': reports,
            'note': 'Both rankings use the same fetched candidate pool. Cosine and raw reranker logits are different relevance scores, not truth probabilities. Rank movement is not proof of improved quality. First rerank time includes model loading. Scenario names are test intentions, not verdicts. Synthetic case is invented.'}
