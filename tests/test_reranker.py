import unittest
from unittest.mock import AsyncMock, Mock

import numpy as np

from src.verification.extract import ExtractedArticle
from src.verification.rerank import CrossEncoderReranker, RerankerError
from src.verification.schemas import EvidenceChunk, SearchResult, VerificationRequest
from src.verification.service import VerificationService


def candidates(count=6):
    return [EvidenceChunk(source_id=i, embedding_rank=i, passage_id=f'passage-{i}',
        source_name='Example', title='Report', url=f'https://example.com/{i}',
        text=f'Evidence passage {i}.', relevance_score=1-i/100, published_at='2024-08-14')
        for i in range(1, count+1)]


class RerankerTests(unittest.TestCase):
    def test_scores_sort_stably_without_mutating_original_metadata(self):
        original = candidates(3)
        model = Mock()
        model.predict.return_value = np.array([-2., 3., 3.])
        result = CrossEncoderReranker(_model=model).rank('Claim', original)
        self.assertEqual([e.passage_id for e in result], ['passage-2', 'passage-3', 'passage-1'])
        self.assertEqual([e.source_id for e in result], [1, 2, 3])
        self.assertEqual([e.embedding_rank for e in result], [2, 3, 1])
        self.assertEqual(result[2].reranker_score, -2.)
        self.assertEqual(result[0].relevance_score, original[1].relevance_score)
        self.assertEqual(result[0].published_at, original[1].published_at)
        self.assertEqual(result[0].url, original[1].url)
        self.assertTrue(all(e.reranker_score is None for e in original))
        self.assertEqual(model.predict.call_args.args[0], [('Claim', e.text) for e in original])

    def test_invalid_scores_are_visible_failures(self):
        for scores in ([1.], [np.nan, 2.], [1., np.inf]):
            with self.subTest(scores=scores):
                model = Mock()
                model.predict.return_value = np.array(scores)
                with self.assertRaises(RerankerError):
                    CrossEncoderReranker(_model=model).rank('Claim', candidates(2))

    def test_empty_input_does_not_load_model(self):
        reranker = CrossEncoderReranker()
        self.assertEqual(reranker.rank('Claim', []), [])
        self.assertIsNone(reranker._model)

    def test_inference_failure_is_sanitized(self):
        model = Mock()
        model.predict.side_effect = RuntimeError('private runtime details')
        with self.assertRaisesRegex(RerankerError, '^Reranker failed: RuntimeError$'):
            CrossEncoderReranker(_model=model).rank('Claim', candidates())


class RerankerPipelineTests(unittest.IsolatedAsyncioTestCase):
    def make_service(self, reranker):
        result = SearchResult(title='Report', url='https://example.com/article')
        return VerificationService(
            search=Mock(search=AsyncMock(return_value=[result])),
            extractor=Mock(extract=AsyncMock(return_value=ExtractedArticle('Report', str(result.url), 'Example', 'body'))),
            selector=Mock(model_name='test-embedding', select=Mock(return_value=candidates())),
            verifier=None, reranker=reranker, candidate_pool_size=20)

    async def test_same_pool_promotes_candidate_outside_baseline_top_five(self):
        model = Mock()
        model.predict.return_value = np.array([0., 1., 2., 3., 4., 5.])
        service = self.make_service(CrossEncoderReranker(_model=model))
        result = await service.retrieve(VerificationRequest(claim='A sufficiently long claim.'))
        service.search.search.assert_awaited_once()
        service.extractor.extract.assert_awaited_once()
        self.assertEqual(service.selector.select.call_args.kwargs['limit'], 20)
        self.assertEqual(result.embedding_only_evidence[0].passage_id, 'passage-1')
        self.assertEqual(result.evidence[0].passage_id, 'passage-6')
        self.assertEqual(len(result.reranked_candidates), 6)
        self.assertEqual(len(result.evidence), 5)
        self.assertEqual(result.ranking_method, 'reranked')
        self.assertEqual(result.status, 'evidence_found')

    async def test_failure_keeps_baseline_and_does_not_claim_reranked_success(self):
        reranker = Mock(model_name='test-reranker')
        reranker.rank.side_effect = RerankerError('Reranker failed: RuntimeError')
        result = await self.make_service(reranker).retrieve(VerificationRequest(claim='A sufficiently long claim.'))
        self.assertEqual(result.status, 'reranker_unavailable')
        self.assertEqual(result.ranking_method, 'embedding_only')
        self.assertEqual(result.evidence, result.embedding_only_evidence)
        self.assertEqual(result.reranked_evidence, [])
        self.assertIn('fallback', result.warning)

    async def test_disabled_reranker_keeps_old_selection_limit(self):
        service = self.make_service(None)
        result = await service.retrieve(VerificationRequest(claim='A sufficiently long claim.'))
        self.assertEqual(service.selector.select.call_args.kwargs['limit'], 5)
        self.assertEqual(result.ranking_method, 'embedding_only')
        self.assertIsNone(result.reranker_model)


if __name__ == '__main__':
    unittest.main()
