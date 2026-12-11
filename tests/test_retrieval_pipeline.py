import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx
import numpy as np
from fastapi.testclient import TestClient

from src.verification.extract import ArticleExtractor, ExtractedArticle, ExtractionError
from src.verification.schemas import SearchResult, VerificationRequest
from src.verification.service import VerificationService
from src.verification.semantic import SemanticEvidenceSelector
from src.verification.sources import SourceRegistry, TrustedSource


class ExtractionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.registry = SourceRegistry([TrustedSource('Example', 'example.com', 'official')])
        self.result = SearchResult(title='Report', url='https://example.com/article')

    async def test_redirect_outside_allowlist_never_requested(self):
        visited = []
        def handle(request):
            visited.append(str(request.url))
            if request.url.path == '/robots.txt':
                return httpx.Response(404)
            return httpx.Response(302, headers={'location': 'http://127.0.0.1/private'})
        extractor = ArticleExtractor(self.registry, transport=httpx.MockTransport(handle))
        with self.assertRaisesRegex(ExtractionError, 'untrusted'):
            await extractor.extract(self.result)
        self.assertEqual(len(visited), 2)

    async def test_robots_disallow(self):
        def handle(request):
            self.assertEqual(request.url.path, '/robots.txt')
            return httpx.Response(200, text='User-agent: *\nDisallow: /')
        with self.assertRaisesRegex(ExtractionError, 'robots_disallowed'):
            await ArticleExtractor(self.registry, transport=httpx.MockTransport(handle)).extract(self.result)

    async def test_extracts_body_and_publication_date(self):
        body = ('This detailed report describes an important event and its consequences for the community. ' * 10)
        html = '<html><head><title>Report</title><meta property="article:published_time" content="2024-08-14T12:00:00Z"></head><body><article><h1>Report</h1><p>' + body + '</p></article></body></html>'
        def handle(request):
            if request.url.path == '/robots.txt':
                return httpx.Response(404)
            return httpx.Response(200, text=html, headers={'content-type': 'text/html'})
        article = await ArticleExtractor(self.registry, transport=httpx.MockTransport(handle)).extract(self.result)
        self.assertEqual(article.published_at, '2024-08-14')
        self.assertIn('important event', article.text)

    async def test_size_limit(self):
        def handle(request):
            if request.url.path == '/robots.txt':
                return httpx.Response(404)
            return httpx.Response(200, text='x'*200, headers={'content-type': 'text/html'})
        extractor = ArticleExtractor(self.registry, transport=httpx.MockTransport(handle))
        extractor.max_bytes = 100
        with self.assertRaisesRegex(ExtractionError, 'too_large'):
            await extractor.extract(self.result)


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_embedding_environment_error_is_not_no_evidence(self):
        result = SearchResult(title='Test', url='https://example.com/article')
        article = ExtractedArticle('Test', str(result.url), 'Example', 'body')
        selector = Mock(model_name='test')
        selector.select.side_effect = ImportError('DLL blocked')
        service = VerificationService(search=Mock(search=AsyncMock(return_value=[result])),
            extractor=Mock(extract=AsyncMock(return_value=article)), selector=selector, verifier=None)
        response = await service.retrieve(VerificationRequest(claim='A sufficiently long claim.'))
        self.assertEqual(response.status, 'embedding_unavailable')
        self.assertEqual(response.fetch_report[0].status, 'ok')
        self.assertEqual(response.evidence, [])

    async def test_empty_retrieval_never_calls_llm(self):
        verifier = Mock()
        service = VerificationService(search=Mock(search=AsyncMock(return_value=[])),
            extractor=Mock(), selector=Mock(model_name='test'), verifier=verifier)
        response = await service.verify(VerificationRequest(claim='A sufficiently long claim.'))
        self.assertEqual(response.model, 'not_called')
        self.assertEqual(response.verdict.value, 'insufficient_evidence')
        verifier.verify.assert_not_called()

    async def test_failed_extraction_is_visible(self):
        result = SearchResult(title='Test', url='https://example.com/article')
        service = VerificationService(search=Mock(search=AsyncMock(return_value=[result, result])),
            extractor=Mock(extract=AsyncMock(side_effect=ExtractionError('http_403'))),
            selector=Mock(model_name='test'), verifier=None)
        response = await service.retrieve(VerificationRequest(claim='A sufficiently long claim.'))
        self.assertEqual(len(response.fetch_report), 1)
        self.assertEqual(response.fetch_report[0].reason, 'http_403')
        self.assertEqual(response.status, 'no_usable_articles')


class SelectorTests(unittest.TestCase):
    def test_duplicate_passages_are_removed_and_date_preserved(self):
        text = 'On 14 August 2024 the organization declared an emergency. ' + 'The decision covers several affected countries and calls for coordinated international action to contain the outbreak.'
        articles = [ExtractedArticle('A', 'https://example.com/a', 'Example', text, '2024-08-14'),
                    ExtractedArticle('B', 'https://example.com/b', 'Example', text, '2024-08-14')]
        model = Mock()
        model.encode.return_value = np.array([[1., 0.], [1., 0.], [1., 0.]])
        selector = SemanticEvidenceSelector(_model=model)
        result = selector.select('Emergency declaration', articles, limit=5)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].published_at, '2024-08-14')


class APITests(unittest.TestCase):
    def test_retrieve_does_not_require_classifier_or_llm(self):
        import server
        original = server.verification_service
        server.verification_service = Mock(retrieve=AsyncMock(return_value={'status': 'no_search_results'}))
        try:
            with TestClient(server.app) as client:
                self.assertEqual(client.post('/retrieve', json={'claim': 'A sufficiently long claim.'}).status_code, 200)
                self.assertEqual(client.post('/retrieve', json={'claim': '            x'}).status_code, 422)
        finally:
            server.verification_service = original


class LLMValidationTests(unittest.IsolatedAsyncioTestCase):
    async def _verify(self, payload):
        from src.verification.deepseek import DeepSeekVerifier
        from src.verification.schemas import EvidenceChunk
        response = Mock()
        response.status_code = 200
        import json
        response.json.return_value = {'choices': [{'message': {'content': json.dumps(payload)}}]}
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.post.return_value = response
        evidence = [EvidenceChunk(source_id=1, source_name='Example', title='Report',
            url='https://example.com/a', text='Example evidence.', relevance_score=0.8)]
        with patch('src.verification.deepseek.httpx.AsyncClient', return_value=client):
            return await DeepSeekVerifier(api_key='fake-test-key').verify('A factual claim.', evidence)

    async def test_unknown_inline_citation_rejected(self):
        from src.verification.deepseek import VerificationModelError
        with self.assertRaises(VerificationModelError):
            await self._verify({'verdict': 'supported', 'confidence': 'high',
                                'reason': 'Confirmed by [SOURCE 99].', 'source_ids': [1]})

    async def test_uncited_verdict_rejected(self):
        from src.verification.deepseek import VerificationModelError
        with self.assertRaises(VerificationModelError):
            await self._verify({'verdict': 'refuted', 'confidence': 'high',
                                'reason': 'It is false.', 'source_ids': []})

    async def test_matching_citation_accepted(self):
        result = await self._verify({'verdict': 'supported', 'confidence': 'low',
                                    'reason': 'Supported by [SOURCE 1].', 'source_ids': [1]})
        self.assertEqual(result.source_ids, [1])


if __name__ == '__main__':
    unittest.main()
