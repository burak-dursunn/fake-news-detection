"""Bounded, allow-listed article fetching with explicit failure reasons."""
from __future__ import annotations
import asyncio
import re
from dataclasses import dataclass
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import httpx
import trafilatura
from .schemas import SearchResult
from .sources import SourceRegistry


@dataclass(frozen=True)
class ExtractedArticle:
    title: str
    url: str
    source_name: str
    text: str
    published_at: str | None = None


class ExtractionError(RuntimeError):
    """Safe public reason; never includes request headers or credentials."""


def clean_body(text: str) -> str:
    return '\n\n'.join(line.strip() for line in text.splitlines()
        if line.strip() and not re.fullmatch(
            r'(Media Contacts|Reading time:.*|Share|Overview)', line.strip(), re.I))


def usable_body(text: str, title: str) -> bool:
    remainder = clean_body(text).replace(title, '').strip()
    return len(remainder.split()) >= 35 and bool(re.search(r'[.!?](?:\s|$)', remainder))


class ArticleExtractor:
    user_agent = 'FakeNewsVerificationPrototype'
    max_bytes = 2_000_000

    def __init__(self, registry: SourceRegistry, *, transport=None):
        self.registry = registry
        self.transport = transport

    async def _download(self, client, url):
        for _ in range(4):
            if self.registry.match_url(url) is None:
                raise ExtractionError('untrusted_url_or_redirect')
            async with client.stream('GET', url) as response:
                if response.is_redirect:
                    location = response.headers.get('location')
                    if not location:
                        raise ExtractionError('invalid_redirect')
                    url = urljoin(url, location)
                    continue
                if response.status_code != 200:
                    raise ExtractionError(f'http_{response.status_code}')
                content_type = response.headers.get('content-type', '').split(';')[0]
                if content_type not in ('text/html', 'application/xhtml+xml', 'text/plain'):
                    raise ExtractionError('unsupported_content_type')
                parts, size = [], 0
                async for part in response.aiter_bytes():
                    size += len(part)
                    if size > self.max_bytes:
                        raise ExtractionError('response_too_large')
                    parts.append(part)
                return b''.join(parts), url
        raise ExtractionError('too_many_redirects')

    async def extract(self, result: SearchResult) -> ExtractedArticle | None:
        url = str(result.url)
        if self.registry.match_url(url) is None:
            raise ExtractionError('untrusted_url')
        try:
            async with httpx.AsyncClient(timeout=20, follow_redirects=False,
                    transport=self.transport, headers={'User-Agent': self.user_agent}) as client:
                # Fail closed when robots policy cannot be established.
                robots_url = urljoin(url, '/robots.txt')
                robots = await client.get(robots_url)
                if robots.status_code == 200:
                    parser = RobotFileParser()
                    parser.parse(robots.text.splitlines())
                    if not parser.can_fetch(self.user_agent, url):
                        raise ExtractionError('robots_disallowed')
                elif robots.status_code not in (404, 410):
                    raise ExtractionError('robots_unavailable')
                html, final_url = await self._download(client, url)
        except httpx.HTTPError as error:
            raise ExtractionError('network_error') from error
        document = await asyncio.to_thread(trafilatura.bare_extraction, html,
            url=final_url, with_metadata=True,
            date_extraction_params={'extensive_search': False, 'original_date': True},
            include_comments=False, include_tables=False, favor_precision=True)
        if document is None or not usable_body(document.text or '', result.title):
            raise ExtractionError('insufficient_article_body')
        source = self.registry.match_url(final_url)
        return ExtractedArticle(title=document.title or result.title, url=final_url,
            source_name=source.name, text=clean_body(document.text),
            published_at=document.date)
