"""Bounded, allow-listed article fetching with explicit failure reasons."""
from __future__ import annotations
import asyncio
from io import BytesIO
from time import monotonic
from collections import defaultdict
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
    pages: tuple[str, ...] = ()
    content_type: str | None = None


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

    max_pdf_pages = 20
    robots_ttl = 600

    def __init__(self, registry: SourceRegistry, *, transport=None):
        self.registry = registry
        self.transport = transport
        self._policies = {}
        self._host_locks = defaultdict(asyncio.Lock)
        self._parallel = asyncio.Semaphore(3)

    def client(self):
        return httpx.AsyncClient(timeout=15, follow_redirects=False, transport=self.transport,
                                 headers={"User-Agent": self.user_agent})

    @staticmethod
    async def _read(response, limit):
        parts, size = [], 0
        async for part in response.aiter_bytes():
            size += len(part)
            if size > limit:
                raise ExtractionError("response_too_large")
            parts.append(part)
        return b"".join(parts)

    async def _check_robots(self, client, url):
        key = urljoin(url, "/robots.txt")
        expires, policy = self._policies.get(key, (0, None))
        if monotonic() >= expires:
            async with client.stream("GET", key) as response:
                if response.status_code == 200:
                    body = await self._read(response, 512_000)
                    policy = RobotFileParser()
                    policy.parse(body.decode("utf-8", "replace").splitlines())
                elif response.status_code not in (404, 410):
                    raise ExtractionError(f"robots_unavailable_{response.status_code}")
                else:
                    policy = None
            self._policies[key] = (monotonic() + self.robots_ttl, policy)
        if policy and not policy.can_fetch(self.user_agent, url):
            raise ExtractionError("robots_disallowed")

    async def _download(self, client, url):
        for _ in range(4):
            if self.registry.match_url(url) is None:
                raise ExtractionError("untrusted_url_or_redirect")
            # Never hold a host lock while trying to acquire another on redirect.
            async with self._host_locks[httpx.URL(url).host], self._parallel:
                await self._check_robots(client, url)
                async with client.stream("GET", url) as response:
                    if response.is_redirect:
                        location = response.headers.get("location")
                        if not location:
                            raise ExtractionError("invalid_redirect")
                        url = urljoin(url, location)
                        continue
                    if response.status_code != 200:
                        raise ExtractionError(f"http_{response.status_code}")
                    mime = response.headers.get("content-type", "").split(";")[0].strip().lower()
                    if mime not in ("text/html", "application/xhtml+xml", "text/plain", "application/pdf"):
                        raise ExtractionError("unsupported_content_type")
                    return await self._read(response, self.max_bytes), url, mime
        raise ExtractionError("too_many_redirects")

    def _parse(self, result, body, url, mime):
        source = self.registry.match_url(url)
        if mime == "application/pdf":
            from pypdf import PdfReader
            try:
                reader = PdfReader(BytesIO(body))
                if reader.is_encrypted:
                    raise ExtractionError("encrypted_pdf")
                pages = tuple(clean_body(reader.pages[i].extract_text() or "")[:20000]
                              for i in range(min(self.max_pdf_pages, len(reader.pages))))
            except ExtractionError:
                raise
            except Exception as exc:
                raise ExtractionError("invalid_pdf") from exc
            if not any(len(page.split()) >= 5 for page in pages):
                raise ExtractionError("no_pdf_text")
            return ExtractedArticle(result.title, url, source.name, "\n\n".join(pages),
                                    pages=pages, content_type=mime)
        if mime == "text/plain":
            title, text, date = result.title, body.decode("utf-8", "replace"), None
        else:
            document = trafilatura.bare_extraction(body, url=url, with_metadata=True,
                date_extraction_params={"extensive_search": False, "original_date": True},
                include_comments=False, include_tables=False, favor_precision=True)
            if document is None:
                raise ExtractionError("insufficient_article_body")
            title, text, date = document.title or result.title, document.text or "", document.date
        if not usable_body(text, result.title):
            raise ExtractionError("insufficient_article_body")
        return ExtractedArticle(title, url, source.name, clean_body(text), date, content_type=mime)

    async def extract(self, result: SearchResult, *, client=None) -> ExtractedArticle:
        if client is None:
            async with self.client() as shared:
                return await self.extract(result, client=shared)
        try:
            body, url, mime = await self._download(client, str(result.url))
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
            raise ExtractionError("network_error") from exc
        try:
            return await asyncio.to_thread(self._parse, result, body, url, mime)
        except ExtractionError:
            raise
        except Exception as exc:
            raise ExtractionError("parse_error") from exc
