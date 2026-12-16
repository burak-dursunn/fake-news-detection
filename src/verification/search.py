"""Search-provider boundary. Replace this adapter without changing the pipeline."""

from __future__ import annotations

import os
from typing import Protocol

import httpx
from pydantic import ValidationError

from .queries import query_plan
from .schemas import SearchResult
from .sources import SourceRegistry


class SearchProviderError(RuntimeError):
    pass


class SearchProvider(Protocol):
    async def search(self, claim: str, max_results: int) -> list[SearchResult]: ...


class TavilySearch:
    """Default evidence-search adapter with an explicit trusted-domain filter."""

    endpoint = "https://api.tavily.com/search"

    def __init__(self, registry: SourceRegistry, *, api_key: str | None = None, query_budget=2) -> None:
        self.query_budget = query_budget
        self.registry = registry
        self.api_key = api_key or os.getenv("TAVILY_API_KEY")

    async def search(self, claim: str, max_results: int) -> list[SearchResult]:
        results, _, _ = await self.search_with_report(claim, max_results)
        return results

    async def search_with_report(self, claim, max_results):
        queries = query_plan(claim, self.query_budget)
        groups, warnings = [], []
        async with httpx.AsyncClient(timeout=25.0) as client:
            for i, query in enumerate(queries):
                domains = self.registry.domains_for(claim, specialist=i > 0)
                try:
                    groups.append(await self._request(client, query, max_results, domains))
                except SearchProviderError:
                    if not i:
                        raise
                    warnings.append("Secondary search unavailable")
        # Interleave the two lists so the original claim cannot exhaust the fetch budget.
        unique = {}
        for rank in range(max_results):
            for group in groups:
                if rank < len(group):
                    item = group[rank]
                    unique.setdefault(str(item.url).split("#")[0], item)
        return list(unique.values())[:max_results], queries, warnings

    async def _request(self, client, query, max_results, domains):
        if not self.api_key:
            raise SearchProviderError("Tavily search is not configured. Set TAVILY_API_KEY in .env.")
        payload = {
            "api_key": self.api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": min(max_results, 20),
            "include_domains": domains,
            "include_raw_content": False,
            "topic": "general",
        }
        try:
            response = await client.post(self.endpoint, json=payload)
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise SearchProviderError('Tavily search failed; check service availability, credentials and quota.') from error

        results: list[SearchResult] = []
        try:
            items = response.json().get('results', [])
            if not isinstance(items, list):
                raise ValueError('Invalid results')
        except (ValueError, AttributeError) as error:
            raise SearchProviderError('Tavily returned an invalid response.') from error
        seen = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            url = item.get("url", "")
            if not isinstance(url, str) or url in seen:
                continue
            source = self.registry.match_url(url)
            # Defence in depth: never accept a result outside our allow-list.
            if source is None or source.domain not in domains:
                continue
            try:
                results.append(SearchResult(
                    title=item.get("title") or "Untitled result",
                    url=url,
                    snippet=item.get("content") or "",
                    source_name=source.name,
                ))
            except ValidationError:
                continue
            seen.add(url)
        return results


class GoogleProgrammableSearch:
    """Adapter for an existing Google Programmable Search JSON integration.

    Google has announced the JSON API is closed to new customers and will be
    retired in 2027. Keeping it behind this adapter makes a future Google
    migration a one-file change.
    """

    endpoint = "https://customsearch.googleapis.com/customsearch/v1"

    def __init__(self, registry: SourceRegistry, *, api_key: str | None = None,
                 search_engine_id: str | None = None) -> None:
        self.registry = registry
        self.api_key = api_key or os.getenv("GOOGLE_SEARCH_API_KEY")
        self.search_engine_id = search_engine_id or os.getenv("GOOGLE_SEARCH_ENGINE_ID")

    async def search(self, claim: str, max_results: int) -> list[SearchResult]:
        if not self.api_key or not self.search_engine_id:
            raise SearchProviderError(
                "Google search is not configured. Set GOOGLE_SEARCH_API_KEY and "
                "GOOGLE_SEARCH_ENGINE_ID in .env."
            )
        params = {
            "key": self.api_key,
            "cx": self.search_engine_id,
            "q": claim,
            "num": min(max_results, 10),
            "safe": "active",
        }
        try:
            async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
                response = await client.get(self.endpoint, params=params)
                response.raise_for_status()
        except httpx.HTTPError as error:
            raise SearchProviderError('Google search failed; check service availability, credentials and quota.') from error

        results: list[SearchResult] = []
        for item in response.json().get("items", []):
            url = item.get("link", "")
            source = self.registry.match_url(url)
            # The code enforces the same allow-list configured in Google's CSE.
            if source is None:
                continue
            results.append(SearchResult(
                title=item.get("title", "Untitled result"),
                url=url,
                snippet=item.get("snippet", ""),
                source_name=source.name,
            ))
        return results
