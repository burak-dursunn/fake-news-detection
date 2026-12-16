"""Paired web retrieval experiments using the production retrieval service, without a verifier."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from itertools import zip_longest
import json
import re
from statistics import mean

import httpx

from .averitec import reference_pages, url_key
from .extract import ArticleExtractor, ExtractionError
from .schemas import SearchResult, VerificationRequest
from .service import VerificationService

TOP_K = 5
READ_LIMIT = 2 * TOP_K
ARMS = ("A", "B", "C")


def words(text):
    return re.findall(r"\w+", text.casefold())


def plans(claim, generated):
    """Never inject a baseline into the Qwen-only arm to fill a missing slot."""
    seen = {tuple(words(claim))}
    queries = []
    for text in generated:
        query = " ".join(text.split())
        key = tuple(words(query))
        if key and key not in seen and len(query) <= 350:
            queries.append(query)
            seen.add(key)
        if len(queries) == 2:
            break
    return {"A": [claim], "B": queries, "C": [claim] + queries[:1] if queries else []}


def interleave(groups):
    unique = {}
    for row in zip_longest(*groups):
        for item in row:
            if item is not None:
                unique.setdefault(str(item.url).split("#")[0], item)
                if len(unique) == READ_LIMIT:
                    return list(unique.values())
    return list(unique.values())


class FixedResults:
    """Bypass automatic query expansion while keeping the original claim for ranking."""
    def __init__(self, results):
        self.results = results

    async def search(self, claim, max_results):
        return self.results[:max_results]


class SharedPages(ArticleExtractor):
    """A URL has one body (or failure) per claim, independent of the method."""
    async def extract(self, result, *, client=None):
        key = str(result.url).split("#")[0]
        if key not in self.cache:
            try:
                self.cache[key] = await super().extract(result, client=client)
            except ExtractionError as exc:
                self.cache[key] = str(exc)
        value = self.cache[key]
        if isinstance(value, str):
            raise ExtractionError(value)
        return value

    def __init__(self, registry, **kwargs):
        super().__init__(registry, **kwargs)
        self.cache = {}


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


async def compare_case(case_id, claim, generated, provider, selector, reranker, folder, run_id,
                       *, transport=None):
    request = VerificationRequest(claim=claim, max_sources=TOP_K)
    plan = plans(request.claim, generated)
    domains = provider.registry.domains_for(request.claim)
    spec = dict(id=case_id, claim=request.claim, plan=plan, domains=domains, run_id=run_id)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (case_id.replace(":", "_") + ".json")
    state = json.loads(path.read_bytes()) if path.exists() else dict(spec=spec, searches={})
    if state["spec"] != spec:
        raise ValueError("Web settings or predictions changed. Select a new RUN.")
    if "arms" in state:
        return state

    # Persist each successful call before the next paid request. Provider errors propagate.
    searches = state["searches"]
    async with httpx.AsyncClient(timeout=25) as client:
        for query in plan["A"] + plan["B"]:
            if query not in searches:
                hits = await provider._request(client, query, READ_LIMIT, domains)
                searches[query] = [hit.model_dump(mode="json", exclude={"snippet"}) for hit in hits]
                save(path, state)

    pages = SharedPages(provider.registry, transport=transport)
    arms = {}
    for name, queries in plan.items():
        if not queries:
            arms[name] = dict(status="no_valid_rewrite", evidence=[], fetch_report=[], urls=[])
            continue
        results = interleave([[SearchResult(**item) for item in searches[q]] for q in queries])
        service = VerificationService(search=FixedResults(results), extractor=pages, selector=selector,
                                      reranker=reranker, verifier=None, candidate_pool_size=20, hybrid=True)
        row = await service.retrieve(request)
        if row.status in ("embedding_unavailable", "reranker_unavailable"):
            raise RuntimeError(row.warning)
        arm = row.model_dump(mode="json", include={
            "status", "ranking_method", "evidence", "fetch_report", "coverage_top_k",
            "retrieved_at", "embedding_model", "reranker_model"})
        arm["urls"] = [str(item.url) for item in results]
        arms[name] = arm
    state.update(arms=arms, unique_fetch_attempts=len(pages.cache))
    save(path, state)
    return state


def reference_scores(case, annotation, registry):
    """Only run once evidence lists have been frozen. Missing references are undefined."""
    domains = case["spec"]["domains"]
    refs = {key for key in reference_pages(annotation)
            if (source := registry.match_url("https://" + key)) and source.domain in domains}
    excerpts = [Counter(words(a["answer"])) for q in annotation["questions"] for a in q["answers"]
                if a.get("answer_type") == "Extractive" and len(words(a.get("answer") or "")) >= 5]

    def overlap(text):
        bag = Counter(words(text))
        return max((2 * sum((bag & answer).values()) / (sum(bag.values()) + sum(answer.values()))
                    for answer in excerpts), default=0)

    scores = {}
    for name, arm in case["arms"].items():
        passages = arm["evidence"]
        matches = [i for i, p in enumerate(passages, 1) if url_key(p["url"]) in refs]
        scores[name] = dict(
            queries=len(case["spec"]["plan"][name]), candidates=len(arm["urls"]),
            read=sum(f["status"] == "ok" for f in arm["fetch_report"]),
            passages=len(passages), sources=len({p["source_name"] for p in passages}),
            empty=int(not passages),
            search_url_hit=int(any(url_key(u) in refs for u in arm["urls"])) if refs else None,
            url_hit_at_5=int(bool(matches)) if refs else None,
            url_mrr_at_5=(1 / matches[0] if matches else 0) if refs else None,
            best_excerpt_f1_at_5=max((overlap(p["text"]) for p in passages), default=0) if excerpts else None)
    return scores


def summarize(rows):
    report = {}
    for name in ARMS:
        metrics = {}
        for key in rows[0][name]:
            values = [r[name][key] for r in rows if r[name][key] is not None]
            metrics[key] = {"n": len(values), "mean": mean(values) if values else None}
        report[name] = metrics
    return report


def review_id(case, passage):
    return sha256((case["spec"]["id"] + "|" + passage["passage_id"]).encode()).hexdigest()


def review_items(cases):
    """Blind to method and rank. Identical passages shared by methods are graded once."""
    for case in cases:
        unique = {review_id(case, p): p for arm in case["arms"].values() for p in arm["evidence"]}
        for key, passage in sorted(unique.items()):
            yield dict(key=key, claim=case["spec"]["claim"], url=passage["url"], text=passage["text"])


def review_scores(cases, grades):
    rows = []
    for case in cases:
        keys = {name: [review_id(case, p) for p in arm["evidence"]] for name, arm in case["arms"].items()}
        if any(grades.get(k) not in (0, 1, 2) for ids in keys.values() for k in ids):
            continue
        rows.append({name: dict(direct_hit_at_5=int(any(grades[k] == 2 for k in ids)),
                                direct_precision_at_5=sum(grades[k] == 2 for k in ids) / TOP_K)
                     for name, ids in keys.items()})
    return summarize(rows) if rows else {}
