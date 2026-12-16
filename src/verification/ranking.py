"""Lexical retrieval, reciprocal rank fusion and deterministic diversification."""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

STOP = frozenset("a an and are as at be by for from has have in is it of on that the their this to was were with".split())


def tokens(text):
    return [word for word in re.findall(r"\d+(?:\.\d+)+|[^\W_]+", text.casefold())
            if word not in STOP]


def bm25(query, texts, k1=1.2, b=0.75):
    """Okapi BM25 with positive IDF. Each query term votes once."""
    terms = set(tokens(query))
    docs = [Counter(tokens(text)) for text in texts]
    n = len(docs)
    lengths = [sum(doc.values()) for doc in docs]
    avg = sum(lengths) / max(n, 1) or 1
    df = Counter(t for doc in docs for t in doc.keys() & terms)
    idf = {t: math.log1p((n - count + 0.5) / (count + 0.5)) for t, count in df.items()}
    scores = []
    for doc, length in zip(docs, lengths):
        norm = k1 * (1 - b + b * length / avg)
        scores.append(math.fsum(idf[t] * doc[t] * (k1 + 1) / (doc[t] + norm)
                                for t in doc.keys() & terms))
    return scores


def ranks(scores):
    result = [0] * len(scores)
    previous = None
    for position, i in enumerate(sorted(range(len(scores)), key=scores.__getitem__, reverse=True), 1):
        if scores[i] != previous:
            rank = position
            previous = scores[i]
        result[i] = rank
    return result


def fuse(dense, lexical, k=60):
    dr, lr = ranks(dense), ranks(lexical)
    # No lexical vote for documents with no matched terms.
    return [(dr[i], lr[i] if score > 0 else None,
             1 / (k + dr[i]) + (1 / (k + lr[i]) if score > 0 else 0))
            for i, score in enumerate(lexical)]


def renumber(items):
    return [p.model_copy(update={"source_id": i}) for i, p in enumerate(items, 1)]


def diversify(items, cap=2):
    if cap < 1:
        raise ValueError("cap must be positive")
    keep, deferred, count = [], [], Counter()
    for p in items:
        url = str(p.url).split("#")[0]
        (keep if count[url] < cap else deferred).append(p)
        count[url] += 1
    return renumber(keep + deferred)


def mmr(items, vectors, weight=0.8):
    """Optional comparison using rank-based relevance and normalized BGE vectors."""
    if len(items) < 2:
        return items
    matrix = np.stack([vectors[p.passage_id] for p in items])
    similarities = matrix @ matrix.T
    remaining = list(range(1, len(items)))
    chosen = [0]
    while remaining:
        def utility(i):
            relevance = 1 - i / (len(items) - 1)
            return weight * relevance - (1 - weight) * max(similarities[i, chosen])
        pick = max(remaining, key=utility)
        chosen.append(pick)
        remaining.remove(pick)
    return renumber([items[i] for i in chosen])
