"""Local semantic selection of the few article passages sent to the LLM."""

from __future__ import annotations

import re
import hashlib
from dataclasses import dataclass

import numpy as np

from .extract import ExtractedArticle
from .schemas import EvidenceChunk


def chunk_text(text: str, *, words_per_chunk: int = 110, overlap_words: int = 25) -> list[str]:
    if words_per_chunk <= 0 or overlap_words < 0:
        raise ValueError('Invalid chunk limits')
    # Lightweight sentence segmentation; avoid splitting common abbreviations.
    protected = re.sub(r'\b(Dr|Mr|Mrs|Ms|Prof|St)\.', r'\1<PERIOD>', text)
    sentences = [s.replace('<PERIOD>', '.').strip() for s in
                 re.split(r'(?<=[.!?])\s+|\n\s*\n', protected) if s.strip()]
    chunks, current = [], []
    for sentence in sentences:
        if current and sum(len(s.split()) for s in current) + len(sentence.split()) > words_per_chunk:
            chunks.append(' '.join(current))
            tail = current[-1]
            current = [tail] if len(tail.split()) <= overlap_words else []
        current.append(sentence)
    if current:
        chunks.append(' '.join(current))
    return chunks


def near_duplicate(left: str, right: str) -> bool:
    # Similar wording can conceal a changed date, number or negation.
    def factual_markers(text):
        return set(re.findall(r'\b(?:\d+(?:[.,]\d+)*|not|no|never|without|january|february|march|april|may|june|july|august|september|october|november|december)\b', text.lower()))
    if factual_markers(left) != factual_markers(right):
        return False
    def shingles(text):
        words = re.findall(r'\w+', text.lower())
        return {tuple(words[i:i+5]) for i in range(max(1, len(words)-4))}
    a, b = shingles(left), shingles(right)
    return bool(a and b) and len(a & b) / min(len(a), len(b)) >= 0.85


@dataclass
class SemanticEvidenceSelector:
    model_name: str = "BAAI/bge-small-en-v1.5"
    _model: object | None = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def select(self, claim: str, articles: list[ExtractedArticle], *, limit: int) -> list[EvidenceChunk]:
        candidates = [(article, chunk) for article in articles for chunk in chunk_text(article.text)
                      if len(chunk.split()) >= 25]
        if not candidates:
            return []
        model = self._load_model()
        # The BGE family benefits from this query prefix; other models still
        # receive a harmless natural-language query.
        embeddings = model.encode(
            [f"Represent this sentence for searching relevant passages: {claim}"] +
            [chunk for _, chunk in candidates],
            normalize_embeddings=True,
        )
        scores = np.asarray(embeddings[1:]) @ np.asarray(embeddings[0])
        ranked = sorted(enumerate(scores), key=lambda item: float(item[1]), reverse=True)
        evidence: list[EvidenceChunk] = []
        for candidate_index, score in ranked:
            article, chunk = candidates[candidate_index]
            if any(near_duplicate(chunk, previous.text) for previous in evidence):
                continue
            evidence.append(EvidenceChunk(
                source_id=len(evidence) + 1,
                source_name=article.source_name,
                title=article.title,
                url=article.url,
                text=chunk,
                relevance_score=max(0.0, min(1.0, float(score))),
                published_at=article.published_at,
                passage_id=hashlib.sha256((article.url.split('#')[0] + '\n' + chunk).encode()).hexdigest(),
                embedding_rank=len(evidence) + 1,
            ))
            if len(evidence) >= limit:
                break
        return evidence
