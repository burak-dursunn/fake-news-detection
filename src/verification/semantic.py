"""Local semantic selection of the few article passages sent to the LLM."""

from __future__ import annotations

import re
import hashlib
from dataclasses import dataclass

import numpy as np

from .extract import ExtractedArticle
from .schemas import EvidenceChunk
from .ranking import bm25, fuse, renumber



EMBED_REV = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


def sentences(text):
    # Split at whitespace so evidence excerpts always remain literal substrings.
    for block in re.split(r"\n\s*\n", text):
        start = 0
        for match in re.finditer(r"(?<=[.!?])\s+", block):
            if re.search(r"\b(?:Dr|Mr|Mrs|Ms|Prof|St|[A-Z])\.$", block[max(0, match.start()-8):match.start()]):
                continue
            yield block[start:match.start()].strip()
            start = match.end()
        if block[start:].strip():
            yield block[start:].strip()


def chunk_text(text: str, *, words_per_chunk: int = 110, overlap_words: int = 25) -> list[str]:
    if words_per_chunk <= 0 or overlap_words < 0:
        raise ValueError("Invalid chunk limits")
    chunks, current, total = [], [], 0
    for sentence in sentences(text):
        words = sentence.split()
        for offset in range(0, len(words), words_per_chunk):
            part = words[offset:offset + words_per_chunk]
            if current and total + len(part) > words_per_chunk:
                chunks.append(" ".join(current))
                tail = current[-1]
                size = len(tail.split())
                current = [tail] if size <= overlap_words and size + len(part) <= words_per_chunk else []
                total = size if current else 0
            current.append(" ".join(part))
            total += len(part)
    if current:
        chunks.append(" ".join(current))
    return chunks


def near_duplicate(left: str, right: str) -> bool:
    # Similar wording can conceal a changed date, number or negation.
    def factual_markers(text):
        return set(re.findall(r'\b(?:\d+(?:[.,]\d+)*|one|two|three|four|five|six|seven|eight|nine|ten|cannot|not|no|never|without|january|february|march|april|may|june|july|august|september|october|november|december)\b', text.lower()))
    if factual_markers(left) != factual_markers(right):
        return False
    def shingles(text):
        words = re.findall(r'\w+', text.lower())
        return {tuple(words[i:i+5]) for i in range(max(1, len(words)-4))}
    a, b = shingles(left), shingles(right)
    return bool(a and b) and len(a & b) / min(len(a), len(b)) >= 0.85


@dataclass
class Selection:
    dense: list[EvidenceChunk]
    hybrid: list[EvidenceChunk]
    vectors: dict[str, np.ndarray]


@dataclass
class SemanticEvidenceSelector:
    model_name: str = "BAAI/bge-small-en-v1.5"
    _model: object | None = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            revision = EMBED_REV if self.model_name == "BAAI/bge-small-en-v1.5" else None
            self._model = SentenceTransformer(self.model_name, revision=revision, trust_remote_code=False)
        return self._model

    def select(self, claim, articles, *, limit):
        return self.select_pool(claim, articles, limit=limit).dense

    def select_pool(self, claim, articles, *, limit, prechunked=False):
        pool = []
        for article in articles:
            pages = getattr(article, "pages", ())
            sections = enumerate(pages, 1) if pages else [(None, article.text)]
            for number, text in sections:
                # FEVER candidates are independent sentences. Never concatenate them.
                chunks = [text] if prechunked else chunk_text(text)
                for chunk in chunks:
                    if chunk.strip() and (prechunked or len(chunk.split()) >= 5):
                        pool.append((article, chunk, number))
        if not pool:
            return Selection([], [], {})
        inputs = [(a.title[:160] + "\n" if a.title else "") + chunk for a, chunk, _ in pool]
        prefix = "Represent this sentence for searching relevant passages: " if self.model_name.startswith("BAAI/bge-") else ""
        matrix = np.asarray(self._load_model().encode(
            [prefix + claim] + inputs, normalize_embeddings=True, show_progress_bar=False))
        if len(matrix) != len(pool) + 1 or not np.isfinite(matrix).all():
            raise ValueError("Invalid embedding output")
        scores = matrix[1:] @ matrix[0]
        lexical = bm25(claim, inputs)
        fused = fuse(scores, lexical)
        vectors, evidence = {}, {}

        def take(order):
            selected = []
            for i in order:
                article, chunk, page = pool[i]
                if any(near_duplicate(chunk, p.text) for p in selected):
                    continue
                if i not in evidence:
                    identity = article.url.split("#")[0] + (f"#page={page}" if page else "")
                    pid = hashlib.sha256((identity + "\n" + chunk).encode()).hexdigest()
                    vectors[pid] = matrix[i+1]
                    dr, lr, score = fused[i]
                    excerpts = list(sentences(chunk)) or [chunk]
                    matches = bm25(claim, excerpts)
                    focus = excerpts[max(range(len(matches)), key=matches.__getitem__)] if max(matches) > 0 else None
                    evidence[i] = EvidenceChunk(
                        source_id=0, source_name=article.source_name, title=article.title, url=article.url,
                        text=chunk, relevance_score=float(np.clip(scores[i], 0, 1)),
                        published_at=article.published_at, passage_id=pid, page_number=page,
                        embedding_rank=dr, bm25_score=lexical[i], bm25_rank=lr, fusion_score=score,
                        focus_sentence=focus)
                selected.append(evidence[i])
                if len(selected) == limit:
                    break
            return renumber(selected)

        dense = take(sorted(range(len(pool)), key=lambda i: -float(scores[i])))
        hybrid = take(sorted(range(len(pool)), key=lambda i: (-fused[i][2], fused[i][0], i)))
        return Selection(dense, hybrid, vectors)
