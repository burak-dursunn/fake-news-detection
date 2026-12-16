"""Replaceable second-stage relevance scoring; no truth classification."""
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .schemas import EvidenceChunk

RERANK_REV = '2cfc18c9415c912f9d8155881c133215df768a70'

class RerankerError(RuntimeError):
    pass


class Reranker(Protocol):
    model_name: str

    def rank(self, claim: str, candidates: list[EvidenceChunk]) -> list[EvidenceChunk]: ...


@dataclass
class CrossEncoderReranker:
    model_name: str = 'BAAI/bge-reranker-base'
    batch_size: int = 8
    max_length: int = 512
    revision: str | None = None
    include_title: bool = False
    _model: object | None = field(default=None, repr=False)

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            from torch import nn
            revision = self.revision or (RERANK_REV if self.model_name == 'BAAI/bge-reranker-base' else None)
            self._model = CrossEncoder(self.model_name, max_length=self.max_length,
                revision=revision, activation_fn=nn.Identity(), trust_remote_code=False)
        return self._model

    def rank(self, claim, candidates):
        if not candidates:
            return []
        try:
            model = self._load_model()
            # Raw relevance logits, not probabilities. Do not overwrite cosine scores.
            pairs = [(claim, (e.title[:160] + '\n' if self.include_title and e.title else '') + e.text)
                     for e in candidates]
            scores = np.asarray(model.predict(pairs,
                batch_size=self.batch_size, show_progress_bar=False,
                convert_to_numpy=True)).reshape(-1)
            if len(scores) != len(candidates) or not np.isfinite(scores).all():
                raise ValueError('Invalid reranker scores')
            order = sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), i))
            return [candidates[i].model_copy(update={
                'source_id': rank, 'reranker_score': float(scores[i]),
                'embedding_rank': candidates[i].embedding_rank or i + 1,
            }) for rank, i in enumerate(order, 1)]
        except Exception as error:
            raise RerankerError('Reranker failed: ' + type(error).__name__) from error
