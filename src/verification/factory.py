"""Single composition point for the default production pipeline."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from .deepseek import DeepSeekVerifier
from .extract import ArticleExtractor
from .search import TavilySearch
from .semantic import SemanticEvidenceSelector
from .service import VerificationService
from .sources import SourceRegistry
from .rerank import CrossEncoderReranker


def build_verification_service() -> VerificationService:
    project_root = Path(__file__).resolve().parents[2]
    load_dotenv(project_root / ".env")
    registry = SourceRegistry.from_file(project_root / "configs" / "verification_sources.json")
    return VerificationService(
        search=TavilySearch(registry),
        extractor=ArticleExtractor(registry),
        selector=SemanticEvidenceSelector(os.getenv("RAG_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")),
        verifier=DeepSeekVerifier(),
        reranker=CrossEncoderReranker(model_name=os.getenv('RAG_RERANKER_MODEL', 'BAAI/bge-reranker-base'))
            if os.getenv('RAG_RERANKER_ENABLED', 'true').lower() == 'true' else None,
        candidate_pool_size=int(os.getenv('RAG_CANDIDATE_POOL_SIZE', '20')),
    )
