"""Stable input/output contracts for the verification pipeline."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, HttpUrl, field_validator


class Verdict(str, Enum):
    SUPPORTED = "supported"
    REFUTED = "refuted"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class Confidence(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class VerificationRequest(BaseModel):
    """A single, self-contained factual claim to verify."""

    claim: str = Field(min_length=12, max_length=4_000)
    max_sources: int = Field(default=5, ge=1, le=10)

    @field_validator("claim", mode="before")
    @classmethod
    def normalize_claim(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError('claim must be text')
        normalized = " ".join(value.split())
        if not normalized:
            raise ValueError("claim cannot be blank")
        return normalized


class SearchResult(BaseModel):
    title: str
    url: HttpUrl
    snippet: str = ""
    source_name: str | None = None


class EvidenceChunk(BaseModel):
    source_id: int
    source_name: str
    title: str
    url: HttpUrl
    text: str = Field(min_length=1)
    relevance_score: float = Field(ge=0.0, le=1.0)
    published_at: str | None = None
    passage_id: str | None = None
    embedding_rank: int | None = None
    reranker_score: float | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    fusion_score: float | None = None
    focus_sentence: str | None = None
    page_number: int | None = None


class VerificationResponse(BaseModel):
    claim: str
    verdict: Verdict
    confidence: Confidence
    reason: str
    source_ids: list[int]
    evidence: list[EvidenceChunk]
    model: str


class FetchOutcome(BaseModel):
    url: HttpUrl
    status: str
    reason: str | None = None
    final_url: str | None = None
    seconds: float | None = None
    content_type: str | None = None


class PassageCheck(BaseModel):
    rank: int
    passage_id: str | None
    matched_names: list[str]
    matched_numbers: list[str]
    dates: list[str]


class Coverage(BaseModel):
    status: str
    negation_review: bool
    names: list[str]
    numbers: list[str]
    dates: list[str]
    missing_names: list[str]
    missing_numbers: list[str]
    missing_dates: list[str]
    other_full_dates: list[str]
    checks: list[PassageCheck]


class RetrievalResponse(BaseModel):
    claim: str
    status: str
    search_results: int
    fetch_report: list[FetchOutcome]
    evidence: list[EvidenceChunk]
    embedding_model: str
    retrieved_at: str
    warning: str = 'Semantic relevance is not a truth probability or a verdict.'
    reranker_model: str | None = None
    ranking_method: str = 'embedding_only'
    embedding_candidates: list[EvidenceChunk] = Field(default_factory=list)
    embedding_only_evidence: list[EvidenceChunk] = Field(default_factory=list)
    reranked_evidence: list[EvidenceChunk] = Field(default_factory=list)
    reranked_candidates: list[EvidenceChunk] = Field(default_factory=list)
    coverage: Coverage | None = None
    rerank_seconds: float | None = None
    hybrid_candidates: list[EvidenceChunk] = Field(default_factory=list)
    selected_candidates: list[EvidenceChunk] = Field(default_factory=list)
    coverage_top_k: Coverage | None = None
    queries: list[str] = Field(default_factory=list)
    timings: dict[str, float] = Field(default_factory=dict)
