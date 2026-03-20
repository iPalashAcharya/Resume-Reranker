from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class JobProfileInput(BaseModel):
    title: str
    responsibilities: list[str] = Field(default_factory=list)
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    min_experience_years: float | None = None
    location: str | None = None
    filters: dict[str, Any] = Field(default_factory=dict)


class ResumeDocumentRef(BaseModel):
    candidate_id: str
    s3_bucket: str
    s3_key: str
    etag: str | None = None
    updated_at: datetime | None = None


class RerankRequest(BaseModel):
    job_profile: JobProfileInput
    candidate_ids: list[str] | None = None
    top_k_chunks: int = 60
    rerank_top_n: int = 15
    include_debug: bool = False


class CandidateRankResult(BaseModel):
    candidate_id: str
    retrieval_score: float
    rerank_score: float
    final_score: float
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    rationale: str = ""
    debug: dict[str, Any] = Field(default_factory=dict)


class RerankResponse(BaseModel):
    candidates: list[CandidateRankResult]
    model_ids: dict[str, str]
    latency_ms: int
    trace_id: str


class IndexResumesRequest(BaseModel):
    documents: list[ResumeDocumentRef]


class IndexResumesResponse(BaseModel):
    indexed_candidates: list[str] = Field(default_factory=list)
    failed: dict[str, str] = Field(default_factory=dict)


class CandidateIndexStatus(BaseModel):
    candidate_id: str
    chunk_count: int
    last_indexed_at: datetime | None = None
