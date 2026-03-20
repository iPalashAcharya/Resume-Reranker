from __future__ import annotations

from time import perf_counter

from mcp.server.fastmcp import FastMCP

from mcp_reranker_service.config import settings
from mcp_reranker_service.contracts import (
    CandidateRankResult,
    IndexResumesRequest,
    RerankRequest,
    RerankResponse,
)
from mcp_reranker_service.logging import configure_logging, get_logger
from mcp_reranker_service.providers import get_embedding_provider, get_llm_provider
from mcp_reranker_service.rag.ingestion.service import ResumeIngestionService
from mcp_reranker_service.rag.rerank.langchain_reranker import LangChainReranker
from mcp_reranker_service.rag.retrieval.scoring import (
    aggregate_candidate_scores,
    blend_scores,
    build_query_text,
)
from mcp_reranker_service.services.cache import InMemoryCache, hash_payload
from mcp_reranker_service.services.metrics import metrics
from mcp_reranker_service.services.tracing import new_trace_id
from mcp_reranker_service.storage import QdrantRepository
from mcp_reranker_service.workers import IndexQueue

configure_logging()
logger = get_logger("mcp_reranker")
mcp = FastMCP("resume-reranker")

repo = QdrantRepository()
embedder = get_embedding_provider()
llm_provider = get_llm_provider()
ingestion = ResumeIngestionService()
reranker = LangChainReranker(llm_provider)
embed_cache = InMemoryCache()
rerank_cache = InMemoryCache()
index_queue = IndexQueue()
index_jobs = {}


@mcp.tool()
def index_resumes_from_s3(payload: dict) -> dict:
    with metrics.timed("index_resumes"):
        request = IndexResumesRequest.model_validate(payload)
        response = ingestion.index_resumes(request)
        return response.model_dump()


@mcp.tool()
def index_resumes_from_s3_async(payload: dict) -> dict:
    request = IndexResumesRequest.model_validate(payload)
    job_id = new_trace_id()
    index_jobs[job_id] = index_queue.submit(request)
    return {"job_id": job_id, "status": "queued"}


@mcp.resource("index_job_status://{job_id}")
def index_job_status(job_id: str) -> str:
    fut = index_jobs.get(job_id)
    if fut is None:
        return "not_found"
    if not fut.done():
        return "running"
    return f"done:{fut.result().model_dump()}"


@mcp.tool()
def rerank_candidates_for_job_profile(payload: dict) -> dict:
    trace_id = new_trace_id()
    started = perf_counter()
    request = RerankRequest.model_validate(payload)

    qtext = build_query_text(request.job_profile.model_dump())
    embed_key = hash_payload({"q": qtext})
    query_vector = embed_cache.get(embed_key)
    if query_vector is None:
        query_vector = embedder.embed_query(qtext)
        embed_cache.put(embed_key, query_vector, settings.embed_cache_ttl_seconds)

    with metrics.timed("qdrant_search"):
        points = repo.search(vector=query_vector, limit=request.top_k_chunks or settings.top_k_chunks)
    aggregated = aggregate_candidate_scores(points)

    ranked = sorted(aggregated.items(), key=lambda x: x[1]["retrieval_score"], reverse=True)
    ranked = ranked[: request.rerank_top_n or settings.rerank_top_n]

    results: list[CandidateRankResult] = []
    for candidate_id, vals in ranked:
        rerank_key = hash_payload({"candidate_id": candidate_id, "q": qtext})
        llm_result = rerank_cache.get(rerank_key)
        if llm_result is None:
            evidence = "\n".join(
                [p.payload.get("text", "") for p in points if p.payload.get("candidate_id") == candidate_id][:3]
            )
            try:
                llm_result = reranker.rerank_one(qtext, evidence)
            except Exception:  # noqa: BLE001
                llm_result = {
                    "fit_score": vals["retrieval_score"] * 10,
                    "matched_skills": [],
                    "missing_skills": [],
                    "rationale": "LLM unavailable, used retrieval-only fallback.",
                }
            rerank_cache.put(rerank_key, llm_result, settings.rerank_cache_ttl_seconds)

        rerank_score = float(llm_result.get("fit_score", 0.0)) / 10
        final = blend_scores(vals["retrieval_score"], rerank_score)
        result = CandidateRankResult(
            candidate_id=candidate_id,
            retrieval_score=vals["retrieval_score"],
            rerank_score=rerank_score,
            final_score=final,
            matched_skills=llm_result.get("matched_skills", []),
            missing_skills=llm_result.get("missing_skills", []),
            rationale=llm_result.get("rationale", ""),
            debug={"coverage": vals["coverage"]} if request.include_debug else {},
        )
        results.append(result)

    ordered = sorted(results, key=lambda x: x.final_score, reverse=True)
    latency_ms = int((perf_counter() - started) * 1000)
    response = RerankResponse(
        candidates=ordered,
        model_ids={"embedding": embedder.model_id, "reranker": llm_provider.model_id},
        latency_ms=latency_ms,
        trace_id=trace_id,
    )
    logger.info("rerank_completed", trace_id=trace_id, latency_ms=latency_ms, result_count=len(ordered))
    return response.model_dump()


@mcp.resource("candidate_index_status://{candidate_id}")
def candidate_index_status(candidate_id: str) -> str:
    count = repo.count_for_candidate(candidate_id)
    return f"candidate_id={candidate_id}, chunk_count={count}"


def run() -> None:
    mcp.run()
