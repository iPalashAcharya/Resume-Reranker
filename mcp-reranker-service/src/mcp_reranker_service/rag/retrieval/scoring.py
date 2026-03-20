from __future__ import annotations

from collections import defaultdict

from mcp_reranker_service.config import settings


def build_query_text(job_profile: dict) -> str:
    parts = [
        job_profile.get("title", ""),
        " ".join(job_profile.get("responsibilities", [])),
        "Required skills: " + ", ".join(job_profile.get("required_skills", [])),
        "Preferred skills: " + ", ".join(job_profile.get("preferred_skills", [])),
    ]
    return "\n".join([p for p in parts if p]).strip()


def aggregate_candidate_scores(points: list) -> dict[str, dict]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for p in points:
        candidate_id = p.payload.get("candidate_id")
        if not candidate_id:
            continue
        grouped[candidate_id].append(float(p.score))

    results: dict[str, dict] = {}
    for candidate_id, scores in grouped.items():
        top3 = sorted(scores, reverse=True)[:3]
        max_score = max(scores)
        mean_top = sum(top3) / max(len(top3), 1)
        deterministic = (0.7 * max_score) + (0.3 * mean_top)
        results[candidate_id] = {
            "retrieval_score": deterministic,
            "coverage": len(scores),
        }
    return results


def blend_scores(retrieval_score: float, rerank_score: float) -> float:
    return (settings.score_alpha * retrieval_score) + (settings.score_beta * rerank_score)
