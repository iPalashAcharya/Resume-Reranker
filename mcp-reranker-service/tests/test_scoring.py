from types import SimpleNamespace

from mcp_reranker_service.rag.retrieval import aggregate_candidate_scores, blend_scores


def test_aggregate_scores() -> None:
    points = [
        SimpleNamespace(payload={"candidate_id": "c1"}, score=0.9),
        SimpleNamespace(payload={"candidate_id": "c1"}, score=0.8),
        SimpleNamespace(payload={"candidate_id": "c2"}, score=0.4),
    ]
    result = aggregate_candidate_scores(points)
    assert "c1" in result
    assert result["c1"]["retrieval_score"] > result["c2"]["retrieval_score"]


def test_blend_scores() -> None:
    score = blend_scores(0.5, 0.7)
    assert 0.0 <= score <= 1.0
