from mcp_reranker_service.contracts import JobProfileInput, RerankRequest


def test_rerank_request_contract() -> None:
    req = RerankRequest(
        job_profile=JobProfileInput(
            title="Backend Engineer",
            required_skills=["python", "aws"],
        )
    )
    assert req.top_k_chunks == 60
    assert req.job_profile.title == "Backend Engineer"
