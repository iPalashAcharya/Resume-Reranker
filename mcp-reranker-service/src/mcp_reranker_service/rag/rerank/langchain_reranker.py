from __future__ import annotations

from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from tenacity import retry, stop_after_attempt, wait_exponential

from mcp_reranker_service.providers.interfaces import LLMProvider


class LangChainReranker:
    def __init__(self, llm_provider: LLMProvider) -> None:
        self.llm_provider = llm_provider
        self.prompt = ChatPromptTemplate.from_template(
            (
                "You are a strict recruitment evaluator.\n"
                "Job profile:\n{job_profile}\n\n"
                "Candidate evidence:\n{evidence}\n\n"
                "Return JSON with keys fit_score (0-10), matched_skills, missing_skills, rationale."
            )
        )

    @retry(wait=wait_exponential(min=1, max=8), stop=stop_after_attempt(3))
    def rerank_one(self, job_profile_text: str, candidate_evidence: str) -> dict[str, Any]:
        rendered = self.prompt.format(job_profile=job_profile_text, evidence=candidate_evidence)
        schema = {
            "type": "object",
            "properties": {
                "fit_score": {"type": "number"},
                "matched_skills": {"type": "array", "items": {"type": "string"}},
                "missing_skills": {"type": "array", "items": {"type": "string"}},
                "rationale": {"type": "string"},
            },
            "required": ["fit_score", "matched_skills", "missing_skills", "rationale"],
        }
        return self.llm_provider.generate_structured(prompt=rendered, schema=schema)
