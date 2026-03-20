from __future__ import annotations

from typing import Any

from sentence_transformers import SentenceTransformer

from mcp_reranker_service.config import settings
from mcp_reranker_service.providers.interfaces import EmbeddingProvider, LLMProvider


class OpenSourceEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model_name: str | None = None) -> None:
        self.model_id = model_name or settings.embedding_model
        self._model = SentenceTransformer(self.model_id)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        query = f"Represent this sentence for searching relevant passages: {text}"
        return self._model.encode([query], normalize_embeddings=True)[0].tolist()


class OpenSourceLLMProvider(LLMProvider):
    """
    Minimal open-source fallback implementation.
    Replace with local model endpoint integration for production use.
    """

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or settings.llm_model

    def generate_structured(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        _ = prompt
        _ = schema
        # Deterministic stub to keep the service model-agnostic and testable.
        return {
            "fit_score": 6.0,
            "matched_skills": [],
            "missing_skills": [],
            "rationale": "Fallback open-source reranker response.",
        }
