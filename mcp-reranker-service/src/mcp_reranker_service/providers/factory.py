from mcp_reranker_service.config import settings
from mcp_reranker_service.providers.interfaces import EmbeddingProvider, LLMProvider
from mcp_reranker_service.providers.opensource import OpenSourceEmbeddingProvider, OpenSourceLLMProvider


def get_embedding_provider() -> EmbeddingProvider:
    if settings.embedding_provider == "opensource":
        return OpenSourceEmbeddingProvider()
    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider}")


def get_llm_provider() -> LLMProvider:
    if settings.llm_provider == "opensource":
        return OpenSourceLLMProvider()
    raise ValueError(f"Unsupported llm provider: {settings.llm_provider}")
