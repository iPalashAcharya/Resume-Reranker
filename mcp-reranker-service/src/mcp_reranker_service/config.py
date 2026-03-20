from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "dev"
    log_level: str = "INFO"

    aws_region: str = "us-east-1"
    aws_s3_default_bucket: str = "resume-bucket"

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "resume_chunks"
    qdrant_vector_size: int = 768

    embedding_provider: str = "opensource"
    embedding_model: str = "BAAI/bge-base-en-v1.5"

    llm_provider: str = "opensource"
    llm_model: str = "open-source-reranker"
    llm_base_url: str = "http://localhost:11434"

    top_k_chunks: int = 60
    rerank_top_n: int = 15
    score_alpha: float = 0.4
    score_beta: float = 0.6

    worker_threads: int = 4
    embed_cache_ttl_seconds: int = 1800
    rerank_cache_ttl_seconds: int = 900


settings = Settings()
