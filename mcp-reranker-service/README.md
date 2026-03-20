# MCP Resume Reranker Service

Model Context Protocol (MCP) server for resume reranking using LangChain + Qdrant, with resumes sourced from AWS S3.

## Features

- MCP tools for indexing and reranking
- S3 -> parse/chunk/embed -> Qdrant ingestion
- Retrieval + deterministic candidate scoring
- LangChain reranking with structured output and fallback
- Provider-agnostic interfaces for embeddings and LLMs
- Async indexing queue, cache, metrics, tracing IDs

## MCP Tools

- `index_resumes_from_s3`
- `index_resumes_from_s3_async`
- `rerank_candidates_for_job_profile`

## MCP Resources

- `candidate_index_status://{candidate_id}`
- `index_job_status://{job_id}`

## Quickstart

1. Create env:
  - `cp .env.example .env`
2. Install:
  - `pip install -e .[dev]`
3. Run:
  - `python -m mcp_reranker_service.main`

## Testing

- `pytest`

## Notes

- Default providers are open-source placeholders and can be swapped by implementing `providers/interfaces.py`.
- The service is model-agnostic by design: provider modules are the only model-specific layer.

