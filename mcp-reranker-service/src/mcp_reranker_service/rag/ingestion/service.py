from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from mcp_reranker_service.config import settings
from mcp_reranker_service.contracts import IndexResumesRequest, IndexResumesResponse
from mcp_reranker_service.providers import get_embedding_provider
from mcp_reranker_service.rag.ingestion.chunking import chunk_text
from mcp_reranker_service.rag.ingestion.parsers import detect_and_parse
from mcp_reranker_service.rag.ingestion.s3_loader import S3Loader
from mcp_reranker_service.storage import QdrantRepository


class ResumeIngestionService:
    def __init__(self) -> None:
        self.loader = S3Loader()
        self.embedder = get_embedding_provider()
        self.repo = QdrantRepository()
        self.pool = ThreadPoolExecutor(max_workers=settings.worker_threads)

    def index_resumes(self, request: IndexResumesRequest) -> IndexResumesResponse:
        indexed_candidates: list[str] = []
        failed: dict[str, str] = {}

        for doc in request.documents:
            try:
                data = self.loader.read_bytes(doc.s3_bucket, doc.s3_key)
                text = detect_and_parse(data, doc.s3_key)
                chunks = chunk_text(text, source_key=doc.s3_key)
                now = datetime.now(timezone.utc).isoformat()
                for chunk in chunks:
                    chunk["updated_at"] = now
                vectors = self.embedder.embed_documents([c["text"] for c in chunks])
                self.repo.delete_candidate(doc.candidate_id)
                self.repo.upsert_chunks(doc.candidate_id, chunks, vectors)
                indexed_candidates.append(doc.candidate_id)
            except Exception as exc:  # noqa: BLE001
                failed[doc.candidate_id] = str(exc)

        return IndexResumesResponse(indexed_candidates=indexed_candidates, failed=failed)
