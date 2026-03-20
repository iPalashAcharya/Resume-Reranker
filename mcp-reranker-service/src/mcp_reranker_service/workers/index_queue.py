from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor

from mcp_reranker_service.config import settings
from mcp_reranker_service.contracts import IndexResumesRequest, IndexResumesResponse
from mcp_reranker_service.rag.ingestion import ResumeIngestionService


class IndexQueue:
    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=settings.worker_threads)
        self._service = ResumeIngestionService()

    def submit(self, request: IndexResumesRequest) -> Future[IndexResumesResponse]:
        return self._pool.submit(self._service.index_resumes, request)
