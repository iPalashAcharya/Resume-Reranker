from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.http import models

from mcp_reranker_service.config import settings


class QdrantRepository:
    def __init__(self) -> None:
        self.client = QdrantClient(url=settings.qdrant_url)
        self.collection = settings.qdrant_collection
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        collections = self.client.get_collections().collections
        if any(c.name == self.collection for c in collections):
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(
                size=settings.qdrant_vector_size,
                distance=models.Distance.COSINE,
            ),
        )

    def delete_candidate(self, candidate_id: str) -> None:
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="candidate_id", match=models.MatchValue(value=candidate_id))]
                )
            ),
        )

    def upsert_chunks(self, candidate_id: str, chunks: list[dict], vectors: list[list[float]]) -> int:
        points: list[models.PointStruct] = []
        now = datetime.now(timezone.utc).isoformat()
        for chunk, vector in zip(chunks, vectors, strict=False):
            payload = {
                "candidate_id": candidate_id,
                "text": chunk["text"],
                "section": chunk.get("section", "unknown"),
                "source_key": chunk.get("source_key"),
                "updated_at": chunk.get("updated_at", now),
            }
            points.append(models.PointStruct(id=str(uuid4()), vector=vector, payload=payload))
        self.client.upsert(collection_name=self.collection, wait=True, points=points)
        return len(points)

    def search(self, vector: list[float], limit: int) -> list[models.ScoredPoint]:
        return self.client.search(collection_name=self.collection, query_vector=vector, limit=limit)

    def count_for_candidate(self, candidate_id: str) -> int:
        result = self.client.count(
            collection_name=self.collection,
            count_filter=models.Filter(
                must=[models.FieldCondition(key="candidate_id", match=models.MatchValue(value=candidate_id))]
            ),
        )
        return result.count
