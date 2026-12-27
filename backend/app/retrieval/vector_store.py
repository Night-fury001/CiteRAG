"""Vector store.

Primary: local persistent Qdrant (qdrant-client, on-disk under
storage/qdrant) using client.query_points() with a MatchAny source_id
filter. Fallback: in-memory cosine store with the same interface, used if
qdrant-client is unavailable.
"""
import math
import uuid
from pathlib import Path

from ..schemas import ChunkRecord

COLLECTION = "citerag_chunks"


class QdrantVectorStore:
    backend = "qdrant-local"

    def __init__(self, path: Path, dim: int):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        path.mkdir(parents=True, exist_ok=True)
        self._client = QdrantClient(path=str(path))
        self._dim = dim
        if not self._client.collection_exists(COLLECTION):
            self._client.create_collection(
                COLLECTION,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def upsert(self, chunks: list[ChunkRecord],
               vectors: list[list[float]]) -> None:
        from qdrant_client.models import PointStruct

        points = [
            PointStruct(
                id=str(uuid.UUID(c.chunk_id)),
                vector=v,
                payload={"chunk_id": c.chunk_id, "source_id": c.source_id},
            )
            for c, v in zip(chunks, vectors)
        ]
        if points:
            self._client.upsert(COLLECTION, points=points)

    def search(self, vector: list[float], limit: int,
               source_ids: list[str] | None) -> list[tuple[str, float]]:
        from qdrant_client.models import FieldCondition, Filter, MatchAny

        query_filter = None
        if source_ids:
            query_filter = Filter(must=[FieldCondition(
                key="source_id", match=MatchAny(any=source_ids))])
        result = self._client.query_points(
            COLLECTION, query=vector, limit=limit,
            query_filter=query_filter, with_payload=True,
        )
        return [(p.payload["chunk_id"], float(p.score)) for p in result.points]

    def delete_source(self, source_id: str) -> None:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        self._client.delete(
            COLLECTION,
            points_selector=Filter(must=[FieldCondition(
                key="source_id", match=MatchValue(value=source_id))]),
        )


class InMemoryVectorStore:
    backend = "in-memory-cosine (qdrant unavailable)"

    def __init__(self, dim: int):
        self._dim = dim
        self._vectors: dict[str, tuple[str, list[float]]] = {}

    def upsert(self, chunks, vectors):
        for c, v in zip(chunks, vectors):
            self._vectors[c.chunk_id] = (c.source_id, v)

    def search(self, vector, limit, source_ids):
        scored = []
        for chunk_id, (source_id, vec) in self._vectors.items():
            if source_ids and source_id not in source_ids:
                continue
            dot = sum(a * b for a, b in zip(vector, vec))
            norm = (math.sqrt(sum(a * a for a in vector)) *
                    math.sqrt(sum(b * b for b in vec))) or 1.0
            scored.append((chunk_id, dot / norm))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    def delete_source(self, source_id):
        self._vectors = {k: v for k, v in self._vectors.items()
                         if v[0] != source_id}


def make_vector_store(path: Path, dim: int):
    try:
        return QdrantVectorStore(path, dim)
    except Exception:
        return InMemoryVectorStore(dim)
