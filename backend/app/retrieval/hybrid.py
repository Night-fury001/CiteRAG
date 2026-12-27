"""Hybrid retrieval: dense (Qdrant) + BM25, fused with Reciprocal Rank
Fusion:  RRF(d) = 1/(k + rank_dense(d)) + 1/(k + rank_bm25(d)), k = 60.

Fetches max(top_k * 3, 24) candidates from each retriever, scoped by
selected_source_ids when non-empty. Retains chunks where
dense_score >= 0.38 OR bm25_score > 0.
"""
from dataclasses import dataclass

from ..config import Settings
from ..schemas import ChunkRecord
from ..storage.metadata_store import MetadataStore
from .bm25_store import BM25Store


@dataclass
class RetrievedChunk:
    chunk: ChunkRecord
    dense_score: float
    bm25_score: float
    rrf_score: float


def reciprocal_rank_fusion(
    dense: list[tuple[str, float]],
    bm25: list[tuple[str, float]],
    k: int = 60,
) -> dict[str, float]:
    fused: dict[str, float] = {}
    for ranking in (dense, bm25):
        for rank, (chunk_id, _score) in enumerate(ranking, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return fused


class HybridRetriever:
    def __init__(self, settings: Settings, store: MetadataStore,
                 embedder, vector_store, bm25_store: BM25Store):
        self._settings = settings
        self._store = store
        self._embedder = embedder
        self._vectors = vector_store
        self._bm25 = bm25_store

    # Index maintenance: SQLite, Qdrant and BM25 stay synchronized.
    def index_chunks(self, chunks: list[ChunkRecord]) -> None:
        if not chunks:
            return
        vectors = self._embedder.embed_documents([c.content for c in chunks])
        self._vectors.upsert(chunks, vectors)
        self._bm25.add_chunks(chunks)

    def delete_source(self, source_id: str) -> None:
        self._vectors.delete_source(source_id)
        self._bm25.remove_source(source_id)

    # ------------------------------------------------------------------
    def retrieve(self, question: str, top_k: int,
                 source_ids: list[str] | None) -> list[RetrievedChunk]:
        candidate_limit = max(top_k * 3, 24)
        scope = source_ids or None

        query_vector = self._embedder.embed_query(question)
        dense_raw = self._vectors.search(query_vector, candidate_limit, scope)
        # Calibrate fallback-embedder scores; BGE uses scale 1.0.
        scale = getattr(self._embedder, "score_scale", 1.0)
        dense = [(cid, min(1.0, score * scale)) for cid, score in dense_raw]
        bm25 = self._bm25.search(question, candidate_limit, scope)

        fused = reciprocal_rank_fusion(dense, bm25, k=self._settings.rrf_k)
        dense_scores = dict(dense)
        bm25_scores = dict(bm25)

        retained = [
            cid for cid in fused
            if dense_scores.get(cid, 0.0) >= self._settings.min_dense_score
            or bm25_scores.get(cid, 0.0) > 0.0
        ]
        retained.sort(key=lambda cid: fused[cid], reverse=True)
        retained = retained[:top_k]

        chunks = self._store.get_chunks(retained)
        return [
            RetrievedChunk(
                chunk=chunks[cid],
                dense_score=dense_scores.get(cid, 0.0),
                bm25_score=bm25_scores.get(cid, 0.0),
                rrf_score=fused[cid],
            )
            for cid in retained if cid in chunks
        ]
