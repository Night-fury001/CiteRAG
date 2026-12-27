"""Hybrid retrieval: dense vectors plus BM25 keyword search.

The two rankings are fused with Reciprocal Rank Fusion (RRF), which
combines rank positions instead of raw scores, so semantic matches and
exact keyword matches both contribute to the final evidence list.
"""

RRF_K = 60
MIN_DENSE_SCORE = 0.38


def reciprocal_rank_fusion(dense_ranking, bm25_ranking, k=RRF_K):
    """Fuse two ranked lists of chunk ids into one RRF score per chunk."""
    fused = {}
    for ranking in (dense_ranking, bm25_ranking):
        for rank, chunk_id in enumerate(ranking, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return fused


def hybrid_retrieve(question, top_k, dense_search, bm25_search):
    """Fetch candidates from both retrievers and return the fused top-k.

    Each retriever returns max(top_k * 3, 24) candidates. A chunk is
    retained when its dense score is at least 0.38 or its BM25 score is
    greater than zero, which keeps exact identifier matches that dense
    embeddings sometimes miss.
    """
    candidate_limit = max(top_k * 3, 24)
    dense = dense_search(question, candidate_limit)
    bm25 = bm25_search(question, candidate_limit)
    fused = reciprocal_rank_fusion(
        [chunk_id for chunk_id, _ in dense],
        [chunk_id for chunk_id, _ in bm25],
    )
    dense_scores = dict(dense)
    bm25_scores = dict(bm25)
    retained = [
        chunk_id for chunk_id in fused
        if dense_scores.get(chunk_id, 0.0) >= MIN_DENSE_SCORE
        or bm25_scores.get(chunk_id, 0.0) > 0.0
    ]
    retained.sort(key=lambda chunk_id: fused[chunk_id], reverse=True)
    return retained[:top_k]
