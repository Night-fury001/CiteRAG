"""Embeddings.

Primary: BAAI/bge-small-en-v1.5 via sentence-transformers (L2-normalized;
the BGE query prefix is applied ONLY to queries, never to documents).

Fallback (when sentence-transformers / the model is unavailable, e.g. an
offline VM): a deterministic local hashing embedder over word tokens and
character trigrams. It needs no downloads and keeps the full pipeline
runnable; dense scores from it are calibrated in hybrid.py. The active
backend is reported by GET /api/health.
"""
import hashlib
import math
import re

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BGEEmbedder:
    name = "BAAI/bge-small-en-v1.5"
    dim = 384
    score_scale = 1.0

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self.name = model_name
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(texts, normalize_embeddings=True)
        return [list(map(float, v)) for v in vecs]

    def embed_query(self, text: str) -> list[float]:
        vec = self._model.encode([BGE_QUERY_PREFIX + text],
                                 normalize_embeddings=True)[0]
        return list(map(float, vec))


class HashingEmbedder:
    """Deterministic offline fallback embedder (no downloads)."""

    name = "hashing-fallback (BGE unavailable)"
    dim = 384
    # Hashing cosine scores run lower than BGE cosine scores; hybrid.py
    # multiplies by this factor (capped at 1.0) before applying the
    # min_dense_score threshold, so threshold logic stays identical.
    score_scale = 1.9

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _tokens(text)
        features: list[tuple[str, float]] = [(t, 1.0) for t in tokens]
        for t in tokens:
            padded = f"#{t}#"
            for i in range(len(padded) - 2):
                features.append((padded[i:i + 3], 0.35))
        for feat, weight in features:
            h = int(hashlib.md5(feat.encode()).hexdigest(), 16)
            vec[h % self.dim] += weight if (h >> 8) % 2 == 0 else -weight
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def make_embedder(model_name: str):
    try:
        return BGEEmbedder(model_name)
    except Exception:
        return HashingEmbedder()
