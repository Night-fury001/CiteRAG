"""BM25 keyword index (rank-bm25 BM25Okapi) with code-aware tokenization.

code_aware_tokenize splits camelCase and snake_case identifiers while also
keeping the full token, so queries match both `verify_and_build_response`
and `verify build response`.
"""
import pickle
import re
from pathlib import Path

from ..schemas import ChunkRecord

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def code_aware_tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _WORD_RE.findall(text):
        lowered = raw.lower()
        tokens.append(lowered)
        for part in raw.split("_"):
            for piece in _CAMEL_RE.split(part):
                piece = piece.lower()
                if piece and piece != lowered:
                    tokens.append(piece)
    return tokens


class BM25Store:
    def __init__(self, index_path: Path):
        self._index_path = index_path
        self._chunk_ids: list[str] = []
        self._source_of: dict[str, str] = {}
        self._corpus: list[list[str]] = []
        self._bm25 = None
        self._load()

    # ------------------------------------------------------------------
    def _rebuild_model(self) -> None:
        if self._corpus:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi(self._corpus)
        else:
            self._bm25 = None

    def _save(self) -> None:
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._index_path, "wb") as f:
            pickle.dump({
                "chunk_ids": self._chunk_ids,
                "source_of": self._source_of,
                "corpus": self._corpus,
            }, f)

    def _load(self) -> None:
        if self._index_path.exists():
            try:
                with open(self._index_path, "rb") as f:
                    data = pickle.load(f)
                self._chunk_ids = data["chunk_ids"]
                self._source_of = data["source_of"]
                self._corpus = data["corpus"]
                self._rebuild_model()
            except Exception:
                self._chunk_ids, self._source_of, self._corpus = [], {}, []

    # ------------------------------------------------------------------
    def add_chunks(self, chunks: list[ChunkRecord]) -> None:
        for c in chunks:
            self._chunk_ids.append(c.chunk_id)
            self._source_of[c.chunk_id] = c.source_id
            self._corpus.append(code_aware_tokenize(c.content))
        self._rebuild_model()
        self._save()

    def remove_source(self, source_id: str) -> None:
        keep = [i for i, cid in enumerate(self._chunk_ids)
                if self._source_of.get(cid) != source_id]
        self._chunk_ids = [self._chunk_ids[i] for i in keep]
        self._corpus = [self._corpus[i] for i in keep]
        self._source_of = {cid: s for cid, s in self._source_of.items()
                           if s != source_id}
        self._rebuild_model()
        self._save()

    def search(self, query: str, limit: int,
               source_ids: list[str] | None) -> list[tuple[str, float]]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(code_aware_tokenize(query))
        ranked = sorted(
            ((self._chunk_ids[i], float(scores[i]))
             for i in range(len(self._chunk_ids))
             if not source_ids
             or self._source_of.get(self._chunk_ids[i]) in source_ids),
            key=lambda x: x[1], reverse=True,
        )
        return ranked[:limit]
