# Citation Engine (demo codebase)

A small Python package used as demo data for CiteRAG. It contains the
three core ideas of the system in miniature:

- `citation_engine/chunker.py` — structure-aware chunking that keeps PDF
  chunks inside a single page and records exact code line ranges.
- `citation_engine/retriever.py` — hybrid dense + BM25 retrieval fused
  with Reciprocal Rank Fusion.
- `citation_engine/verifier.py` — deterministic citation verification
  that resolves real page and line coordinates from stored metadata and
  drops fabricated evidence identifiers.
