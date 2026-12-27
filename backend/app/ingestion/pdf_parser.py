"""Page-isolated PDF text extraction with PyMuPDF.

Invariant: a chunk never crosses a page boundary. Chunks are 1,200 chars
with 200-char overlap, split strictly within one page; page_number is
1-indexed. Image-only PDFs (no text layer) raise ValueError -> HTTP 422.
"""
import uuid
from pathlib import Path

import fitz  # PyMuPDF

from ..schemas import ChunkRecord

CHUNK_CHARS = 1200
OVERLAP_CHARS = 200


def parse_pdf(path: Path, source_id: str) -> list[ChunkRecord]:
    doc = fitz.open(str(path))
    chunks: list[ChunkRecord] = []
    total_chars = 0
    for page_index, page in enumerate(doc):
        text = page.get_text("text").strip()
        total_chars += len(text)
        if not text:
            continue
        page_number = page_index + 1  # 1-indexed
        start = 0
        while start < len(text):
            piece = text[start:start + CHUNK_CHARS].strip()
            if piece:
                chunks.append(ChunkRecord(
                    chunk_id=uuid.uuid4().hex,
                    source_id=source_id,
                    kind="pdf",
                    content=piece,
                    page_number=page_number,
                ))
            if start + CHUNK_CHARS >= len(text):
                break
            start += CHUNK_CHARS - OVERLAP_CHARS
    doc.close()
    if total_chars == 0 or not chunks:
        raise ValueError(
            "PDF has no extractable text layer (image-only PDF). "
            "OCR is not supported; please upload a text-based PDF."
        )
    return chunks
