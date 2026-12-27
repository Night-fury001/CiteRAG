"""Create demo data: a 3-page technical PDF and a code ZIP."""
import zipfile
from pathlib import Path

import fitz

DEMO_DIR = Path(__file__).resolve().parent
PAGE_W, PAGE_H = 595, 842
MARGIN = 56

PAGES = [
    ("CiteRAG: Hybrid PDF and Codebase Q&A\nwith Exact Citations",
     "Technical Overview",
     [
         ("1. The citation hallucination problem",
          "Retrieval-Augmented Generation systems answer questions from a "
          "user's own documents, but the language model frequently invents "
          "the very references that are meant to make an answer trustworthy. "
          "File names, page numbers, and line numbers in generated answers "
          "often point to locations that do not exist. For students, "
          "researchers, and engineers, a confident answer with a fabricated "
          "citation is worse than no answer at all, because it cannot be "
          "checked quickly."),
         ("2. The core architectural invariant",
          "CiteRAG prevents the LLM from inventing page numbers and line "
          "numbers by removing coordinates from the model's output entirely. "
          "The model never generates file paths, page numbers, or line "
          "numbers. Instead, retrieved chunks are labelled E1 to En, and the "
          "model may only reference those evidence identifiers together with "
          "a verbatim quote. A deterministic verifier then resolves the real "
          "page or line coordinates from stored metadata."),
     ]),
    ("Ingestion and Hybrid Retrieval",
     "How evidence is indexed and found",
     [
         ("3. Structure-aware ingestion",
          "Documents are chunked strictly within structural boundaries. PDF "
          "chunks contain at most 1,200 characters with 200 characters of "
          "overlap and never cross a page boundary, so each chunk carries "
          "exactly one 1-indexed page number. Code files are split into "
          "60-line windows with 12 lines of overlap, and every chunk stores "
          "its file path with 1-indexed inclusive start and end lines in "
          "SQLite, the authoritative metadata store."),
         ("4. Hybrid retrieval with Reciprocal Rank Fusion",
          "At query time, CiteRAG combines dense semantic search over BGE "
          "embeddings in a local Qdrant index with BM25 keyword search. The "
          "two rankings are fused using Reciprocal Rank Fusion with k equal "
          "to 60, which rewards chunks that both retrievers rank highly. "
          "Hybrid retrieval matters for code, where an exact identifier "
          "match from BM25 often beats a purely semantic match."),
     ]),
    ("Grounded Generation and Verification",
     "Why every citation can be trusted",
     [
         ("5. Structured generation",
          "The generator receives the question and the numbered evidence "
          "chunks and must return strict JSON. Each claim contains a "
          "statement and citations with an evidence_id and a verbatim quote "
          "copied from that chunk. Because the schema has no field for a "
          "file path, page number, or line number, fabricated coordinates "
          "are impossible by construction rather than by prompting."),
         ("6. Deterministic verification",
          "The verifier checks every quote against its chunk. A quote that "
          "appears verbatim is marked verified, a quote with at least 70 "
          "percent token overlap is marked partial, and anything weaker is "
          "marked unverified. Fabricated evidence identifiers are dropped, "
          "code citations are narrowed to the exact quoted lines, and if no "
          "claim can be grounded the system refuses to answer instead of "
          "guessing."),
     ]),
]


def wrap(text, font, size, width):
    words, lines, current = text.split(), [], ""
    for word in words:
        trial = f"{current} {word}".strip()
        if fitz.get_text_length(trial, fontname=font, fontsize=size) <= width:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def build_pdf(path: Path) -> None:
    doc = fitz.open()
    for page_no, (title, subtitle, sections) in enumerate(PAGES, start=1):
        page = doc.new_page(width=PAGE_W, height=PAGE_H)
        # Header band
        page.draw_rect(fitz.Rect(0, 0, PAGE_W, 118),
                       color=(0.09, 0.07, 0.30), fill=(0.09, 0.07, 0.30))
        page.draw_rect(fitz.Rect(0, 118, PAGE_W, 122),
                       color=(0.39, 0.40, 0.95), fill=(0.39, 0.40, 0.95))
        y = 42
        for line in title.split("\n"):
            page.insert_text((MARGIN, y), line, fontname="hebo",
                             fontsize=19, color=(1, 1, 1))
            y += 25
        page.insert_text((MARGIN, y + 2), subtitle, fontname="heit",
                         fontsize=11.5, color=(0.78, 0.80, 1.0))
        y = 168
        for heading, body in sections:
            page.insert_text((MARGIN, y), heading, fontname="hebo",
                             fontsize=13.5, color=(0.12, 0.10, 0.45))
            y += 24
            for line in wrap(body, "tiro", 11.5, PAGE_W - 2 * MARGIN):
                page.insert_text((MARGIN, y), line, fontname="tiro",
                                 fontsize=11.5, color=(0.13, 0.16, 0.25))
                y += 17.5
            y += 26
        page.insert_text((MARGIN, PAGE_H - 40),
                         "CiteRAG Technical Overview", fontname="heit",
                         fontsize=9.5, color=(0.45, 0.50, 0.65))
        page.insert_text((PAGE_W - MARGIN - 52, PAGE_H - 40),
                         f"Page {page_no} of 3", fontname="heit",
                         fontsize=9.5, color=(0.45, 0.50, 0.65))
    doc.save(str(path))
    doc.close()


def build_zip(path: Path) -> None:
    root = DEMO_DIR / "citation-engine"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in sorted(root.rglob("*")):
            if file.is_file():
                zf.write(file, file.relative_to(DEMO_DIR))


if __name__ == "__main__":
    build_pdf(DEMO_DIR / "citerag-technical-overview.pdf")
    build_zip(DEMO_DIR / "citation-engine.zip")
    print("demo PDF and ZIP written")
