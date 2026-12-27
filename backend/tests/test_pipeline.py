"""Pipeline tests: PDF page isolation, Zip-Slip, line ranges, BM25/RRF,
verifier fabricated-ID drop and line narrowing."""
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fitz
import pytest

from app.ingestion.code_parser import chunk_lines, extract_zip_safely
from app.ingestion.pdf_parser import parse_pdf
from app.llm.verifier import quote_match, verify_and_build_response
from app.retrieval.bm25_store import code_aware_tokenize
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.schemas import ChunkRecord, LLMAnswerPayload, LLMClaim, LLMCitation


def _make_pdf(path: Path, pages: list[str]) -> None:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 550, 800), text, fontsize=11)
    doc.save(str(path))
    doc.close()


def test_pdf_chunks_never_cross_pages(tmp_path):
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, ["Alpha page one content. " * 80,
                    "Beta page two content. " * 80])
    chunks = parse_pdf(pdf, "src1")
    assert chunks
    for chunk in chunks:
        assert chunk.page_number in (1, 2)
        if chunk.page_number == 1:
            assert "Beta" not in chunk.content
        else:
            assert "Alpha" not in chunk.content


def test_image_only_pdf_rejected(tmp_path):
    pdf = tmp_path / "blank.pdf"
    _make_pdf(pdf, [""])
    with pytest.raises(ValueError):
        parse_pdf(pdf, "src1")


def test_zip_slip_entries_skipped(tmp_path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escape.py", "print('evil')")
        zf.writestr("safe/module.py", "print('safe')")
    dest = tmp_path / "out"
    extracted = extract_zip_safely(archive, dest)
    assert not (tmp_path / "escape.py").exists()
    assert (dest / "safe" / "module.py").exists()
    assert len(extracted) == 1


def test_code_chunk_line_ranges_one_indexed():
    lines = [f"line {i}" for i in range(1, 131)]
    chunks = chunk_lines(lines)
    assert chunks[0][0] == 1 and chunks[0][1] == 60
    assert chunks[1][0] == 49  # 60-line window, 12-line overlap
    assert chunks[-1][1] == 130


def test_code_aware_tokenize_splits_identifiers():
    tokens = code_aware_tokenize("verifyAndBuild_response")
    assert "verifyandbuild_response" in tokens
    assert "verify" in tokens and "build" in tokens and "response" in tokens


def test_rrf_fusion_ranks_shared_document_first():
    fused = reciprocal_rank_fusion(
        [("a", 0.9), ("b", 0.8)], [("b", 5.0), ("c", 4.0)], k=60)
    assert max(fused, key=fused.get) == "b"


def test_quote_match_statuses():
    content = "The verifier resolves real coordinates from SQLite metadata."
    assert quote_match("resolves real coordinates", content) == ("verified", 1.0)
    status, score = quote_match(
        "verifier resolves coordinates from the SQLite store", content)
    assert status == "partial" and score >= 0.70
    status, _ = quote_match("completely unrelated words here", content)
    assert status == "unverified"


def _code_chunk() -> ChunkRecord:
    return ChunkRecord(
        chunk_id="c1", source_id="s1", kind="code",
        content="def alpha():\n    return 1\n\ndef beta():\n    return 2",
        file_path="mod.py", start_line=10, end_line=14,
    )


def test_verifier_drops_fabricated_ids_and_narrows_lines():
    payload = LLMAnswerPayload(
        sufficient_evidence=True,
        claims=[LLMClaim(
            statement="beta returns 2",
            citations=[
                LLMCitation(evidence_id="E99", quote="fabricated"),
                LLMCitation(evidence_id="E1",
                            quote="def beta():\n    return 2"),
            ],
        )],
    )
    response = verify_and_build_response(
        payload, {"E1": _code_chunk()}, {"s1": "demo.zip"})
    assert response.sufficient_evidence
    citations = response.claims[0].citations
    assert len(citations) == 1  # E99 dropped
    assert citations[0].status == "verified"
    assert citations[0].file_path == "mod.py"
    assert (citations[0].start_line, citations[0].end_line) == (13, 14)


def test_verifier_refuses_when_nothing_grounded():
    payload = LLMAnswerPayload(
        sufficient_evidence=True,
        claims=[LLMClaim(
            statement="unsupported",
            citations=[LLMCitation(evidence_id="E1",
                                   quote="words that do not appear anywhere")],
        )],
    )
    response = verify_and_build_response(
        payload, {"E1": _code_chunk()}, {"s1": "demo.zip"})
    assert not response.sufficient_evidence
    assert response.claims == []
