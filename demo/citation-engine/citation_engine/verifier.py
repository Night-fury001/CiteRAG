"""Deterministic citation verification for the demo citation engine.

The language model never emits file paths, page numbers, or line numbers.
It only references evidence identifiers such as E1 and E2 together with a
verbatim quote. This module resolves the real coordinates from stored
chunk metadata and drops any fabricated evidence identifier.
"""
import re

PARTIAL_THRESHOLD = 0.70


def normalize(text):
    """Lowercase text and collapse whitespace for quote comparison."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def token_overlap_ratio(quote, chunk_content):
    """Fraction of quote tokens that appear inside the chunk."""
    quote_tokens = re.findall(r"[a-z0-9_]+", quote.lower())
    if not quote_tokens:
        return 0.0
    chunk_tokens = set(re.findall(r"[a-z0-9_]+", chunk_content.lower()))
    hits = sum(1 for token in quote_tokens if token in chunk_tokens)
    return hits / len(quote_tokens)


def verify_citation(citation, evidence_map):
    """Verify one citation and resolve its real source coordinates.

    Returns None when the evidence identifier was fabricated, so invented
    references are dropped instead of being shown to the user.
    """
    chunk = evidence_map.get(citation["evidence_id"])
    if chunk is None:
        return None  # fabricated evidence ID: drop it
    quote = citation["quote"]
    if normalize(quote) in normalize(chunk["content"]):
        status, score = "verified", 1.0
    else:
        score = token_overlap_ratio(quote, chunk["content"])
        status = "partial" if score >= PARTIAL_THRESHOLD else "unverified"
    return {
        "status": status,
        "match_score": score,
        "page_number": chunk.get("page_number"),
        "file_path": chunk.get("file_path"),
        "start_line": chunk.get("start_line"),
        "end_line": chunk.get("end_line"),
    }


def verify_answer(payload, evidence_map):
    """Verify every claim; refuse when no citation is grounded."""
    verified_claims = []
    for claim in payload["claims"]:
        citations = []
        for citation in claim["citations"]:
            result = verify_citation(citation, evidence_map)
            if result is not None:
                citations.append(result)
        if citations:
            verified_claims.append(
                {"statement": claim["statement"], "citations": citations})
    grounded = any(
        c["status"] in ("verified", "partial")
        for claim in verified_claims for c in claim["citations"]
    )
    if not grounded:
        return {"sufficient_evidence": False, "claims": []}
    return {"sufficient_evidence": True, "claims": verified_claims}
