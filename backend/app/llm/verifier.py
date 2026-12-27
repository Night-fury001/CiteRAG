"""Deterministic citation verifier.

The LLM only ever emits evidence_id (E1..En) + verbatim quote. This module
resolves the real coordinates (source, page, file path, line range) from
SQLite chunk metadata, validates quote grounding, narrows code line ranges
to the exact quoted lines, and drops fabricated evidence IDs.

Status rules:
- verified:   normalized quote is an exact substring of the chunk (1.0)
- partial:    token overlap ratio >= 0.70
- unverified: token overlap < 0.70
If evidence is insufficient, or no claim has a verified/partial citation,
a refusal response is returned.
"""
import re

from ..schemas import (ChatResponse, ChunkRecord, LLMAnswerPayload,
                       VerifiedCitation, VerifiedClaim)

PARTIAL_THRESHOLD = 0.70
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def quote_match(quote: str, chunk_content: str) -> tuple[str, float]:
    if _normalize(quote) and _normalize(quote) in _normalize(chunk_content):
        return "verified", 1.0
    quote_tokens = _tokens(quote)
    if not quote_tokens:
        return "unverified", 0.0
    chunk_token_set = set(_tokens(chunk_content))
    overlap = sum(1 for t in quote_tokens if t in chunk_token_set)
    ratio = overlap / len(quote_tokens)
    if ratio >= PARTIAL_THRESHOLD:
        return "partial", round(ratio, 3)
    return "unverified", round(ratio, 3)


def _narrow_code_line_range(chunk: ChunkRecord,
                            quote: str) -> tuple[int, int]:
    """Narrow chunk start_line..end_line to the exact lines matching quote."""
    assert chunk.start_line is not None and chunk.end_line is not None
    chunk_lines = chunk.content.splitlines()
    quote_lines = [ln.strip() for ln in quote.splitlines() if ln.strip()]
    if not quote_lines:
        return chunk.start_line, chunk.end_line
    stripped = [ln.strip() for ln in chunk_lines]
    # Exact consecutive sequence match first.
    for i in range(len(stripped) - len(quote_lines) + 1):
        if stripped[i:i + len(quote_lines)] == quote_lines:
            return (chunk.start_line + i,
                    chunk.start_line + i + len(quote_lines) - 1)
    # Otherwise span from first to last individually matching line.
    hits = [i for i, ln in enumerate(stripped) if ln in quote_lines]
    if hits:
        return chunk.start_line + hits[0], chunk.start_line + hits[-1]
    return chunk.start_line, chunk.end_line


def verify_and_build_response(
    payload: LLMAnswerPayload,
    evidence_map: dict[str, ChunkRecord],
    source_names: dict[str, str],
) -> ChatResponse:
    if not payload.sufficient_evidence:
        return ChatResponse(
            sufficient_evidence=False,
            refusal_reason=payload.refusal_reason
            or "The indexed sources do not contain enough evidence to answer.",
            claims=[],
            evidence_count=len(evidence_map),
        )

    verified_claims: list[VerifiedClaim] = []
    has_grounded = False
    for claim in payload.claims:
        citations: list[VerifiedCitation] = []
        for citation in claim.citations:
            chunk = evidence_map.get(citation.evidence_id)
            if chunk is None:
                continue  # fabricated evidence ID: drop it
            status, score = quote_match(citation.quote, chunk.content)
            if status in ("verified", "partial"):
                has_grounded = True
            start_line, end_line = chunk.start_line, chunk.end_line
            if chunk.kind in ("code", "note") and start_line is not None:
                start_line, end_line = _narrow_code_line_range(
                    chunk, citation.quote)
            citations.append(VerifiedCitation(
                evidence_id=citation.evidence_id,
                quote=citation.quote,
                status=status,
                match_score=score,
                source_id=chunk.source_id,
                source_name=source_names.get(chunk.source_id, chunk.source_id),
                kind=chunk.kind,
                page_number=chunk.page_number,
                file_path=chunk.file_path,
                start_line=start_line,
                end_line=end_line,
            ))
        if citations:
            verified_claims.append(VerifiedClaim(
                statement=claim.statement, citations=citations))

    if not has_grounded:
        return ChatResponse(
            sufficient_evidence=False,
            refusal_reason=(
                "No claim could be verified against the indexed sources, "
                "so CiteRAG refuses to answer rather than guess."
            ),
            claims=[],
            evidence_count=len(evidence_map),
        )
    return ChatResponse(
        sufficient_evidence=True,
        claims=verified_claims,
        evidence_count=len(evidence_map),
    )
