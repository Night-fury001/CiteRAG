"""All API and LLM Pydantic models.

Core invariant: the LLM payload (LLMAnswerPayload) contains only
evidence_id references (E1..En) and verbatim quotes. It has no field for a
file path, page number, or line number, so the model cannot fabricate
coordinates. Coordinates appear only in the verified API response, resolved
by the deterministic verifier from SQLite metadata.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------
# Ingestion / storage records
# --------------------------------------------------------------------------
class ChunkRecord(BaseModel):
    chunk_id: str
    source_id: str
    kind: Literal["pdf", "code", "note"]
    content: str
    # PDF chunks: 1-indexed page the chunk was taken from (single page only).
    page_number: Optional[int] = None
    # Code/note chunks: relative file path + 1-indexed inclusive line range.
    file_path: Optional[str] = None
    start_line: Optional[int] = None
    end_line: Optional[int] = None


class SourceSummary(BaseModel):
    source_id: str
    name: str
    kind: Literal["pdf", "code", "note"]
    chunk_count: int
    created_at: str


class GitHubIngestRequest(BaseModel):
    repo_url: str
    branch: Optional[str] = None


class SourceFile(BaseModel):
    path: str
    language: str
    total_lines: int


class SourceFileContent(BaseModel):
    path: str
    language: str
    total_lines: int
    lines: list[str]


# --------------------------------------------------------------------------
# Chat
# --------------------------------------------------------------------------
class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str
    selected_source_ids: list[str] = Field(default_factory=list)
    history: list[ChatMessage] = Field(default_factory=list)
    top_k: int = 6


class LLMCitation(BaseModel):
    evidence_id: str  # "E1".."En" only -- never a path/page/line
    quote: str        # verbatim quote from that evidence chunk


class LLMClaim(BaseModel):
    statement: str
    citations: list[LLMCitation] = Field(default_factory=list)


class LLMAnswerPayload(BaseModel):
    sufficient_evidence: bool
    refusal_reason: Optional[str] = None
    claims: list[LLMClaim] = Field(default_factory=list)


class VerifiedCitation(BaseModel):
    evidence_id: str
    quote: str
    status: Literal["verified", "partial", "unverified"]
    match_score: float
    # Coordinates below are resolved by the verifier from SQLite, never
    # supplied by the LLM.
    source_id: str
    source_name: str
    kind: Literal["pdf", "code", "note"]
    page_number: Optional[int] = None
    file_path: Optional[str] = None
    start_line: Optional[int] = None
    end_line: Optional[int] = None


class VerifiedClaim(BaseModel):
    statement: str
    citations: list[VerifiedCitation] = Field(default_factory=list)


class ChatResponse(BaseModel):
    sufficient_evidence: bool
    refusal_reason: Optional[str] = None
    claims: list[VerifiedClaim] = Field(default_factory=list)
    evidence_count: int = 0


class HealthResponse(BaseModel):
    status: str
    llm_provider: str
    embedding_model: str
    indexed_chunks: int
