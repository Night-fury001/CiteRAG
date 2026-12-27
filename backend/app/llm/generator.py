"""Grounded answer generation.

Providers:
- "ollama": local Ollama (qwen2.5:7b), temperature 0.0, structured JSON.
- "gemini": Google Gemini via google-genai, structured JSON.
- "extractive": offline grounded fallback. It selects the most relevant
  verbatim sentences / code lines from the retrieved evidence and emits the
  exact same strict LLMAnswerPayload schema, so the verifier path is
  genuinely exercised with no model server or API key.

Whichever provider runs, the output schema has no field for file paths,
page numbers, or line numbers: only evidence_id (E1..En) + verbatim quote.
"""
import json
import re

from ..config import Settings
from ..retrieval.bm25_store import code_aware_tokenize
from ..retrieval.hybrid import RetrievedChunk
from ..schemas import LLMAnswerPayload, LLMClaim, LLMCitation

SYSTEM_PROMPT = """You are CiteRAG, a grounded question-answering system.
Answer ONLY from the numbered evidence chunks (E1..En) provided.
Rules:
- Never invent file paths, page numbers, or line numbers. You do not know them.
- Every claim must cite evidence by evidence_id and include a verbatim quote
  copied exactly from that evidence chunk.
- If the evidence does not answer the question, set sufficient_evidence=false
  and explain briefly in refusal_reason.
Return strict JSON matching the requested schema."""


def _evidence_block(evidence: list[RetrievedChunk]) -> str:
    parts = []
    for i, item in enumerate(evidence, start=1):
        parts.append(f"[E{i}]\n{item.chunk.content}")
    return "\n\n".join(parts)


class GroundedGenerator:
    def __init__(self, settings: Settings):
        self._settings = settings
        self.provider = settings.llm_provider

    def generate(self, question: str, evidence: list[RetrievedChunk],
                 history: list | None = None) -> LLMAnswerPayload:
        if not evidence:
            return LLMAnswerPayload(
                sufficient_evidence=False,
                refusal_reason="No relevant evidence was retrieved from the "
                               "selected sources.",
                claims=[],
            )
        provider = self._settings.llm_provider.lower()
        try:
            if provider == "ollama":
                return self._generate_ollama(question, evidence)
            if provider == "gemini" and self._settings.gemini_api_key:
                return self._generate_gemini(question, evidence)
        except Exception:
            pass  # fall through to the grounded extractive fallback
        return self._generate_extractive(question, evidence)

    # ------------------------------------------------------------------
    def _generate_ollama(self, question, evidence) -> LLMAnswerPayload:
        import httpx

        schema = LLMAnswerPayload.model_json_schema()
        response = httpx.post(
            f"{self._settings.ollama_base_url}/api/chat",
            json={
                "model": self._settings.ollama_model,
                "stream": False,
                "format": schema,
                "options": {"temperature": 0.0},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content":
                        f"Evidence:\n{_evidence_block(evidence)}\n\n"
                        f"Question: {question}"},
                ],
            },
            timeout=180,
        )
        response.raise_for_status()
        content = response.json()["message"]["content"]
        return LLMAnswerPayload.model_validate_json(content)

    def _generate_gemini(self, question, evidence) -> LLMAnswerPayload:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self._settings.gemini_api_key)
        response = client.models.generate_content(
            model=self._settings.gemini_model,
            contents=(f"Evidence:\n{_evidence_block(evidence)}\n\n"
                      f"Question: {question}"),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=LLMAnswerPayload,
            ),
        )
        return LLMAnswerPayload.model_validate_json(response.text)

    # ------------------------------------------------------------------
    # Grounded extractive fallback
    # ------------------------------------------------------------------
    _STOPWORDS = {
        "the", "a", "an", "is", "are", "was", "were", "what", "which",
        "how", "does", "do", "did", "in", "on", "of", "to", "for", "and",
        "or", "with", "by", "from", "that", "this", "it", "its", "be",
        "can", "could", "please", "tell", "me", "about",
    }

    def _generate_extractive(self, question, evidence) -> LLMAnswerPayload:
        query_tokens = set(code_aware_tokenize(question)) - self._STOPWORDS
        candidates = []  # (score, evidence_index, statement, quote, kind)
        for idx, item in enumerate(evidence, start=1):
            chunk = item.chunk
            if chunk.kind == "pdf":
                for statement, quote in self._best_sentences(
                        chunk.content, query_tokens):
                    score = self._overlap(query_tokens, quote)
                    candidates.append((score, idx, statement, quote, "pdf"))
            else:
                picked = self._best_code_block(chunk.content, query_tokens)
                if picked:
                    statement, quote = picked
                    score = self._overlap(query_tokens, quote)
                    if statement.startswith("The implementation defines"):
                        score += 0.12  # prefer citable definitions
                    if (chunk.file_path or "").lower().endswith("readme.md"):
                        score *= 0.5  # prefer real code over README prose
                    candidates.append((score, idx, statement, quote, "code"))

        # Require meaningful content-word overlap, else refuse.
        candidates = [c for c in candidates if c[0] >= 0.12]
        if not candidates:
            return LLMAnswerPayload(
                sufficient_evidence=False,
                refusal_reason="The retrieved evidence does not contain "
                               "information that answers this question.",
                claims=[],
            )
        candidates.sort(key=lambda c: c[0], reverse=True)

        # Up to 3 claims, at most one per evidence chunk: best PDF claim,
        # best code claim, then the next best overall.
        chosen, used = [], set()
        for kind in ("pdf", "code"):
            for cand in candidates:
                if cand[4] == kind and cand[1] not in used:
                    chosen.append(cand)
                    used.add(cand[1])
                    break
        for cand in candidates:
            if len(chosen) == 3:
                break
            if cand[1] not in used:
                chosen.append(cand)
                used.add(cand[1])
        chosen.sort(key=lambda c: (c[4] != "pdf", -c[0]))

        return LLMAnswerPayload(
            sufficient_evidence=True,
            claims=[
                LLMClaim(
                    statement=statement,
                    citations=[LLMCitation(evidence_id=f"E{idx}", quote=quote)],
                )
                for _score, idx, statement, quote, _kind in chosen
            ],
        )

    @staticmethod
    def _overlap(query_tokens: set[str], text: str) -> float:
        def stem(token: str) -> str:
            return token[:-1] if len(token) > 3 and token.endswith("s") else token

        tokens = {stem(t) for t in code_aware_tokenize(text)}
        query = {stem(t) for t in query_tokens}
        return len(query & tokens) / max(len(query), 1)

    @staticmethod
    def _best_sentences(content: str, query_tokens: set[str]):
        # Sentence spans keep the quote a verbatim substring of the chunk.
        spans = [m.group(0).strip()
                 for m in re.finditer(r"[^.!?\n][^.!?]*[.!?]", content)]
        scored = []
        for sentence in spans:
            if len(sentence) < 40:
                continue
            score = GroundedGenerator._overlap(query_tokens, sentence)
            if score > 0:
                scored.append((score, sentence))
        scored.sort(key=lambda x: x[0], reverse=True)
        # Statement is whitespace-normalized for display; quote stays verbatim.
        return [(re.sub(r"\s+", " ", s), s) for _score, s in scored[:1]]

    @staticmethod
    def _best_code_block(content: str, query_tokens: set[str]):
        lines = content.splitlines()
        best_i, best_score = -1, 0.0
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            score = GroundedGenerator._overlap(query_tokens, line)
            # Prefer definition lines for readable citations.
            if re.match(r"\s*(def|class)\s+", line):
                score += 0.15
            if score > best_score:
                best_i, best_score = i, score
        if best_i < 0 or best_score == 0:
            return None
        block = lines[best_i:best_i + 4]
        while block and not block[-1].strip():
            block.pop()
        quote = "\n".join(block)
        match = re.match(r"\s*(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", block[0])
        if match:
            kind_word = "function" if match.group(1) == "def" else "class"
            statement = (f"The implementation defines the {kind_word} "
                         f"`{match.group(2)}` to handle this part of the "
                         f"pipeline.")
        else:
            statement = ("The implementation handles this in code as shown "
                         "in the cited lines.")
        return statement, quote
