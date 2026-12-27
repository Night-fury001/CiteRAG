"""Application configuration.

Settings are read from environment variables / backend/.env. Storage lives
under ./storage by default: uploaded files, the Qdrant local database,
metadata.db (SQLite) and bm25_index.pkl.
"""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    # LLM_PROVIDER: "ollama" | "gemini" | "extractive" (offline fallback).
    # If ollama/gemini is selected but unreachable/unconfigured, the generator
    # falls back to the grounded extractive generator automatically.
    llm_provider: str = "extractive"
    ollama_model: str = "qwen2.5:7b"
    ollama_base_url: str = "http://127.0.0.1:11434"
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_api_key: str = ""

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    rrf_k: int = 60
    min_dense_score: float = 0.38
    max_upload_mb: int = 50

    storage_dir: Path = BACKEND_DIR / "storage"

    @property
    def files_dir(self) -> Path:
        return self.storage_dir / "files"

    @property
    def qdrant_dir(self) -> Path:
        return self.storage_dir / "qdrant"

    @property
    def metadata_db(self) -> Path:
        return self.storage_dir / "metadata.db"

    @property
    def bm25_index(self) -> Path:
        return self.storage_dir / "bm25_index.pkl"

    def ensure_dirs(self) -> None:
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self.qdrant_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
