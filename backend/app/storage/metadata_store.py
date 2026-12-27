"""SQLite persistence for sources and chunks.

SQLite is the authoritative store of chunk coordinates (page numbers and
line ranges). The verifier resolves every citation from here.
"""
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from ..schemas import ChunkRecord, SourceSummary


class MetadataStore:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS sources (
                    source_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL REFERENCES sources(source_id)
                        ON DELETE CASCADE,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL,
                    page_number INTEGER,
                    file_path TEXT,
                    start_line INTEGER,
                    end_line INTEGER
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_source
                    ON chunks(source_id);
                """
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    def add_source(self, source_id: str, name: str, kind: str,
                   chunks: list[ChunkRecord]) -> SourceSummary:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                "INSERT INTO sources VALUES (?, ?, ?, ?)",
                (source_id, name, kind, created_at),
            )
            self._conn.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (c.chunk_id, c.source_id, c.kind, c.content, c.page_number,
                     c.file_path, c.start_line, c.end_line)
                    for c in chunks
                ],
            )
            self._conn.commit()
        return SourceSummary(source_id=source_id, name=name, kind=kind,
                             chunk_count=len(chunks), created_at=created_at)

    def list_sources(self) -> list[SourceSummary]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.*, COUNT(c.chunk_id) AS n FROM sources s
                LEFT JOIN chunks c ON c.source_id = s.source_id
                GROUP BY s.source_id ORDER BY s.created_at
                """
            ).fetchall()
        return [
            SourceSummary(source_id=r["source_id"], name=r["name"],
                          kind=r["kind"], chunk_count=r["n"],
                          created_at=r["created_at"])
            for r in rows
        ]

    def get_source(self, source_id: str) -> SourceSummary | None:
        for s in self.list_sources():
            if s.source_id == source_id:
                return s
        return None

    def delete_source(self, source_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM sources WHERE source_id = ?", (source_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" * len(chunk_ids))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})",
                chunk_ids,
            ).fetchall()
        return {r["chunk_id"]: self._row_to_chunk(r) for r in rows}

    def all_chunks(self, source_ids: list[str] | None = None) -> list[ChunkRecord]:
        with self._lock:
            if source_ids:
                placeholders = ",".join("?" * len(source_ids))
                rows = self._conn.execute(
                    f"SELECT * FROM chunks WHERE source_id IN ({placeholders})",
                    source_ids,
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM chunks").fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def chunk_count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    @staticmethod
    def _row_to_chunk(r: sqlite3.Row) -> ChunkRecord:
        return ChunkRecord(
            chunk_id=r["chunk_id"], source_id=r["source_id"], kind=r["kind"],
            content=r["content"], page_number=r["page_number"],
            file_path=r["file_path"], start_line=r["start_line"],
            end_line=r["end_line"],
        )
