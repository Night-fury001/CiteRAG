"""Code / notes ingestion.

- Zip-Slip-safe ZIP extraction (entries escaping the target dir are skipped).
- Shallow git clone for public GitHub repositories.
- Skips binaries (NUL-byte check), files > 1.5 MB, and ignored folders.
- Chunks are 60 lines with 12-line overlap; start_line/end_line are
  1-indexed inclusive.
"""
import subprocess
import uuid
import zipfile
from pathlib import Path

from ..schemas import ChunkRecord

CHUNK_LINES = 60
OVERLAP_LINES = 12
MAX_FILE_BYTES = int(1.5 * 1024 * 1024)

IGNORED_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build",
    ".next", ".idea", ".vscode", "target", ".pytest_cache", "coverage",
}

TEXT_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".c", ".h", ".cpp", ".hpp",
    ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".kt", ".scala", ".sh",
    ".md", ".txt", ".rst", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".html", ".css", ".sql", ".env.example",
}

LANGUAGE_BY_EXT = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".java": "java",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp", ".cs": "csharp",
    ".go": "go", ".rs": "rust", ".rb": "ruby", ".php": "php",
    ".md": "markdown", ".txt": "text", ".json": "json", ".yaml": "yaml",
    ".yml": "yaml", ".toml": "toml", ".html": "html", ".css": "css",
    ".sql": "sql", ".sh": "bash",
}


def language_for(path: str) -> str:
    return LANGUAGE_BY_EXT.get(Path(path).suffix.lower(), "text")


def is_indexable(path: Path) -> bool:
    if any(part in IGNORED_DIRS for part in path.parts):
        return False
    name = path.name
    if name in {".env.example", "Dockerfile", "Makefile"}:
        return True
    return path.suffix.lower() in TEXT_EXTENSIONS


def extract_zip_safely(zip_path: Path, dest: Path) -> list[Path]:
    """Extract a ZIP, skipping any entry that would escape dest (Zip-Slip)."""
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = (dest / info.filename).resolve()
            if not str(target).startswith(str(dest_resolved) + "/"):
                continue  # Zip-Slip attempt: skip entry
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info.filename))
            extracted.append(target)
    return extracted


def clone_github(repo_url: str, dest: Path, branch: str | None = None) -> None:
    cmd = ["git", "clone", "--depth", "1"]
    if branch:
        cmd += ["--branch", branch]
    cmd += [repo_url, str(dest)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise ValueError(f"git clone failed: {result.stderr.strip()[:500]}")


def chunk_lines(lines: list[str]) -> list[tuple[int, int, str]]:
    """Return (start_line, end_line, text) with 1-indexed inclusive ranges."""
    out = []
    step = CHUNK_LINES - OVERLAP_LINES
    start = 0
    while start < len(lines):
        end = min(start + CHUNK_LINES, len(lines))
        text = "\n".join(lines[start:end]).strip("\n")
        if text.strip():
            out.append((start + 1, end, text))
        if end >= len(lines):
            break
        start += step
    return out


def parse_code_tree(root: Path, source_id: str,
                    kind: str = "code") -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if not is_indexable(rel):
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            continue
        raw = path.read_bytes()
        if b"\x00" in raw:  # binary
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("utf-8", errors="ignore")
        lines = text.splitlines()
        for start_line, end_line, piece in chunk_lines(lines):
            chunks.append(ChunkRecord(
                chunk_id=uuid.uuid4().hex,
                source_id=source_id,
                kind=kind,
                content=piece,
                file_path=str(rel),
                start_line=start_line,
                end_line=end_line,
            ))
    return chunks


def parse_note_file(path: Path, source_id: str) -> list[ChunkRecord]:
    raw = path.read_bytes()
    if b"\x00" in raw:
        raise ValueError("File appears to be binary, not a text note.")
    lines = raw.decode("utf-8", errors="ignore").splitlines()
    return [
        ChunkRecord(
            chunk_id=uuid.uuid4().hex, source_id=source_id, kind="note",
            content=piece, file_path=path.name,
            start_line=start_line, end_line=end_line,
        )
        for start_line, end_line, piece in chunk_lines(lines)
    ]
