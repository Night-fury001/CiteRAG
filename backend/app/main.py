"""CiteRAG FastAPI application: all /api/* routes.

Endpoints (spec):
  GET    /api/health
  GET    /api/sources
  POST   /api/ingest/file          (.pdf/.zip/.md/.txt, 50 MB max)
  POST   /api/ingest/github        {repo_url, branch?}
  DELETE /api/sources/{source_id}
  GET    /api/sources/{source_id}/pdf
  GET    /api/sources/{source_id}/files
  GET    /api/sources/{source_id}/file?path=...
  POST   /api/chat

Display helper (documented addition, not part of the spec surface):
  GET    /api/sources/{source_id}/pdf/page/{page}.png?highlight=...
  renders one PDF page as PNG with the cited quote highlighted, so the
  frontend PDF viewer needs no extra PDF engine.
"""
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import fitz
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from .config import settings
from .ingestion.code_parser import (clone_github, extract_zip_safely,
                                     is_indexable, language_for,
                                     parse_code_tree, parse_note_file)
from .ingestion.pdf_parser import parse_pdf
from .llm.generator import GroundedGenerator
from .llm.verifier import verify_and_build_response
from .retrieval.bm25_store import BM25Store
from .retrieval.embeddings import make_embedder
from .retrieval.hybrid import HybridRetriever
from .retrieval.vector_store import make_vector_store
from .schemas import (ChatRequest, ChatResponse, GitHubIngestRequest,
                      HealthResponse, SourceFile, SourceFileContent,
                      SourceSummary)
from .storage.metadata_store import MetadataStore

state: dict = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.ensure_dirs()
    store = MetadataStore(settings.metadata_db)
    embedder = make_embedder(settings.embedding_model)
    vector_store = make_vector_store(settings.qdrant_dir, embedder.dim)
    bm25_store = BM25Store(settings.bm25_index)
    state["store"] = store
    state["embedder"] = embedder
    state["retriever"] = HybridRetriever(
        settings, store, embedder, vector_store, bm25_store)
    state["generator"] = GroundedGenerator(settings)
    yield


app = FastAPI(title="CiteRAG API", version="1.0.0", lifespan=lifespan,
              docs_url=None)  # custom /docs below (local Swagger assets)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
    allow_headers=["*"],
)


def _source_dir(source_id: str) -> Path:
    return settings.files_dir / source_id


def _register_source(source_id: str, name: str, kind: str, chunks) -> SourceSummary:
    if not chunks:
        shutil.rmtree(_source_dir(source_id), ignore_errors=True)
        raise HTTPException(422, "No indexable content found in this source.")
    summary = state["store"].add_source(source_id, name, kind, chunks)
    state["retriever"].index_chunks(chunks)
    return summary


# ----------------------------------------------------------------------
@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        llm_provider=state["generator"].provider,
        embedding_model=state["embedder"].name,
        indexed_chunks=state["store"].chunk_count(),
    )


@app.get("/api/sources", response_model=list[SourceSummary])
def list_sources() -> list[SourceSummary]:
    return state["store"].list_sources()


@app.post("/api/ingest/file", response_model=SourceSummary)
async def ingest_file(file: UploadFile = File(...)) -> SourceSummary:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".pdf", ".zip", ".md", ".txt"}:
        raise HTTPException(415, f"Unsupported file type: {suffix or '(none)'}")
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB limit.")

    source_id = uuid.uuid4().hex
    source_dir = _source_dir(source_id)
    source_dir.mkdir(parents=True, exist_ok=True)
    try:
        if suffix == ".pdf":
            pdf_path = source_dir / "original.pdf"
            pdf_path.write_bytes(data)
            try:
                chunks = parse_pdf(pdf_path, source_id)
            except ValueError as exc:
                raise HTTPException(422, str(exc))
            return _register_source(source_id, file.filename, "pdf", chunks)
        if suffix == ".zip":
            zip_path = source_dir / "upload.zip"
            zip_path.write_bytes(data)
            tree = source_dir / "tree"
            try:
                extract_zip_safely(zip_path, tree)
            except Exception as exc:
                raise HTTPException(422, f"Invalid ZIP archive: {exc}")
            # Unwrap a single top-level folder (common for repo ZIPs).
            entries = [p for p in tree.iterdir() if p.name != "__MACOSX"]
            root = entries[0] if len(entries) == 1 and entries[0].is_dir() else tree
            chunks = parse_code_tree(root, source_id, kind="code")
            return _register_source(source_id, file.filename, "code", chunks)
        # .md / .txt note
        note_path = source_dir / Path(file.filename).name
        note_path.write_bytes(data)
        try:
            chunks = parse_note_file(note_path, source_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        return _register_source(source_id, file.filename, "note", chunks)
    except HTTPException:
        shutil.rmtree(source_dir, ignore_errors=True)
        raise


@app.post("/api/ingest/github", response_model=SourceSummary)
def ingest_github(request: GitHubIngestRequest) -> SourceSummary:
    parsed = urlparse(request.repo_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise HTTPException(422, "repo_url must be a valid http(s) URL.")
    source_id = uuid.uuid4().hex
    source_dir = _source_dir(source_id)
    tree = source_dir / "tree"
    source_dir.mkdir(parents=True, exist_ok=True)
    try:
        clone_github(request.repo_url, tree, request.branch)
    except Exception as exc:
        shutil.rmtree(source_dir, ignore_errors=True)
        raise HTTPException(422, str(exc))
    name = parsed.path.rstrip("/").split("/")[-1].removesuffix(".git") or "repository"
    chunks = parse_code_tree(tree, source_id, kind="code")
    return _register_source(source_id, f"{name} (GitHub)", "code", chunks)


@app.delete("/api/sources/{source_id}")
def delete_source(source_id: str) -> dict:
    if state["store"].get_source(source_id) is None:
        raise HTTPException(404, "Source not found.")
    state["retriever"].delete_source(source_id)
    state["store"].delete_source(source_id)
    shutil.rmtree(_source_dir(source_id), ignore_errors=True)
    return {"deleted": source_id}


@app.get("/api/sources/{source_id}/pdf")
def get_pdf(source_id: str) -> FileResponse:
    pdf_path = _source_dir(source_id) / "original.pdf"
    if not pdf_path.exists():
        raise HTTPException(404, "PDF not found for this source.")
    return FileResponse(pdf_path, media_type="application/pdf")


@app.get("/api/sources/{source_id}/pdf/page/{page}.png")
def get_pdf_page_image(source_id: str, page: int,
                       highlight: str = Query(default="")) -> Response:
    """Display helper: render one page PNG with the quote highlighted."""
    pdf_path = _source_dir(source_id) / "original.pdf"
    if not pdf_path.exists():
        raise HTTPException(404, "PDF not found for this source.")
    doc = fitz.open(str(pdf_path))
    if page < 1 or page > len(doc):
        raise HTTPException(404, "Page out of range.")
    pdf_page = doc[page - 1]
    if highlight.strip():
        rects = pdf_page.search_for(highlight.strip())
        if not rects:
            words = highlight.split()
            for n in (10, 7, 5, 3):
                if len(words) >= n:
                    rects = pdf_page.search_for(" ".join(words[:n]))
                    if rects:
                        break
        shape = pdf_page.new_shape()
        for rect in rects:
            shape.draw_rect(rect)
        shape.finish(color=(0.85, 0.65, 0.0), fill=(1.0, 0.9, 0.3),
                     fill_opacity=0.45, width=1.2)
        shape.commit()
    pixmap = pdf_page.get_pixmap(dpi=170)
    png = pixmap.tobytes("png")
    doc.close()
    return Response(content=png, media_type="image/png")


def _tree_root(source_id: str) -> Path | None:
    tree = _source_dir(source_id) / "tree"
    if not tree.exists():
        return None
    entries = [p for p in tree.iterdir() if p.name != "__MACOSX"]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return tree


@app.get("/api/sources/{source_id}/files", response_model=list[SourceFile])
def list_files(source_id: str) -> list[SourceFile]:
    source = state["store"].get_source(source_id)
    if source is None:
        raise HTTPException(404, "Source not found.")
    root = _tree_root(source_id)
    if root is None:  # note source: single file
        files = [p for p in _source_dir(source_id).iterdir() if p.is_file()]
        return [SourceFile(path=p.name, language=language_for(p.name),
                           total_lines=len(p.read_text(errors="ignore").splitlines()))
                for p in files]
    result = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and is_indexable(path.relative_to(root)):
            rel = str(path.relative_to(root))
            result.append(SourceFile(
                path=rel, language=language_for(rel),
                total_lines=len(path.read_text(errors="ignore").splitlines())))
    return result


@app.get("/api/sources/{source_id}/file", response_model=SourceFileContent)
def get_file(source_id: str, path: str = Query(...)) -> SourceFileContent:
    root = _tree_root(source_id) or _source_dir(source_id)
    target = (root / path).resolve()
    if not str(target).startswith(str(root.resolve()) + "/") \
            and target != root.resolve():
        raise HTTPException(400, "Invalid file path.")
    if not target.is_file():
        raise HTTPException(404, "File not found.")
    lines = target.read_text(errors="ignore").splitlines()
    return SourceFileContent(path=path, language=language_for(path),
                             total_lines=len(lines), lines=lines)


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    evidence = state["retriever"].retrieve(
        request.question, request.top_k, request.selected_source_ids)
    evidence_map = {f"E{i}": item.chunk
                    for i, item in enumerate(evidence, start=1)}
    payload = state["generator"].generate(
        request.question, evidence, request.history)
    source_names = {s.source_id: s.name
                    for s in state["store"].list_sources()}
    return verify_and_build_response(payload, evidence_map, source_names)


# Interactive API docs with locally served Swagger UI assets (works
# offline; falls back to the CDN build when node_modules is absent).
_SWAGGER_DIST = (Path(__file__).resolve().parent.parent.parent
                 / "frontend" / "node_modules" / "swagger-ui-dist")
if _SWAGGER_DIST.exists():
    app.mount("/swagger-assets",
              StaticFiles(directory=str(_SWAGGER_DIST)), name="swagger")


@app.get("/docs", include_in_schema=False)
def swagger_docs() -> HTMLResponse:
    if _SWAGGER_DIST.exists():
        return get_swagger_ui_html(
            openapi_url="/openapi.json", title="CiteRAG API — Docs",
            swagger_js_url="/swagger-assets/swagger-ui-bundle.js",
            swagger_css_url="/swagger-assets/swagger-ui.css",
            swagger_favicon_url="/swagger-assets/favicon-32x32.png",
        )
    return get_swagger_ui_html(openapi_url="/openapi.json",
                               title="CiteRAG API — Docs")


# Serve the built frontend when present (frontend/dist), so one process can
# run the whole app. In development, Vite serves the UI on :5173 instead.
_FRONTEND_DIST = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True),
              name="frontend")
