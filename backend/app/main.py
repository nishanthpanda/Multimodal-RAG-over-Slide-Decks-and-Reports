import hashlib
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select
from app.config import get_settings
from app.db import init_db, engine, documents, usage, owned, consume
from app.security import current_user
from app.schemas import AskRequest
from app.telemetry import BudgetExceeded
from app.body_limit import BodyLimitMiddleware
from app.agent_api import router as agent_router

log = logging.getLogger("uvicorn.error")

@asynccontextmanager
async def lifespan(app):
    init_db()
    yield

app = FastAPI(title="Multimodal Document RAG", version="0.2.0", lifespan=lifespan)
app.include_router(agent_router)
app.add_middleware(BodyLimitMiddleware, max_bytes=(get_settings().max_upload_mb + 1) * 1024 * 1024)
app.add_middleware(CORSMiddleware,
    allow_origins=[s.strip() for s in get_settings().cors_origins.split(",")],
    allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type"])

@app.middleware("http")
async def trace(request: Request, call_next):
    request_id, start = str(uuid4()), time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:
        log.error("request_failure id=%s type=%s", request_id, type(exc).__name__)
        response = JSONResponse({"detail": "Request failed. Consult server logs with the request ID.", "request_id": request_id}, status_code=500)
    elapsed = (time.perf_counter() - start) * 1000
    response.headers.update({"X-Request-ID": request_id, "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store", "Server-Timing": f"total;dur={elapsed:.1f}"})
    log.info("request id=%s method=%s status=%s latency_ms=%.1f", request_id, request.method, response.status_code, elapsed)
    return response

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/ready")
def ready():
    cfg = get_settings()
    configured = cfg.auth_tokens_file.exists() if cfg.auth_mode == "local" else all([cfg.oidc_issuer, cfg.oidc_audience, cfg.oidc_jwks_url])
    if not configured:
        raise HTTPException(503, "Authentication is not configured")
    with engine().connect() as conn:
        conn.execute(select(documents.c.id).limit(1))
    return {"status": "ready", "checks": ["database", "auth_config"], "provider_quota_checked": False}

def require_document(document_id, owner):
    row = owned(str(document_id), owner)
    if not row:
        raise HTTPException(404, "Document not found")
    return row

@app.get("/documents")
def list_documents(owner: str = Depends(current_user)):
    with engine().connect() as conn:
        rows = conn.execute(select(documents).where(documents.c.owner == owner).order_by(documents.c.created.desc()).limit(100)).mappings()
        return [{k: row[k] for k in ("id", "filename", "status", "items", "error")} for row in rows]

@app.post("/documents", status_code=202)
async def upload(file: UploadFile = File(...), owner: str = Depends(current_user)):
    cfg = get_settings()
    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(415, "Upload a PDF file")
    if not consume(f"upload:{owner}:{time.strftime('%Y-%m-%d', time.gmtime())}", cfg.uploads_per_day):
        raise HTTPException(429, "Daily upload limit reached")
    ident = str(uuid4())
    destination = cfg.upload_dir / f"{ident}.pdf"
    digest, size = hashlib.sha256(), 0
    try:
        with destination.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > cfg.max_upload_mb * 1024 * 1024:
                    raise HTTPException(413, "PDF exceeds upload size limit")
                digest.update(chunk)
                output.write(chunk)
        with destination.open("rb") as source:
            if not source.read(1024).lstrip().startswith(b"%PDF-"):
                raise HTTPException(415, "File is not a PDF")
        with engine().begin() as conn:
            conn.execute(documents.insert().values(id=ident, owner=owner,
                filename=Path(file.filename).name[:255], digest=digest.hexdigest(), index_version=cfg.index_version,
                status="queued", created=time.time(), updated=time.time(), items=0, timings="{}"))
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        await file.close()
    return {"document_id": ident, "job_id": ident, "status": "queued", "filename": file.filename}

@app.get("/jobs/{document_id}")
def job(document_id: str, owner: str = Depends(current_user)):
    row = require_document(document_id, owner)
    return {"document_id": row["id"], "status": row["status"], "indexed_items": row["items"],
            "error": row["error"], "timings_ms": json.loads(row["timings"] or "{}")}

@app.get("/documents/{document_id}/download")
def download(document_id: str, owner: str = Depends(current_user)):
    row = require_document(document_id, owner)
    return FileResponse(get_settings().upload_dir / f"{row['id']}.pdf", media_type="application/pdf", filename=row["filename"])

@app.post("/ask")
def ask(request: AskRequest, owner: str = Depends(current_user)):
    row = require_document(request.document_id, owner)
    if row["status"] != "ready":
        raise HTTPException(409, "Document is not ready")
    if row["index_version"] != get_settings().index_version:
        raise HTTPException(409, "Embedding configuration changed; upload the document again")
    from app.services.rag import get_rag
    try:
        return get_rag().ask(request.question, str(request.document_id), owner)
    except BudgetExceeded:
        raise HTTPException(429, "Daily AI usage budget reached") from None

@app.get("/usage")
def my_usage(owner: str = Depends(current_user)):
    with engine().connect() as conn:
        rows = conn.execute(select(usage).where(usage.c.owner == owner).order_by(usage.c.created.desc()).limit(500)).mappings()
        return [dict(row) for row in rows]
