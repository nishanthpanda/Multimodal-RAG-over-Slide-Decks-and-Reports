"""Durable DB queue. Each PDF runs in a killable child process."""
import json
import logging
import multiprocessing
import time
from sqlalchemy import update, and_
from app.config import get_settings
from app.db import init_db, engine, documents, claim_job, change

log = logging.getLogger("worker")

def process_job(job):
    cfg = get_settings()
    start = time.perf_counter()
    try:
        import pymupdf as fitz
        path = cfg.upload_dir / f"{job['id']}.pdf"
        with fitz.open(path) as pdf:
            if pdf.needs_pass or not 0 < len(pdf) <= cfg.max_pdf_pages:
                raise ValueError("Encrypted PDF or page limit exceeded")
        from app.services.ingestion import ingest_pdf
        from app.services.rag import get_rag
        records, timings = ingest_pdf(path, job["id"], cfg, job["owner"], job["digest"])
        if not records:
            raise ValueError("No extractable content")
        change(job["id"], status="indexing")
        before = time.perf_counter()
        get_rag().index(records)
        timings["embedding_and_index"] = (time.perf_counter() - before) * 1000
        timings["total"] = (time.perf_counter() - start) * 1000
        change(job["id"], status="ready", items=len(records), timings=json.dumps(timings), error=None)
    except Exception as exc:
        log.error("job_failure id=%s type=%s", job["id"], type(exc).__name__)
        change(job["id"], status="failed", error="Processing failed. Check PDF validity, page limits, provider quota and worker logs.")

def main():
    logging.basicConfig(level=logging.INFO)
    init_db()
    cfg = get_settings()
    while True:
        with engine().begin() as conn:
            conn.execute(update(documents).where(and_(documents.c.status.in_(["extracting", "indexing"]),
                documents.c.updated < time.time() - cfg.job_timeout_seconds - 60)).values(status="failed", error="Worker interrupted or timed out"))
        job = claim_job()
        if not job:
            time.sleep(2)
            continue
        child = multiprocessing.get_context("spawn").Process(target=process_job, args=(job,))
        child.start()
        child.join(cfg.job_timeout_seconds)
        if child.is_alive():
            child.terminate()
            child.join(10)
            if child.is_alive():
                child.kill()
                child.join()
            change(job["id"], status="failed", error="PDF processing time limit exceeded")
        elif child.exitcode:
            change(job["id"], status="failed", error="PDF worker exited unexpectedly")

if __name__ == "__main__":
    main()
