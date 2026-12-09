"""Persistent ownership, jobs, vector chunks and atomic quotas; SQLite locally, PostgreSQL in Compose."""
import time
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import create_engine, MetaData, Table, Column, String, Integer, Float, Text, LargeBinary, Index, select, update, and_
from sqlalchemy.exc import IntegrityError
from app.config import get_settings

metadata = MetaData()
documents = Table("documents", metadata,
    Column("id", String(36), primary_key=True), Column("owner", String(64), nullable=False, index=True),
    Column("filename", String(255)), Column("digest", String(64)), Column("index_version", String(64)),
    Column("status", String(24), index=True), Column("created", Float), Column("updated", Float),
    Column("items", Integer, default=0), Column("error", Text), Column("timings", Text, default="{}"))
usage = Table("usage", metadata,
    Column("id", String(36), primary_key=True), Column("owner", String(64), index=True),
    Column("document_id", String(36)), Column("operation", String(40)), Column("model", String(150)),
    Column("created", Float, index=True), Column("status", String(24)), Column("input_tokens", Integer),
    Column("output_tokens", Integer), Column("cost_usd", Float), Column("duration_ms", Float))
counters = Table("counters", metadata, Column("key", String(200), primary_key=True),
    Column("count", Integer, default=0), Column("spent", Float, default=0))
agent_runs = Table("agent_runs", metadata,
    Column("id", String(36), primary_key=True), Column("owner", String(64), nullable=False, index=True),
    Column("document_id", String(36), nullable=False), Column("created", Float),
    Column("status", String(24)), Column("result", Text))
agent_reviews = Table("agent_reviews", metadata,
    Column("id", String(36), primary_key=True), Column("run_id", String(36), unique=True, nullable=False),
    Column("owner", String(64), nullable=False), Column("created", Float),
    Column("decision", String(24)), Column("note", Text), Column("corrected_answer", Text))
evidence_chunks = Table("evidence_chunks", metadata,
    Column("id", String(128), primary_key=True),
    Column("collection", String(80), nullable=False, index=True),
    Column("document_id", String(36), nullable=False),
    Column("owner", String(64), nullable=False),
    Column("source_id", String(64), nullable=False),
    Column("page_number", Integer, nullable=False, default=0),
    Column("modality", String(24), nullable=False, default="text"),
    Column("figure_label", String(64), nullable=False, default=""),
    Column("image_path", Text, nullable=False, default=""),
    Column("element_index", Integer, nullable=False, default=0),
    Column("text", Text, nullable=False),
    Column("embedding", LargeBinary, nullable=False),
    Index("ix_evidence_scope", "collection", "owner", "document_id"))

@lru_cache
def engine():
    cfg = get_settings()
    url = cfg.database_url or f"sqlite:///{(cfg.data_dir / 'state.sqlite3').resolve().as_posix()}"
    args = {"connect_args": {"check_same_thread": False, "timeout": 30}} if url.startswith("sqlite") else {}
    return create_engine(url, pool_pre_ping=True, **args)

def init_db():
    metadata.create_all(engine())

def owned(document_id, owner):
    with engine().connect() as conn:
        row = conn.execute(select(documents).where(and_(documents.c.id == document_id, documents.c.owner == owner))).mappings().first()
        return dict(row) if row else None

def change(document_id, **values):
    with engine().begin() as conn:
        conn.execute(update(documents).where(documents.c.id == document_id).values(updated=time.time(), **values))

def consume(key, limit, amount=0.0, budget=None):
    # Increment with a conditional UPDATE: shared by all API/worker processes.
    with engine().begin() as conn:
        try:
            with conn.begin_nested():
                conn.execute(counters.insert().values(key=key, count=0, spent=0))
        except IntegrityError:
            pass
        condition = and_(counters.c.key == key, counters.c.count < limit)
        if budget is not None:
            condition = and_(condition, counters.c.spent + amount <= budget)
        result = conn.execute(update(counters).where(condition).values(count=counters.c.count + 1, spent=counters.c.spent + amount))
        return result.rowcount == 1

def claim_job():
    with engine().begin() as conn:
        row = conn.execute(select(documents).where(documents.c.status == "queued").order_by(documents.c.created).limit(1)).mappings().first()
        if not row:
            return None
        result = conn.execute(update(documents).where(and_(documents.c.id == row["id"], documents.c.status == "queued")).values(status="extracting", updated=time.time()))
        return dict(row) if result.rowcount == 1 else None
