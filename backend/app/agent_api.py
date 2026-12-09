"""Owner-scoped agent drafts and immutable human review decisions."""
import json
import time
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select
from app.config import get_settings
from app.db import agent_runs, agent_reviews, engine, owned
from app.schemas import AskRequest
from app.security import current_user
from app.telemetry import BudgetExceeded

router = APIRouter(prefix="/agent", tags=["agent collaboration"])


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["approve", "reject", "correct"]
    note: str = Field(default="", max_length=2000)
    corrected_answer: str | None = Field(default=None, max_length=8000)

    @model_validator(mode="after")
    def check_correction(self):
        if self.decision == "correct" and not (self.corrected_answer or "").strip():
            raise ValueError("A correction requires a revised answer")
        if self.decision != "correct" and self.corrected_answer is not None:
            raise ValueError("Only a correction may include a revised answer")
        return self


def require_ready(document_id, owner):
    row = owned(document_id, owner)
    if not row:
        raise HTTPException(404, "Document not found")
    if row["status"] != "ready" or row["index_version"] != get_settings().index_version:
        raise HTTPException(409, "Document is not ready for the current embedding configuration")


@router.post("/runs")
def start_run(request: AskRequest, owner: str = Depends(current_user)):
    from app.services.agents import AgentWorkflow
    from app.services.rag import get_rag
    document_id = str(request.document_id)
    authorize = lambda: require_ready(document_id, owner)
    authorize()
    ident = str(uuid4())
    with engine().begin() as conn:
        conn.execute(agent_runs.insert().values(id=ident, owner=owner, document_id=document_id,
            created=time.time(), status="running", result="{}"))
    try:
        result = AgentWorkflow(get_rag(), document_id, owner, authorize).run(request.question)
        result.update(run_id=ident, status="awaiting_review", question=request.question, document_id=document_id)
        with engine().begin() as conn:
            conn.execute(agent_runs.update().where(agent_runs.c.id == ident).values(status="awaiting_review", result=json.dumps(result)))
        return result
    except Exception as exc:
        with engine().begin() as conn:
            conn.execute(agent_runs.update().where(agent_runs.c.id == ident).values(status="failed",
                result=json.dumps({"error": "Agent run failed; inspect server logs or usage limits"})))
        if isinstance(exc, BudgetExceeded):
            raise HTTPException(429, "Daily AI usage budget reached") from None
        raise


@router.get("/runs")
def list_runs(owner: str = Depends(current_user)):
    with engine().connect() as conn:
        rows = conn.execute(select(agent_runs.c.id, agent_runs.c.document_id, agent_runs.c.status, agent_runs.c.created)
            .where(agent_runs.c.owner == owner).order_by(agent_runs.c.created.desc()).limit(50)).mappings()
        return [dict(row) for row in rows]


@router.get("/runs/{run_id}")
def get_run(run_id: UUID, owner: str = Depends(current_user)):
    with engine().connect() as conn:
        row = conn.execute(select(agent_runs).where(agent_runs.c.id == str(run_id), agent_runs.c.owner == owner)).mappings().first()
        if not row:
            raise HTTPException(404, "Agent run not found")
        review = conn.execute(select(agent_reviews).where(agent_reviews.c.run_id == str(run_id), agent_reviews.c.owner == owner)).mappings().first()
        return {**json.loads(row["result"]), "run_id": str(run_id), "status": row["status"],
            "review": {k: review[k] for k in ("decision", "note", "corrected_answer", "created")} if review else None}


@router.post("/runs/{run_id}/review")
def review_run(run_id: UUID, request: ReviewRequest, owner: str = Depends(current_user)):
    with engine().begin() as conn:
        row = conn.execute(select(agent_runs.c.status).where(agent_runs.c.id == str(run_id), agent_runs.c.owner == owner)).first()
        if not row:
            raise HTTPException(404, "Agent run not found")
        status = {"approve": "approved", "reject": "rejected", "correct": "corrected"}[request.decision]
        changed = conn.execute(agent_runs.update().where(agent_runs.c.id == str(run_id), agent_runs.c.owner == owner,
            agent_runs.c.status == "awaiting_review").values(status=status))
        if changed.rowcount != 1:
            raise HTTPException(409, "Only an unreviewed draft can be reviewed; decisions cannot be overwritten")
        conn.execute(agent_reviews.insert().values(id=str(uuid4()), run_id=str(run_id), owner=owner,
            created=time.time(), **request.model_dump()))
    return get_run(run_id, owner)
