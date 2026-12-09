"""Keep provider usage; no document text, prompts or credentials in telemetry."""
import time
from uuid import uuid4
from app.config import get_settings
from app.db import engine, usage, consume

class BudgetExceeded(Exception):
    pass

def response_usage(response, cfg):
    tokens = getattr(response, "usage_metadata", None) or {}
    raw = (getattr(response, "response_metadata", None) or {}).get("token_usage", {})
    ins = tokens.get("input_tokens", raw.get("prompt_tokens"))
    outs = tokens.get("output_tokens", raw.get("completion_tokens"))
    cost = None
    input_rate = getattr(cfg, "input_usd_per_million", None)
    output_rate = getattr(cfg, "output_usd_per_million", None)
    if ins is not None and outs is not None and input_rate is not None and output_rate is not None:
        cost = (ins * input_rate + outs * output_rate) / 1e6
    return {"input_tokens": ins, "output_tokens": outs, "cost_usd": cost}


def invoke(model, messages, owner, document_id, operation):
    cfg = get_settings()
    day = time.strftime("%Y-%m-%d", time.gmtime())
    if not consume(f"model:{owner}:{day}", cfg.calls_per_day, cfg.call_reservation_usd, cfg.daily_budget_usd):
        raise BudgetExceeded("Daily model-call or spending reservation limit reached")
    ident, start = str(uuid4()), time.perf_counter()
    record = dict(id=ident, owner=owner, document_id=document_id, operation=operation,
                  model=cfg.chat_model, created=time.time(), status="failed")
    try:
        response = model.invoke(messages)
        record.update(status="ok", **response_usage(response, cfg))
        return response
    finally:
        record["duration_ms"] = (time.perf_counter() - start) * 1000
        with engine().begin() as conn:
            conn.execute(usage.insert().values(**record))

def response_text(response):
    content = response.content
    if isinstance(content, str):
        return content
    return "\n".join(block.get("text", "") for block in content if isinstance(block, dict))
