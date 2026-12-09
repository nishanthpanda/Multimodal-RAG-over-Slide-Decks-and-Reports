"""Bounded authenticated API concurrency check; /ask incurs provider charges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time
import httpx
from evaluation.report import percentile

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--requests", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--document-id", help="If supplied, measure /ask and spend inference quota")
    args = p.parse_args()
    token = os.environ["RAG_ACCESS_TOKEN"]
    def call(_):
        start = time.perf_counter()
        try:
            with httpx.Client(base_url=args.url, headers={"Authorization": f"Bearer {token}"}, timeout=120) as c:
                r = c.post("/ask", json={"document_id": args.document_id, "question": "Summarize the main conclusion"}) if args.document_id else c.get("/documents")
            return r.status_code, (time.perf_counter() - start) * 1000
        except httpx.HTTPError:
            return 0, (time.perf_counter() - start) * 1000
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        rows = list(pool.map(call, range(args.requests)))
    times = [ms for status, ms in rows if status == 200]
    print(json.dumps({"requests": len(rows), "errors": sum(s != 200 for s, _ in rows), "p50_ms": percentile(times, .5), "p95_ms": percentile(times, .95)}, indent=2))

if __name__ == "__main__":
    main()
