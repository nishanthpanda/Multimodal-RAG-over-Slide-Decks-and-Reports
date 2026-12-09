"""Evaluate an already indexed corpus. Sends real model requests; defaults to 5 cases."""
import argparse
import json
import os
from pathlib import Path
import time
import httpx

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", type=Path)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--mode", choices=["baseline", "agentic"], default="baseline")
    parser.add_argument("--output", type=Path, default=Path("evaluation/results/run.jsonl"))
    args = parser.parse_args()
    token = os.environ.get("RAG_ACCESS_TOKEN")
    if not token:
        raise SystemExit("Set RAG_ACCESS_TOKEN privately before evaluation")
    cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = [case for case in cases if case["split"] == args.split][:args.limit]
    if any(not c.get("document_id") for c in selected):
        raise SystemExit("Upload each PDF and fill document_id in the cases first. Do not mix index versions.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url=args.url, headers={"Authorization": f"Bearer {token}"}, timeout=420) as client, args.output.open("w", encoding="utf-8") as output:
        for case in selected:
            start = time.perf_counter()
            record = {"case": case, "mode": args.mode}
            try:
                response = client.post("/agent/runs" if args.mode == "agentic" else "/ask", json={"document_id": case["document_id"], "question": case["question"]})
                record["http_status"] = response.status_code
                record["result"] = response.json()
            except httpx.HTTPError as exc:
                record["http_status"] = 0
                record["result"] = {"error_type": type(exc).__name__}
            record["elapsed_ms"] = (time.perf_counter() - start) * 1000
            # A reviewer must inspect the ORIGINAL PDF and the retrieved evidence.
            record["review"] = {"correct": None, "supported_claims": None, "total_claims": None,
                                "correct_citations": None, "total_citations": None, "notes": ""}
            output.write(json.dumps(record) + "\n")
            output.flush()
            time.sleep(5)  # Respect modest provider RPM; quota errors remain visible.
    print(f"Saved reviewable responses to {args.output}")

if __name__ == "__main__":
    main()
