"""Upload an evaluation corpus explicitly; consumes caption/embedding quota."""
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
    parser.add_argument("--max-documents", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("evaluation/results/prepared.jsonl"))
    args = parser.parse_args()
    token = os.environ["RAG_ACCESS_TOKEN"]
    cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines() if line.strip()]
    paths = list(dict.fromkeys(c["pdf"] for c in cases))[:args.max_documents]
    mapping = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url=args.url, headers={"Authorization": f"Bearer {token}"}, timeout=120) as client:
        for path in paths:
            with Path(path).open("rb") as pdf:
                response = client.post("/documents", files={"file": (Path(path).name, pdf, "application/pdf")})
            response.raise_for_status()
            ident = response.json()["document_id"]
            print(f"Queued {Path(path).name}: {ident}")
            for _ in range(360):
                response = client.get(f"/jobs/{ident}")
                response.raise_for_status()
                job = response.json()
                if job["status"] == "failed":
                    raise SystemExit(f"Document failed: {job['error']}")
                if job["status"] == "ready":
                    break
                time.sleep(5)
            else:
                raise SystemExit("Worker timeout; ensure app.worker is running. Existing job remains visible in the UI.")
            mapping[path] = ident
            # Save each completed document so partial progress survives a later failure.
            prepared = [dict(c, document_id=mapping[c["pdf"]]) for c in cases if c["pdf"] in mapping]
            args.output.write_text("\n".join(json.dumps(c) for c in prepared), encoding="utf-8")
    print(f"Prepared {len(mapping)} PDFs. Cases saved to {args.output}")

if __name__ == "__main__":
    main()
