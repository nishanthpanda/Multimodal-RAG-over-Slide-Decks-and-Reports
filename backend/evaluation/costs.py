"""Summarize the user's most recent 500 generation/caption calls, without inventing prices."""
import json
import os
from collections import defaultdict
import httpx

def main():
    response = httpx.get(os.environ.get("RAG_URL", "http://localhost:8000") + "/usage",
        headers={"Authorization": "Bearer " + os.environ["RAG_ACCESS_TOKEN"]}, timeout=15)
    response.raise_for_status()
    groups = defaultdict(lambda: {"calls": 0, "failed": 0, "known_cost_usd": 0.0, "unpriced_calls": 0, "input_tokens": 0, "output_tokens": 0})
    for row in response.json():
        group = groups[row["operation"]]
        group["calls"] += 1
        group["failed"] += row["status"] != "ok"
        group["input_tokens"] += row["input_tokens"] or 0
        group["output_tokens"] += row["output_tokens"] or 0
        if row["cost_usd"] is None:
            group["unpriced_calls"] += 1
        else:
            group["known_cost_usd"] += row["cost_usd"]
    print(json.dumps({"by_operation": dict(groups), "scope": "Last 500 user-visible generation calls; excludes embedding/hosting charges. Unknown costs are not zero."}, indent=2))

if __name__ == "__main__":
    main()
