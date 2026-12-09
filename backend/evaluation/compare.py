"""Compare matched baseline and agentic runs without inventing missing labels."""
import argparse
import json
from pathlib import Path
from evaluation.report import summarize


def compare(baseline, agentic):
    def indexed(rows):
        result = {r["case"]["id"]: r for r in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate case IDs; compare one response per case")
        return result
    left, right = indexed(baseline), indexed(agentic)
    if not left or left.keys() != right.keys():
        raise ValueError("Run both modes on the same nonempty set of case IDs")
    for ident in left:
        if left[ident]["case"] != right[ident]["case"]:
            raise ValueError("Case labels, questions and document IDs must match between modes")
        if left[ident].get("mode") != "baseline" or right[ident].get("mode") != "agentic":
            raise ValueError("Expected baseline results followed by agentic results")
    a, b = summarize(baseline), summarize(agentic)
    keys = ("error_rate", "latency_p50_ms", "latency_p95_ms", "precision_at_returned_k", "recall_at_returned_k",
            "human_correctness", "human_groundedness", "human_citation_accuracy", "false_rejection_rate")
    return {"matched_cases": len(left), "baseline": a, "agentic": b,
        "agentic_minus_baseline": {key: b[key] - a[key] if a[key] is not None and b[key] is not None else None for key in keys},
        "note": "Descriptive comparison, not statistical significance. Review both sets independently using the same rubric. Generation cost excludes embedding and infrastructure costs."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("agentic", type=Path)
    args = parser.parse_args()
    def read(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(json.dumps(compare(read(args.baseline), read(args.agentic)), indent=2))
