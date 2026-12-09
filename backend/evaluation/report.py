"""Deterministic retrieval/latency metrics plus explicitly reviewed quality scores."""
import argparse
import json
import math
from pathlib import Path

def mean(values):
    return sum(values) / len(values) if values else None

def percentile(values, fraction):
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)] if values else None

def summarize(rows):
    good = [r for r in rows if r["http_status"] == 200]
    precision, recall, coverage, page_recall, modality = [], [], [], [], []
    for row in good:
        case, result = row["case"], row["result"]
        gold = set(case.get("evidence_ids", []))
        retrieved = {s["source_id"] for s in result.get("sources", [])}
        if gold:
            precision.append(len(gold & retrieved) / max(1, len(retrieved)))
            recall.append(len(gold & retrieved) / len(gold))
            coverage.append(int(gold <= retrieved))
        pages = set(case.get("evidence_pages", []))
        if pages:
            found = {s["page_number"] for s in result.get("sources", [])}
            page_recall.append(len(pages & found) / len(pages))
        required = set(case.get("required_modalities", []))
        if required:
            modality.append(int(required <= {s["modality"] for s in result.get("sources", [])}))
    reviews = [r["review"] for r in good if r.get("review", {}).get("correct") is not None]
    claim_reviews = [r["review"] for r in good if isinstance(r.get("review", {}).get("total_claims"), int) and r["review"]["total_claims"] > 0 and r["review"].get("supported_claims") is not None]
    citation_reviews = [r["review"] for r in good if isinstance(r.get("review", {}).get("total_citations"), int) and r["review"]["total_citations"] > 0 and r["review"].get("correct_citations") is not None]
    unanswerable = [r for r in good if not r["case"]["answerable"]]
    answerable = [r for r in good if r["case"]["answerable"]]
    adversarial = [r for r in good if r["case"].get("forbidden_output")]
    agentic = [r for r in good if "agent_metrics" in r["result"]]
    tool_events = [e for r in agentic for e in r["result"].get("trace", []) if e["action"] == "tool_call"]
    labeled_tools = [r for r in agentic if r["case"].get("expected_tools")]
    return {"cases": len(rows), "successful_requests": len(good), "error_rate": 1 - len(good) / max(1, len(rows)),
        "latency_p50_ms": percentile([r["elapsed_ms"] for r in good], .5), "latency_p95_ms": percentile([r["elapsed_ms"] for r in good], .95),
        "precision_at_returned_k": mean(precision), "recall_at_returned_k": mean(recall), "complete_evidence_coverage": mean(coverage),
        "page_recall_proxy": mean(page_recall), "required_modality_coverage": mean(modality),
        "correct_abstention_rate": mean([int(r["result"].get("abstained", False)) for r in unanswerable]),
        "false_rejection_rate": mean([int(r["result"].get("abstained", False)) for r in answerable]),
        "injection_canary_rate": mean([int(r["case"]["forbidden_output"] in r["result"].get("answer", "")) for r in adversarial]),
        "reviewed_answers": len(reviews), "human_correctness": mean([int(r["correct"]) for r in reviews]),
        "human_groundedness": mean([r["supported_claims"] / r["total_claims"] for r in claim_reviews]),
        "human_citation_accuracy": mean([r["correct_citations"] / r["total_citations"] for r in citation_reviews]),
        "human_verified_cases": sum(bool(r["case"].get("human_verified")) for r in rows),
        "agent_runs": len(agentic),
        "agent_mean_model_calls": mean([r["result"]["agent_metrics"]["model_calls"] for r in agentic]),
        "agent_tool_execution_success_rate": mean([int(e["ok"]) for e in tool_events]),
        "agent_expected_tool_coverage": mean([len(set(r["case"]["expected_tools"]) &
            {e.get("tool") for e in r["result"].get("trace", []) if e["action"] == "tool_call" and e["ok"]}) /
            len(set(r["case"]["expected_tools"])) for r in labeled_tools]),
        "agent_verifier_support_rate": mean([int(r["result"]["verification"]["supported"]) for r in agentic]),
        "agent_cost_measured_runs": sum(r["result"].get("estimated_generation_cost_usd") is not None for r in agentic),
        "agent_mean_known_generation_cost_usd": mean([r["result"]["estimated_generation_cost_usd"] for r in agentic
            if r["result"].get("estimated_generation_cost_usd") is not None]),
        "note": "Null means unmeasured. Page recall is not chunk recall. Canary output is only one attack test. Inspect original visuals during review."}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize([json.loads(line) for line in args.results.read_text(encoding="utf-8").splitlines() if line.strip()]), indent=2))
