import unittest
from evaluation.report import summarize
from evaluation.compare import compare

class EvaluationTests(unittest.TestCase):
    def test_paired_comparison_preserves_unmeasured_scores(self):
        case = {"id": "one", "question": "Revenue?", "document_id": "doc", "answerable": True}
        row = {"http_status": 200, "case": case, "result": {"sources": []}, "elapsed_ms": 100, "mode": "baseline"}
        second = {**row, "mode": "agentic", "elapsed_ms": 200}
        report = compare([row], [second])
        self.assertEqual(report["agentic_minus_baseline"]["latency_p50_ms"], 100)
        self.assertIsNone(report["agentic_minus_baseline"]["human_groundedness"])
        with self.assertRaises(ValueError):
            compare([row], [{**second, "case": {**case, "document_id": "other"}}])
        with self.assertRaises(ValueError):
            compare([row, row], [second])

    def test_unmeasured_is_null(self):
        report = summarize([])
        self.assertIsNone(report["human_groundedness"])
        self.assertIsNone(report["precision_at_returned_k"])
        self.assertIsNone(report["agent_expected_tool_coverage"])

    def test_agent_metrics_are_separate_from_groundedness(self):
        row = {"http_status": 200, "elapsed_ms": 200, "case": {"answerable": True, "expected_tools": ["find_figure", "read_page"]},
            "result": {"agent_metrics": {"model_calls": 4}, "verification": {"supported": True},
                "trace": [{"action": "tool_call", "tool": "find_figure", "ok": True}, {"action": "tool_call", "tool": "shell", "ok": False}]}}
        report = summarize([row])
        self.assertEqual(report["agent_expected_tool_coverage"], .5)
        self.assertEqual(report["agent_tool_execution_success_rate"], .5)
        self.assertEqual(report["agent_verifier_support_rate"], 1)
        self.assertIsNone(report["human_groundedness"])

    def test_partial_evidence_and_review(self):
        row = {"http_status": 200, "elapsed_ms": 100,
            "case": {"evidence_ids": ["a", "b"], "evidence_pages": [1, 2], "required_modalities": ["text", "image"], "answerable": True},
            "result": {"sources": [{"source_id": "a", "page_number": 1, "modality": "text"}, {"source_id": "c", "page_number": 1, "modality": "text"}], "abstained": False},
            "review": {"correct": False, "supported_claims": 1, "total_claims": 2}}
        report = summarize([row])
        self.assertEqual(report["precision_at_returned_k"], .5)
        self.assertEqual(report["recall_at_returned_k"], .5)
        self.assertEqual(report["complete_evidence_coverage"], 0)
        self.assertEqual(report["human_groundedness"], .5)
        self.assertEqual(report["required_modality_coverage"], 0)
