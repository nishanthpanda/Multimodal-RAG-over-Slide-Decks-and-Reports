import hashlib
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

# All test state is disposable. No production credentials, network or model calls.
temporary = tempfile.TemporaryDirectory()
os.environ.update(DATA_DIR=temporary.name, DATABASE_URL="sqlite:///" + (Path(temporary.name) / "test.db").as_posix(),
                  AUTH_TOKENS_FILE=str(Path(temporary.name) / "tokens.json"), AUTH_MODE="local",
                  REQUESTS_PER_MINUTE="10000", UPLOADS_PER_DAY="10000", MAX_UPLOAD_MB="1", AI_PROVIDER="groq")
tokens = {"alice": "test-token-alice", "bob": "test-token-bob"}
Path(os.environ["AUTH_TOKENS_FILE"]).write_text(json.dumps({u: hashlib.sha256(t.encode()).hexdigest() for u, t in tokens.items()}))
from fastapi.testclient import TestClient
from app.main import app
from app.db import engine, documents, claim_job, consume, change
from app.config import get_settings

def tearDownModule():
    engine().dispose()
    engine.cache_clear()
    temporary.cleanup()

class SecurityTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)

    def auth(self, user="alice"):
        return {"Authorization": "Bearer " + tokens[user]}

    def upload(self):
        return self.client.post("/documents", headers=self.auth(), files={"file": ("a.pdf", b"%PDF-1.4\nfixture", "application/pdf")})

    def test_no_token_denied(self):
        self.assertEqual(self.client.get("/documents").status_code, 401)

    def create_agent_run(self):
        ident = self.upload().json()["document_id"]
        change(ident, status="ready")
        fixture = {"answer": "Revenue was 100 [S1]", "sources": [], "abstained": False, "timings_ms": {"total": 1}}
        with patch("app.services.rag.get_rag"), patch("app.services.agents.AgentWorkflow.run", return_value=fixture):
            response = self.client.post("/agent/runs", headers=self.auth(), json={"question": "What was revenue?", "document_id": ident})
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_agent_run_and_review_owner_isolation(self):
        result = self.create_agent_run()
        path = "/agent/runs/" + result["run_id"]
        self.assertEqual(self.client.get(path, headers=self.auth("bob")).status_code, 404)
        self.assertEqual(self.client.post(path + "/review", headers=self.auth("bob"), json={"decision": "approve"}).status_code, 404)
        self.assertNotIn(result["run_id"], self.client.get("/agent/runs", headers=self.auth("bob")).text)
        self.assertEqual(self.client.get(path, headers=self.auth()).json()["status"], "awaiting_review")
        response = self.client.post("/agent/runs", headers=self.auth("bob"), json={"question": "Read report", "document_id": result["document_id"]})
        self.assertEqual(response.status_code, 404)

    def test_human_correction_is_durable_and_does_not_overwrite_original(self):
        result = self.create_agent_run()
        path = "/agent/runs/" + result["run_id"]
        response = self.client.post(path + "/review", headers=self.auth(), json={"decision": "correct", "note": "Checked page one", "corrected_answer": "Revenue was 120"})
        self.assertEqual(response.status_code, 200)
        saved = self.client.get(path, headers=self.auth()).json()
        self.assertEqual(saved["answer"], result["answer"])
        self.assertEqual(saved["status"], "corrected")
        self.assertEqual(saved["review"]["corrected_answer"], "Revenue was 120")
        self.assertEqual(self.client.post(path + "/review", headers=self.auth(), json={"decision": "approve"}).status_code, 409)

    def test_agent_review_validation(self):
        result = self.create_agent_run()
        path = "/agent/runs/" + result["run_id"] + "/review"
        for payload in ({"decision": "correct"}, {"decision": "approve", "corrected_answer": "forged"}, {"decision": "approve", "owner": "bob"}):
            self.assertEqual(self.client.post(path, headers=self.auth(), json=payload).status_code, 422)
        self.assertEqual(self.client.post(path, headers=self.auth(), json={"decision": "reject"}).json()["status"], "rejected")

    def test_agent_requires_auth_and_ready_document(self):
        ident = self.upload().json()["document_id"]
        payload = {"document_id": ident, "question": "Read report"}
        self.assertEqual(self.client.post("/agent/runs", json=payload).status_code, 401)
        self.assertEqual(self.client.post("/agent/runs", headers=self.auth(), json=payload).status_code, 409)

    def test_only_one_concurrent_human_review_wins(self):
        from concurrent.futures import ThreadPoolExecutor
        result = self.create_agent_run()
        path = "/agent/runs/" + result["run_id"] + "/review"
        with ThreadPoolExecutor(max_workers=2) as pool:
            codes = list(pool.map(lambda _: self.client.post(path, headers=self.auth(), json={"decision": "approve"}).status_code, range(2)))
        self.assertEqual(sorted(codes), [200, 409])

    def test_invalid_token_denied(self):
        self.assertEqual(self.client.get("/documents", headers={"Authorization": "Bearer bad"}).status_code, 401)

    def test_cross_user_jobs_downloads_and_questions_denied(self):
        result = self.upload()
        self.assertEqual(result.status_code, 202)
        ident = result.json()["document_id"]
        for path in (f"/jobs/{ident}", f"/documents/{ident}/download"):
            self.assertEqual(self.client.get(path, headers=self.auth("bob")).status_code, 404)
        self.assertEqual(self.client.post("/ask", headers=self.auth("bob"), json={"question": "Read this", "document_id": ident}).status_code, 404)
        self.assertNotIn(ident, self.client.get("/documents", headers=self.auth("bob")).text)

    def test_owner_can_download(self):
        ident = self.upload().json()["document_id"]
        self.assertEqual(self.client.get(f"/documents/{ident}/download", headers=self.auth()).status_code, 200)

    def test_missing_document_id_is_rejected(self):
        self.assertEqual(self.client.post("/ask", headers=self.auth(), json={"question": "Search everything"}).status_code, 422)

    def test_unready_document_cannot_be_queried(self):
        ident = self.upload().json()["document_id"]
        self.assertEqual(self.client.post("/ask", headers=self.auth(), json={"question": "Read this", "document_id": ident}).status_code, 409)

    def test_fake_pdf_rejected(self):
        result = self.client.post("/documents", headers=self.auth(), files={"file": ("a.pdf", b"not a pdf")})
        self.assertEqual(result.status_code, 415)

    def test_oversized_pdf_rejected(self):
        result = self.client.post("/documents", headers=self.auth(), files={"file": ("a.pdf", b"%PDF-" + b"x" * (1024 * 1024))})
        self.assertEqual(result.status_code, 413)

    def test_wrong_extension_rejected(self):
        self.assertEqual(self.client.post("/documents", headers=self.auth(), files={"file": ("a.exe", b"%PDF-1.4")}).status_code, 415)

    def test_paths_not_in_public_status(self):
        ident = self.upload().json()["document_id"]
        text = self.client.get(f"/jobs/{ident}", headers=self.auth()).text
        self.assertNotIn("image_path", text)
        self.assertNotIn(temporary.name, text)

    def test_quota_is_atomic(self):
        from concurrent.futures import ThreadPoolExecutor
        key = str(uuid4())
        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(lambda _: consume(key, 3), range(10)))
        self.assertEqual(sum(results), 3)

    def test_spending_reservation_enforced(self):
        key = str(uuid4())
        self.assertTrue(consume(key, 100, .1, .15))
        self.assertFalse(consume(key, 100, .1, .15))

    def test_job_claimed_only_once(self):
        # Isolate queue for this assertion.
        with engine().begin() as conn:
            conn.execute(documents.update().values(status="failed"))
        ident = self.upload().json()["document_id"]
        self.assertEqual(claim_job()["id"], ident)
        self.assertIsNone(claim_job())

    def test_invalid_pdf_worker_fails_safely(self):
        from app.worker import process_job
        from app.db import owned
        ident = self.upload().json()["document_id"]
        owner = hashlib.sha256(b"local:alice").hexdigest()
        process_job(owned(ident, owner))
        self.assertEqual(owned(ident, owner)["status"], "failed")

    def test_queued_pdf_to_cited_answer_with_real_vector_store(self):
        import pymupdf
        from sqlalchemy import create_engine
        from sqlalchemy.pool import StaticPool
        from langchain_core.embeddings import Embeddings
        from langchain_core.messages import AIMessage
        from app.services.rag import RAGService
        from app.services.vector_store import SQLVectorStore
        from app.worker import process_job
        from app.db import owned

        class FixtureEmbedding(Embeddings):
            def embed_documents(self, texts):
                return [[1.0, 0.5, 0.25] for _ in texts]
            def embed_query(self, text):
                return [1.0, 0.5, 0.25]
        class FixtureModel:
            def invoke(self, messages):
                return AIMessage(content="Revenue was 100 million USD [S1]", usage_metadata={"input_tokens": 100, "output_tokens": 12, "total_tokens": 112})

        pdf = pymupdf.open()
        pdf.new_page().insert_text((50, 50), "Revenue was 100 million USD")
        response = self.client.post("/documents", headers=self.auth(), files={"file": ("report.pdf", pdf.tobytes(), "application/pdf")})
        pdf.close()
        ident = response.json()["document_id"]
        owner = hashlib.sha256(b"local:alice").hexdigest()
        rag = object.__new__(RAGService)
        rag.settings = get_settings()
        rag.chat = FixtureModel()
        test_engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        rag.store = SQLVectorStore(collection_name="test-" + ident, embedding_function=FixtureEmbedding(), db_engine=test_engine)
        records = [{"id": ident + ":source1", "text": "Revenue was 100 million USD", "metadata": {"owner": owner, "document_id": ident, "source_id": "source1", "page_number": 1, "modality": "text", "image_path": "", "figure_label": ""}}]
        with patch("app.services.ingestion.ingest_pdf", return_value=(records, {"parse_ocr": 1})), patch("app.services.rag.get_rag", return_value=rag):
            process_job(owned(ident, owner))
            self.assertEqual(owned(ident, owner)["status"], "ready")
            answer = self.client.post("/ask", headers=self.auth(), json={"question": "What was revenue?", "document_id": ident})
            self.assertEqual(answer.status_code, 200)
            self.assertFalse(answer.json()["abstained"])
            self.assertEqual(answer.json()["sources"][0]["source_id"], "source1")
        records = self.client.get("/usage", headers=self.auth()).json()
        self.assertTrue(any(r["document_id"] == ident and r["input_tokens"] == 100 for r in records))
        other_records = self.client.get("/usage", headers=self.auth("bob")).json()
        self.assertFalse(any(r["document_id"] == ident for r in other_records))
        rag.store.delete_collection()
        test_engine.dispose()

if __name__ == "__main__":
    unittest.main()
