import unittest
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document
from app.services.rag import validate_answer, ABSTAIN, explicit_reference, RAGService
from app.services.ingestion import normalize_elements

class Element:
    def __init__(self, text, category="Text", **meta):
        self.text, self.category = text, category
        self.metadata = SimpleNamespace(page_number=2, **meta)
    def __str__(self):
        return self.text

class RetrievalTests(unittest.TestCase):
    def test_unknown_citation_abstains(self):
        self.assertEqual(validate_answer("Revenue rose [S99]", {"S1"}), (ABSTAIN, True))

    def test_no_citation_abstains(self):
        self.assertTrue(validate_answer("Invented result", {"S1"})[1])

    def test_valid_citation_accepted(self):
        self.assertFalse(validate_answer("Revenue rose [S1]", {"S1"})[1])

    def test_exact_reference_parsing(self):
        self.assertEqual(explicit_reference("Explain Figure 3 on page 4"), ("figure 3", 4))

    def test_missing_figure_does_not_substitute(self):
        rag = object.__new__(RAGService)
        rag.store = MagicMock()
        rag.store.get.return_value = {"documents": ["Figure 8"], "metadatas": [{"figure_label": "figure 8"}]}
        self.assertEqual(rag.retrieve("Explain Figure 3", "doc", "alice"), [])
        rag.store.similarity_search.assert_not_called()
        self.assertIn({"owner": "alice"}, rag.store.get.call_args.kwargs["where"]["$and"])

    def test_empty_text_image_preserved_with_caption(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "chart.png"
            path.write_bytes(b"fixture")
            records = normalize_elements([Element("", "Image", image_path=str(path)), Element("Figure 3: Sales")],
                                         "doc", "alice", "digest", lambda _: "Sales increase")
            self.assertEqual(records[0]["metadata"]["modality"], "image")
            self.assertEqual(records[0]["metadata"]["figure_label"], "figure 3")
            self.assertIn("Sales increase", records[0]["text"])

    def test_figure_lookup_can_include_cross_page_summary(self):
        rag = object.__new__(RAGService)
        rag.settings = SimpleNamespace(retrieval_k=4)
        rag.store = MagicMock()
        image = Document(page_content="Figure 3: revenue increased", metadata={"source_id": "image", "figure_label": "figure 3", "page_number": 2, "modality": "image"})
        summary = Document(page_content="Executive summary: revenue fell", metadata={"source_id": "summary", "figure_label": "", "page_number": 1, "modality": "text"})
        rag.store.get.return_value = {"documents": [image.page_content, summary.page_content], "metadatas": [image.metadata, summary.metadata]}
        rag.store.similarity_search.return_value = [summary, image]
        results = rag.retrieve("Does Figure 3 support the executive summary?", "doc", "alice")
        self.assertEqual({r.metadata["page_number"] for r in results}, {1, 2})

    def test_structured_table_preserved(self):
        rows = normalize_elements([Element("10 20", "Table", text_as_html="<table><td>10</td></table>")], "doc", "alice", "digest", None)
        self.assertIn("<table>", rows[0]["text"])

    def test_stable_source_ids_unique_storage_ids(self):
        a = normalize_elements([Element("a" * 4000)], "doc1", "alice", "digest", None)
        b = normalize_elements([Element("a" * 4000)], "doc2", "bob", "digest", None)
        self.assertEqual(a[0]["metadata"]["source_id"], b[0]["metadata"]["source_id"])
        self.assertNotEqual(a[0]["id"], b[0]["id"])
        self.assertGreater(len(a), 1)

    def test_full_evidence_sent_beyond_ui_excerpt(self):
        rag = object.__new__(RAGService)
        rag.settings = SimpleNamespace(max_context_chars=24000)
        rag.chat = MagicMock()
        content = "x" * 1000 + "IMPORTANT END"
        rag.retrieve = MagicMock(return_value=[Document(page_content=content,
            metadata={"source_id": "id", "page_number": 1, "modality": "text"})])
        with patch("app.services.rag.invoke", return_value=SimpleNamespace(content="Answer [S1]")) as call:
            result = rag.ask("Question", "doc", "alice")
            self.assertIn("IMPORTANT END", str(call.call_args.args[1]))
            self.assertEqual(len(result["sources"][0]["excerpt"]), 700)
            self.assertNotIn("image_path", result["sources"][0])

    def test_sql_vector_store_similarity_and_owner_isolation(self):
        from sqlalchemy import create_engine
        from app.services.vector_store import SQLVectorStore

        class AxisEmbedding:
            def embed_documents(self, texts):
                return [[1.0, 0.0] if "revenue" in t.lower() else [0.0, 1.0] for t in texts]
            def embed_query(self, text):
                return [1.0, 0.0] if "revenue" in text.lower() else [0.0, 1.0]

        eng = create_engine("sqlite:///:memory:")
        store = SQLVectorStore("test-col", AxisEmbedding(), db_engine=eng)
        docs = [
            Document(page_content="Appendix notes", metadata={"owner": "alice", "document_id": "doc1", "source_id": "s1", "page_number": 1, "modality": "text", "figure_label": ""}),
            Document(page_content="Revenue rose 20%", metadata={"owner": "alice", "document_id": "doc1", "source_id": "s2", "page_number": 2, "modality": "text", "figure_label": ""}),
            Document(page_content="Bob secret revenue", metadata={"owner": "bob", "document_id": "doc1", "source_id": "s3", "page_number": 1, "modality": "text", "figure_label": ""}),
        ]
        store.add_documents(docs, ids=["a1", "a2", "b1"])
        hits = store.similarity_search("What was revenue?", k=2, filter={"$and": [{"document_id": "doc1"}, {"owner": "alice"}]})
        self.assertEqual([h.metadata["source_id"] for h in hits], ["s2", "s1"])
        fetched = store.get(where={"$and": [{"document_id": "doc1"}, {"owner": "alice"}]})
        self.assertEqual(len(fetched["documents"]), 2)
        eng.dispose()

if __name__ == "__main__":
    unittest.main()
