"""SQLAlchemy + NumPy vector store replacing ChromaDB across SQLite and PostgreSQL."""
from uuid import uuid4
import numpy as np
from langchain_core.documents import Document
from sqlalchemy import and_, delete, select

from app.db import engine, evidence_chunks, metadata

_ALLOWED_FILTERS = {
    "document_id": evidence_chunks.c.document_id,
    "owner": evidence_chunks.c.owner,
    "modality": evidence_chunks.c.modality,
    "page_number": evidence_chunks.c.page_number,
    "figure_label": evidence_chunks.c.figure_label,
}


def _row_to_metadata(row) -> dict:
    return {
        "source_id": row["source_id"],
        "document_id": row["document_id"],
        "owner": row["owner"],
        "page_number": row["page_number"],
        "modality": row["modality"],
        "figure_label": row["figure_label"],
        "image_path": row["image_path"],
        "element_index": row["element_index"],
    }


class SQLVectorStore:
    """Owner-scoped vector and metadata store backed by SQLAlchemy and NumPy."""

    def __init__(self, collection_name: str, embedding_function, db_engine=None) -> None:
        self.collection_name = collection_name
        self.embedding_function = embedding_function
        self.engine = db_engine or engine()
        if db_engine is not None:
            metadata.create_all(self.engine)

    def _where_clauses(self, filter_dict: dict | None) -> list:
        clauses = [evidence_chunks.c.collection == self.collection_name]
        if not filter_dict:
            return clauses
        items = filter_dict.get("$and") if "$and" in filter_dict else [{k: v} for k, v in filter_dict.items()]
        if not isinstance(items, list):
            raise ValueError("Unsupported filter structure")
        for clause in items:
            if not isinstance(clause, dict):
                raise ValueError("Unsupported filter clause")
            for key, value in clause.items():
                column = _ALLOWED_FILTERS.get(key)
                if column is None:
                    raise ValueError(f"Unsupported filter field: {key}")
                clauses.append(column == value)
        return clauses

    def add_documents(self, documents: list[Document], ids: list[str] | None = None) -> None:
        if not documents:
            return
        doc_ids = ids or [str(uuid4()) for _ in documents]
        if len(doc_ids) != len(documents):
            raise ValueError("Document and ID counts must match")
        vectors = self.embedding_function.embed_documents([doc.page_content for doc in documents])
        rows = []
        for doc_id, doc, vec in zip(doc_ids, documents, vectors):
            meta = doc.metadata or {}
            rows.append({
                "id": f"{self.collection_name}:{doc_id}",
                "collection": self.collection_name,
                "document_id": str(meta.get("document_id", "")),
                "owner": str(meta.get("owner", "")),
                "source_id": str(meta.get("source_id", doc_id)),
                "page_number": int(meta.get("page_number") or 0),
                "modality": str(meta.get("modality", "text")),
                "figure_label": str(meta.get("figure_label", "")),
                "image_path": str(meta.get("image_path", "")),
                "element_index": int(meta.get("element_index") or 0),
                "text": doc.page_content,
                "embedding": np.asarray(vec, dtype=np.float32).tobytes(),
            })
        row_ids = [r["id"] for r in rows]
        with self.engine.begin() as conn:
            conn.execute(delete(evidence_chunks).where(evidence_chunks.c.id.in_(row_ids)))
            conn.execute(evidence_chunks.insert(), rows)

    def get(self, where: dict | None = None, include: list[str] | None = None) -> dict:
        clauses = self._where_clauses(where)
        with self.engine.connect() as conn:
            rows = conn.execute(select(evidence_chunks).where(and_(*clauses))).mappings().all()
        return {
            "documents": [r["text"] for r in rows],
            "metadatas": [_row_to_metadata(r) for r in rows],
        }

    def similarity_search(self, query: str, k: int = 8, filter: dict | None = None) -> list[Document]:
        if k <= 0:
            return []
        clauses = self._where_clauses(filter)
        with self.engine.connect() as conn:
            rows = conn.execute(select(evidence_chunks).where(and_(*clauses))).mappings().all()
        if not rows:
            return []
        q = np.asarray(self.embedding_function.embed_query(query), dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            return []
        vecs = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        norms = np.linalg.norm(vecs, axis=1)
        denom = np.where(norms == 0.0, 1.0, norms * q_norm)
        sims = (vecs @ q) / denom
        sims = np.where(norms == 0.0, -1.0, sims)
        top_idx = np.argsort(-sims, kind="stable")[:k]
        return [Document(page_content=rows[i]["text"], metadata=_row_to_metadata(rows[i])) for i in top_idx]

    def delete_collection(self) -> None:
        with self.engine.begin() as conn:
            conn.execute(delete(evidence_chunks).where(evidence_chunks.c.collection == self.collection_name))
