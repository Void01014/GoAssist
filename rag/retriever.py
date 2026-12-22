"""ChromaDB-backed Godot 4 documentation retriever."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb

from agents.schemas import RAGDocument
from rag.embeddings import get_embedding_function

DEFAULT_CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"


class GodotRAGRetriever:
    """Queries the ChromaDB Godot 4 corpus and auto-seeds if empty."""

    def __init__(
        self,
        persist_dir: str | None = None,
        collection_name: str = "godot4_docs",
        embedding_backend: str | None = None,
    ) -> None:
        self.persist_dir = Path(
            persist_dir or os.getenv("CHROMA_PERSIST_DIR", str(DEFAULT_CHROMA_DIR))
        )
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_backend = embedding_backend
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._ef = get_embedding_function(embedding_backend)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )
        if self._collection.count() == 0:
            self._auto_seed()

    def _auto_seed(self) -> None:
        from pipelines.rag_etl import clean_and_chunk_docs, extract_godot_docs

        raw_docs = extract_godot_docs.fn(source="seed")
        chunks = clean_and_chunk_docs.fn(raw_docs)
        self._collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
        )

    def count(self) -> int:
        return int(self._collection.count())

    def search(
        self,
        query: str,
        top_k: int = 4,
        class_filter: str | None = None,
    ) -> list[RAGDocument]:
        where: dict[str, Any] | None = {"class_name": class_filter} if class_filter else None
        results = self._collection.query(
            query_texts=[query],
            n_results=max(1, min(top_k, max(1, self._collection.count()))),
            where=where,
        )

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        output: list[RAGDocument] = []
        for idx, doc_id in enumerate(ids):
            meta = metas[idx] if idx < len(metas) and metas[idx] else {}
            dist = float(dists[idx]) if idx < len(dists) else 1.0
            similarity = max(0.0, min(1.0, 1.0 - dist))
            output.append(
                RAGDocument(
                    doc_id=str(doc_id),
                    class_name=str(meta.get("class_name", "Unknown")),
                    section=str(meta.get("section", "overview")),
                    godot_version=str(meta.get("godot_version", "4.3")),
                    source_url=str(meta.get("source_url", "")),
                    content=str(docs[idx]) if idx < len(docs) else "",
                    score=round(similarity, 4),
                )
            )
        return output


@lru_cache(maxsize=1)
def get_default_retriever() -> GodotRAGRetriever:
    return GodotRAGRetriever()


def search_godot4_docs(
    query: str,
    top_k: int = 4,
    class_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Functional wrapper for LangGraph Architecte and MCP Server."""
    retriever = get_default_retriever()
    return [doc.model_dump() for doc in retriever.search(query, top_k=top_k, class_filter=class_filter)]
