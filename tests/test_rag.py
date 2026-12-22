"""Milestone 3 verification tests: Prefect RAG ETL, ChromaDB retrieval, and Recall@k/MRR benchmark."""

from __future__ import annotations

from pathlib import Path

from pipelines.rag_etl import run_rag_etl
from rag.evaluate_rag import evaluate_rag
from rag.retriever import GodotRAGRetriever


def test_prefect_rag_etl_and_retrieval(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma_test"
    stats = run_rag_etl(
        source="seed",
        persist_dir=str(chroma_dir),
        collection_name="godot4_test",
        embedding_backend="deterministic",
    )
    assert stats["source_documents"] == 18
    assert stats["indexed_chunks"] >= 45
    assert stats["total_collection_count"] == stats["indexed_chunks"]

    retriever = GodotRAGRetriever(
        persist_dir=str(chroma_dir),
        collection_name="godot4_test",
        embedding_backend="deterministic",
    )

    # Check CharacterBody2D.move_and_slide ranks top-3
    cb_docs = retriever.search("CharacterBody2D move_and_slide velocity", top_k=3)
    assert any(d.class_name == "CharacterBody2D" for d in cb_docs)
    assert all(d.source_url.startswith("https://docs.godotengine.org") for d in cb_docs)

    # Check Timer.timeout ranks top-3
    timer_docs = retriever.search("Timer timeout signal wait_time", top_k=3)
    assert any(d.class_name == "Timer" for d in timer_docs)

    # Check Area2D.body_entered ranks top-3
    area_docs = retriever.search("Area2D body_entered overlap", top_k=3)
    assert any(d.class_name == "Area2D" for d in area_docs)

    # Check filtered search
    filtered = retriever.search("flip_h", top_k=2, class_filter="Sprite2D")
    assert len(filtered) >= 1
    assert all(d.class_name == "Sprite2D" for d in filtered)

    # Run 20-question benchmark
    eval_report = evaluate_rag(retriever, top_k=5)
    assert eval_report["recall_at_3"] >= 0.90
    assert eval_report["mrr"] >= 0.85
