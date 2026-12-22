"""Prefect ETL Flow: Extract Godot 4 XML/Markdown docs, chunk semantically, and index into ChromaDB."""

from __future__ import annotations

import logging
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import chromadb
import httpx
from prefect import flow, task

from rag.embeddings import get_embedding_function

logger = logging.getLogger(__name__)

SEED_DOCS_DIR = Path(__file__).resolve().parent.parent / "rag" / "seed_docs"
DEFAULT_CHROMA_DIR = Path(__file__).resolve().parent.parent / "rag" / "chroma_db"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com/godotengine/godot/master/doc/classes"

CORE_GODOT4_CLASSES = [
    "CharacterBody2D",
    "RigidBody2D",
    "Area2D",
    "CollisionShape2D",
    "Sprite2D",
    "AnimatedSprite2D",
    "Camera2D",
    "Timer",
    "Control",
    "CanvasLayer",
    "RichTextLabel",
    "Button",
    "AnimationPlayer",
    "AudioStreamPlayer2D",
    "Node2D",
    "Signal",
    "Input",
]


def _clean_bbcode(text: str) -> str:
    cleaned = re.sub(r"\[(?:method|member|signal|param|constant|enum|code)\s+([^\]]+)\]", r"\1", text)
    cleaned = re.sub(r"\[/?[a-z_]+\]", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _official_doc_url(class_name: str) -> str:
    if class_name == "GDScript_4_Migration_CheatSheet":
        return "https://docs.godotengine.org/en/stable/tutorials/migrating/upgrading_to_godot_4.html"
    return f"https://docs.godotengine.org/en/stable/classes/class_{class_name.lower()}.html"


@task(name="extract_godot_docs")
def extract_godot_docs(
    source: str = "seed",
    seed_dir: str | None = None,
    classes: list[str] | None = None,
) -> list[dict[str, str]]:
    """Load Godot 4 XML/Markdown docs from local seed corpus or GitHub official repo."""
    target_dir = Path(seed_dir) if seed_dir else SEED_DOCS_DIR
    raw_docs: list[dict[str, str]] = []

    if source == "github":
        cls_list = classes or CORE_GODOT4_CLASSES
        with httpx.Client(timeout=15.0) as client:
            for cls_name in cls_list:
                url = f"{GITHUB_RAW_BASE}/{cls_name}.xml"
                try:
                    resp = client.get(url)
                    if resp.status_code == 200 and "<class" in resp.text:
                        raw_docs.append(
                            {
                                "filename": f"{cls_name}.xml",
                                "format": "xml",
                                "content": resp.text,
                            }
                        )
                except httpx.HTTPError as exc:
                    logger.warning("GitHub fetch failed for %s: %s", cls_name, exc)

    if not raw_docs:
        for file_path in sorted(target_dir.iterdir()):
            if file_path.suffix.lower() in (".xml", ".md"):
                raw_docs.append(
                    {
                        "filename": file_path.name,
                        "format": file_path.suffix.lower().lstrip("."),
                        "content": file_path.read_text(encoding="utf-8"),
                    }
                )
    return raw_docs


@task(name="clean_and_chunk_docs")
def clean_and_chunk_docs(raw_docs: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Parse Godot XML class references and Markdown guides into metadata-rich semantic chunks."""
    chunks: list[dict[str, Any]] = []

    for doc in raw_docs:
        fmt = doc["format"]
        content = doc["content"]
        stem = Path(doc["filename"]).stem

        if fmt == "xml":
            root = ET.fromstring(content)
            cls_name = root.attrib.get("name", stem)
            inherits = root.attrib.get("inherits", "")
            doc_url = _official_doc_url(cls_name)

            brief = _clean_bbcode(root.findtext("brief_description") or "")
            desc = _clean_bbcode(root.findtext("description") or "")
            overview_text = f"Godot 4 Class: {cls_name} (inherits {inherits}). {brief} {desc}".strip()
            chunks.append(
                {
                    "id": f"{cls_name}__overview",
                    "text": overview_text,
                    "metadata": {
                        "class_name": cls_name,
                        "section": "overview",
                        "godot_version": "4.3",
                        "source_url": doc_url,
                        "license": "CC-BY-3.0",
                    },
                }
            )

            members_el = root.find("members")
            if members_el is not None:
                member_lines: list[str] = []
                for m in members_el.findall("member"):
                    m_name = m.attrib.get("name", "")
                    m_type = m.attrib.get("type", "Variant")
                    m_desc = _clean_bbcode(m.text or "")
                    member_lines.append(f"{cls_name}.{m_name} ({m_type}): {m_desc}")
                if member_lines:
                    chunks.append(
                        {
                            "id": f"{cls_name}__members",
                            "text": f"{cls_name} properties/members:\n" + "\n".join(member_lines),
                            "metadata": {
                                "class_name": cls_name,
                                "section": "members",
                                "godot_version": "4.3",
                                "source_url": doc_url,
                                "license": "CC-BY-3.0",
                            },
                        }
                    )

            methods_el = root.find("methods")
            if methods_el is not None:
                for method in methods_el.findall("method"):
                    m_name = method.attrib.get("name", "")
                    m_desc = _clean_bbcode(method.findtext("description") or "")
                    chunks.append(
                        {
                            "id": f"{cls_name}__method__{m_name}",
                            "text": f"{cls_name}.{m_name}(): {m_desc}",
                            "metadata": {
                                "class_name": cls_name,
                                "section": f"method:{m_name}",
                                "godot_version": "4.3",
                                "source_url": doc_url,
                                "license": "CC-BY-3.0",
                            },
                        }
                    )

            signals_el = root.find("signals")
            if signals_el is not None:
                for sig in signals_el.findall("signal"):
                    s_name = sig.attrib.get("name", "")
                    s_desc = _clean_bbcode(sig.findtext("description") or "")
                    chunks.append(
                        {
                            "id": f"{cls_name}__signal__{s_name}",
                            "text": f"{cls_name} signal {s_name}: {s_desc}",
                            "metadata": {
                                "class_name": cls_name,
                                "section": f"signal:{s_name}",
                                "godot_version": "4.3",
                                "source_url": doc_url,
                                "license": "CC-BY-3.0",
                            },
                        }
                    )
        else:
            # Markdown guide chunked by ## headings; preserve explicit Source URL when present
            src_match = re.search(r"^Source:\s*(https?://\S+)", content, flags=re.M)
            doc_url = src_match.group(1).strip() if src_match else _official_doc_url(stem)
            guide_label = stem.replace("_", " ")
            sections = re.split(r"(?=^##\s+)", content, flags=re.MULTILINE)
            for idx, sec in enumerate(sections):
                cleaned = sec.strip()
                if not cleaned:
                    continue
                first_line = cleaned.splitlines()[0].lstrip("#").strip()
                chunks.append(
                    {
                        "id": f"{stem}__sec_{idx}",
                        "text": f"{guide_label} — {first_line}\n{cleaned}",
                        "metadata": {
                            "class_name": stem,
                            "section": first_line[:60],
                            "godot_version": "4.3",
                            "source_url": doc_url,
                            "license": "CC-BY-3.0",
                        },
                    }
                )

    return chunks


@task(name="embed_and_index")
def embed_and_index(
    chunks: list[dict[str, Any]],
    persist_dir: str | None = None,
    collection_name: str = "godot4_docs",
    embedding_backend: str | None = None,
) -> dict[str, Any]:
    """Embed chunks locally and upsert into persistent ChromaDB collection."""
    db_path = Path(persist_dir or os.getenv("CHROMA_PERSIST_DIR", str(DEFAULT_CHROMA_DIR)))
    db_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(db_path))
    ef = get_embedding_function(embedding_backend)
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    ids = [c["id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    return {
        "persist_dir": str(db_path),
        "collection_name": collection_name,
        "indexed_chunks": len(chunks),
        "total_collection_count": collection.count(),
    }


@flow(name="godot4-rag-etl")
def run_rag_etl(
    source: str = "seed",
    persist_dir: str | None = None,
    collection_name: str = "godot4_docs",
    embedding_backend: str | None = None,
) -> dict[str, Any]:
    """Run the full Prefect Godot 4 documentation ETL pipeline."""
    raw_docs = extract_godot_docs(source=source)
    chunks = clean_and_chunk_docs(raw_docs)
    stats = embed_and_index(
        chunks=chunks,
        persist_dir=persist_dir,
        collection_name=collection_name,
        embedding_backend=embedding_backend,
    )
    stats["source_documents"] = len(raw_docs)
    return stats


if __name__ == "__main__":
    result = run_rag_etl(source="seed")
    print("Prefect RAG ETL completed:", result)
