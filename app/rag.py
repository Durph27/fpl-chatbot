"""Index local FPL rules and strategy Markdown in a persistent Chroma collection."""

import hashlib
import re
from pathlib import Path
from threading import Lock
from typing import Any

import chromadb

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
KNOWLEDGE_DIR = DATA_DIR / "knowledge"
CHROMA_DB_DIR = DATA_DIR / "chroma_db"
CORPUS_HASH_FILE = CHROMA_DB_DIR / "corpus_sha256.txt"
COLLECTION_NAME = "fpl_knowledge_base"
RULES_CATEGORY = "fpl_rules_and_strategy"
_INDEX_LOCK = Lock()


def collect_all_knowledge_chunks() -> list[dict[str, Any]]:
    chunks = []
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        sections = re.split(r"(?m)^##\s+", path.read_text(encoding="utf-8").strip())
        for index, section in enumerate(sections):
            content = section.strip()
            if not content:
                continue
            title = content.splitlines()[0].lstrip("#").strip()
            chunks.append(
                {
                    "id": f"md::{path.name}::{index}",
                    "text": content if content.startswith("#") else f"## {content}",
                    "metadata": {
                        "source": f"data/knowledge/{path.name}",
                        "category": RULES_CATEGORY,
                        "title": title,
                    },
                }
            )
    return chunks


def _compute_files_signature() -> str:
    hasher = hashlib.sha256(b"fpl-rules-markdown-v1\0")
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        hasher.update(path.name.encode("utf-8") + b"\0")
        hasher.update(hashlib.sha256(path.read_bytes()).digest())
    return hasher.hexdigest()


def get_chroma_collection(force_rebuild: bool = False) -> chromadb.Collection:
    """Replace outdated embeddings when the local Markdown corpus changes."""
    with _INDEX_LOCK:
        client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
        options = {"name": COLLECTION_NAME, "metadata": {"hnsw:space": "cosine"}}
        collection = client.get_or_create_collection(**options)
        current_sig = _compute_files_signature()
        saved_sig = (
            CORPUS_HASH_FILE.read_text(encoding="utf-8").strip()
            if CORPUS_HASH_FILE.exists()
            else ""
        )
        if not force_rebuild and saved_sig == current_sig and collection.count():
            return collection

        # Remove the old signature before indexing so an interrupted rebuild is retried.
        CORPUS_HASH_FILE.unlink(missing_ok=True)
        if collection.count():
            client.delete_collection(name=COLLECTION_NAME)
            collection = client.get_or_create_collection(**options)
        chunks = collect_all_knowledge_chunks()
        for start in range(0, len(chunks), 200):
            batch = chunks[start : start + 200]
            collection.upsert(
                ids=[chunk["id"] for chunk in batch],
                documents=[chunk["text"] for chunk in batch],
                metadatas=[chunk["metadata"] for chunk in batch],
            )
        CORPUS_HASH_FILE.write_text(current_sig, encoding="utf-8")
        print(
            f"  [RAG] Indexed {len(chunks)} Markdown chunks from {KNOWLEDGE_DIR.name}."
        )
        return collection


def retrieve_fpl_knowledge(query: str, top_k: int = 5) -> dict[str, Any]:
    """Search the local FPL rules and strategy documents."""
    collection = get_chroma_collection()
    total_docs = collection.count()
    results = []
    if total_docs:
        response = collection.query(
            query_texts=[query],
            n_results=min(max(1, int(top_k)), 10, total_docs),
        )
        for doc_id, content, meta, distance in zip(
            response["ids"][0],
            response["documents"][0],
            response["metadatas"][0],
            response["distances"][0],
        ):
            results.append(
                {
                    "id": doc_id,
                    "title": meta["title"],
                    "category": meta["category"],
                    "source": meta["source"],
                    "similarity_score": round(max(0.0, 1.0 - distance), 4),
                    "content": content,
                }
            )
    return {
        "query": query,
        "vector_db": f"ChromaDB PersistentClient ({CHROMA_DB_DIR.name})",
        "total_indexed_chunks": total_docs,
        "results": results,
    }


if __name__ == "__main__":
    get_chroma_collection(force_rebuild=True)
