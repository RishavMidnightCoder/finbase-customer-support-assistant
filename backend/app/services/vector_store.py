"""Persist chunk embeddings in ChromaDB and search them."""
import hashlib
import json
from pathlib import Path

import chromadb

from app.services.chunking import chunk_pages
from app.services.document_loader import load_all
from app.services.embeddings import MODEL_NAME, get_embedding_function
from app.services.preprocessing import preprocess

STORE_DIR = Path(__file__).resolve().parents[2] / "vector_store"
COLLECTION = "finbase"


def get_client():
    return chromadb.PersistentClient(path=str(STORE_DIR))


def build_index() -> int:
    """Index the chunks. Does nothing if they have not changed since last time."""
    chunks = chunk_pages(preprocess(load_all()))
    fingerprint = hashlib.sha256(
        json.dumps([MODEL_NAME, chunks], sort_keys=True).encode()
    ).hexdigest()

    client = get_client()
    collection = client.get_or_create_collection(
        COLLECTION, embedding_function=get_embedding_function()
    )
    stored = (collection.metadata or {}).get("fingerprint")
    if stored == fingerprint and collection.count() == len(chunks):
        return collection.count()

    client.delete_collection(COLLECTION)
    collection = client.create_collection(
        COLLECTION,
        embedding_function=get_embedding_function(),
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"fingerprint": fingerprint},
    )
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )
    return collection.count()


def search(query: str, top_k: int = 4) -> list[dict]:
    """Return the closest chunks. A smaller distance means a closer match."""
    collection = get_client().get_collection(
        COLLECTION, embedding_function=get_embedding_function()
    )
    result = collection.query(query_texts=[query], n_results=top_k)
    return [
        {"text": text, "metadata": meta, "distance": distance}
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


if __name__ == "__main__":
    print(f"Indexed chunks: {build_index()}")
    for question in (
        "What is the foreclosure charge on a personal loan?",
        "How long does a failed UPI refund take?",
        "Which documents are needed for Video KYC?",
        "Does FinBase offer a 30-year home loan?",
    ):
        print(f"\n{question}")
        for hit in search(question, top_k=3):
            meta = hit["metadata"]
            print(f"  {hit['distance']:.3f} | {meta['source']} p{meta['page']} | {meta['section'][:60]}")