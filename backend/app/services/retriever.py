"""Fetch relevant chunks and drop the ones that are clearly off-topic."""
from app.services.vector_store import search

TOP_K = 5
# Cosine distance. Near-topic questions can pass, so the LLM prompt must also refuse.
MAX_DISTANCE = 0.6


def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    question = " ".join(question.split())
    if not question:
        return []
    return [hit for hit in search(question, top_k) if hit["distance"] <= MAX_DISTANCE]


if __name__ == "__main__":
    for question in (
        "What is the foreclosure charge if I close my loan within 18 months?",
        "What is the UPI limit after resetting my PIN?",
        "Who won the cricket world cup?",
    ):
        hits = retrieve(question)
        print(f"\n{question} -> {len(hits)} chunks")
        for hit in hits:
            meta = hit["metadata"]
            print(f"  {hit['distance']:.3f} | {meta['source']} p{meta['page']} | {meta['section'][:60]}")