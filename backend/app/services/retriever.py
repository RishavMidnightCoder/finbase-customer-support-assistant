"""Hybrid retrieval: meaning-based (vector) plus keyword (BM25) search."""
import math
import re
from collections import Counter
from functools import lru_cache
from itertools import zip_longest

from app.services.chunking import chunk_pages
from app.services.document_loader import load_all
from app.services.preprocessing import preprocess
from app.services.vector_store import search

TOP_K = 6
CANDIDATES = 10
# Cosine distance. Near-topic questions can pass, so the LLM prompt must also refuse.
MAX_DISTANCE = 0.6
STOPWORDS = set("a an the is are was be on of for to in my i what how does do can if it and or with at".split())


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+(?:[.,+][0-9]+)*", text.lower())
    return [w.rstrip("s") if len(w) > 3 else w for w in words if w not in STOPWORDS]


@lru_cache(maxsize=1)
def keyword_index():
    chunks = chunk_pages(preprocess(load_all()))
    counts = [Counter(tokenize(c["text"])) for c in chunks]
    document_frequency = Counter(word for count in counts for word in count)
    average = sum(sum(c.values()) for c in counts) / len(counts)
    return chunks, counts, document_frequency, average


def keyword_search(query: str, limit: int = CANDIDATES) -> list[dict]:
    """Standard BM25 ranking."""
    chunks, counts, document_frequency, average = keyword_index()
    words, total, scored = set(tokenize(query)), len(chunks), []
    for chunk, count in zip(chunks, counts):
        length = sum(count.values())
        score = sum(
            math.log(1 + (total - document_frequency[w] + 0.5) / (document_frequency[w] + 0.5))
            * count[w] * 2.5 / (count[w] + 1.5 * (0.25 + 0.75 * length / average))
            for w in words if count[w]
        )
        if score:
            scored.append((score, chunk))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [{**chunk, "distance": None} for _, chunk in scored[:limit]]


def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    question = " ".join(question.split())
    if not question:
        return []
    vector_hits = [h for h in search(question, CANDIDATES) if h["distance"] <= MAX_DISTANCE]
    if not vector_hits:
        return []  # off-topic: do not let a shared word bring chunks back

    # Take turns between the two rankings, so each one's best results are kept
    merged = {}
    for pair in zip_longest(vector_hits, keyword_search(question)):
        for hit in pair:
            if hit:
                merged.setdefault(hit["text"], hit)
    return list(merged.values())[:top_k]


if __name__ == "__main__":
    for question in (
        "What is the annual fee on the Metal credit card?",
        "What is the UPI limit after resetting my PIN?",
        "Who won the cricket world cup?",
    ):
        hits = retrieve(question)
        print(f"\n{question} -> {len(hits)} chunks")
        for hit in hits:
            meta = hit["metadata"]
            print(f"  {meta['source']} p{meta['page']} | {meta['section'][:60]}")