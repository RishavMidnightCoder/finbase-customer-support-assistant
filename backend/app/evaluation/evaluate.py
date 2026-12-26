"""Measure retrieval and answer quality.  Run: python -m app.evaluation.evaluate"""
import json
import re
import time
from pathlib import Path

from app.services.chunking import chunk_pages
from app.services.document_loader import load_all
from app.services.llm_service import answer_question
from app.services.preprocessing import preprocess
from app.services.retriever import TOP_K, retrieve

HERE = Path(__file__).parent
PAUSE_SECONDS = 20  # keeps the run under the free tier token limit


def squash(text: str) -> str:
    """Ignore spacing and case when comparing figures."""
    return re.sub(r"\s+", "", text).lower()


def contains(text: str, value: str) -> bool:
    """Match whole numbers only, so "1" does not match inside "10"."""
    value = squash(value)
    text = squash(re.sub(r"\[\d+\]", "", text))  # citation numbers are not facts
    if value[0].isdigit():
        zeros = "0*" if "." in value else r"(?:\.0+)?"  # 1.5 equals 1.50
        return re.search(rf"(?<![\d.,]){re.escape(value)}{zeros}(?!\d|,\d|\.\d)", text) is not None
    return value in text


def is_relevant(chunk: dict, case: dict) -> bool:
    return (chunk["metadata"]["source"] == case["source"]
            and squash(case["evidence"]) in squash(chunk["text"]))


def retrieval_scores(case: dict, chunks: list[dict]) -> dict:
    flags = [is_relevant(hit, case) for hit in retrieve(case["question"])]
    total = sum(is_relevant(c, case) for c in chunks)
    first = next((rank for rank, ok in enumerate(flags, 1) if ok), 0)
    return {
        "precision": sum(flags) / len(flags) if flags else 0.0,
        "recall": sum(flags) / total if total else 0.0,
        "reciprocal_rank": 1 / first if first else 0.0,
    }


def mean(values: list) -> float:
    return round(sum(values) / len(values), 3) if values else 0.0


def main() -> None:
    cases = json.loads((HERE / "test_questions.json").read_text(encoding="utf-8"))
    chunks = chunk_pages(preprocess(load_all()))
    results = []
    for number, case in enumerate(cases, 1):
        response = answer_question(case["question"], case.get("history"))
        row = {"question": case["question"], "answer": response["answer"],
               "sources": [s["document"] for s in response["sources"]]}
        if case["source"] is None:
            row["type"] = "unanswerable"
            row["passed"] = not response["grounded"]
        else:
            row["type"] = "answerable"
            row["correct"] = response["grounded"] and all(
                contains(response["answer"], v) for v in case["must_include"])
            row["cited_right"] = case["source"] in row["sources"]
            row["passed"] = row["correct"] and row["cited_right"]
            if case["evidence"]:
                row.update(retrieval_scores(case, chunks))
        results.append(row)
        print(f"{number:2}/{len(cases)} {'PASS' if row['passed'] else 'FAIL'}  {case['question']}")
        if number < len(cases):
            time.sleep(PAUSE_SECONDS)

    answerable = [r for r in results if r["type"] == "answerable"]
    scored = [r for r in answerable if "precision" in r]
    refused = [r for r in results if r["type"] == "unanswerable"]
    summary = {
        "questions": len(results),
        "chunks_indexed": len(chunks),
        f"precision@{TOP_K}": mean([r["precision"] for r in scored]),
        f"recall@{TOP_K}": mean([r["recall"] for r in scored]),
        "mrr": mean([r["reciprocal_rank"] for r in scored]),
        "answer_correctness": mean([r["correct"] for r in answerable]),
        "citation_accuracy": mean([r["cited_right"] for r in answerable]),
        "correct_refusals": mean([r["passed"] for r in refused]),
    }
    (HERE / "results.json").write_text(
        json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()