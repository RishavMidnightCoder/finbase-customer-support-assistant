"""Clean extracted page text without losing headings, numbers or table rows."""
import re

from app.services.document_loader import load_all

# The rupee sign is extracted as "I" or a black square in these PDFs
RUPEE = re.compile(r"(?<![A-Z0-9])[I\u25a0](?=\d)")
TOC_LINE = re.compile(r"^\s*•\s*\[Section .*\]\(#section-\d+\)\s*$")
COLUMN_GAP = re.compile(r"(?<=\S) {3,}(?=\S)")


def clean_text(text: str) -> str:
    lines = []
    for line in RUPEE.sub("₹", text).splitlines():
        if TOC_LINE.match(line) or line.strip() == "Table of Contents":
            continue
        line = COLUMN_GAP.sub(" | ", line.strip())  # keep table columns apart
        line = re.sub(r" {2,}", " ", line)
        lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def preprocess(pages: list[dict]) -> list[dict]:
    return [{**page, "text": clean_text(page["text"])} for page in pages]


if __name__ == "__main__":
    pages = preprocess(load_all())
    print(f"Loaded and cleaned {len(pages)} pages")
    sample = next(
        p for p in pages
        if p["metadata"]["source"] == "sample_5.pdf" and "Section 6.2" in p["text"]
    )
    print(sample["metadata"])
    start = sample["text"].index("Section 6.2")
    print(sample["text"][start:start + 500])