"""Split cleaned pages into section-aware chunks and collapse repeated FAQs."""
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.services.document_loader import load_all
from app.services.preprocessing import preprocess

SECTION = re.compile(r"^Section \d+(?:\.\d+)?:.*")
FAQ = re.compile(r"^(Q\d{3}):\s*(.*)")
# "(Operational case 7)", "(Wealth product query 7)" and similar, which may wrap
CASE_TAG = re.compile(r"\s*\([^()]*?(?:case|query|inquiry)\s*\d+\)")
# The answer ends at the clause reference; the bullets after it are internal codes
TRAILER = re.compile(r"\s*\[Reference\s[^\]]*?Clause\s+([A-Z-]+\d+)\].*", re.S)

splitter = RecursiveCharacterTextSplitter(chunk_size=1100, chunk_overlap=150)


def split_blocks(pages: list[dict]) -> list[dict]:
    """Group lines under their section heading or FAQ question, across page breaks."""
    blocks, section, current, source = [], "Introduction", None, None
    for page in pages:
        meta = page["metadata"]
        if meta["source"] != source:
            source, section, current = meta["source"], "Introduction", None
        for line in page["text"].splitlines():
            is_section, faq = SECTION.match(line), FAQ.match(line)
            if is_section:
                section = line
            if current is None or is_section or faq:
                current = {
                    "lines": [],
                    "metadata": {**meta, "section": section, "faq_id": faq[1] if faq else ""},
                }
                blocks.append(current)
            current["lines"].append(line)
    return blocks


def clean_faq(text: str) -> tuple[str, str]:
    """Return the question and answer only, plus the clause code."""
    match = TRAILER.search(text)
    clause = match[1] if match else ""
    return CASE_TAG.sub("", TRAILER.sub("", text)).strip(), clause


def chunk_pages(pages: list[dict]) -> list[dict]:
    chunks, seen = [], set()
    for block in split_blocks(pages):
        meta = block["metadata"]
        text = "\n".join(block["lines"]).strip()
        if meta["faq_id"]:
            text, clause = clean_faq(text)
            # Compare without the FAQ number and line wrapping
            key = meta["source"] + "".join(text.split(":", 1)[1].split()).lower()
            if key in seen:
                continue
            seen.add(key)
            meta = {**meta, "clause": clause}
        for part in splitter.split_text(text):
            if len(part) <= len(meta["section"]):
                continue  # a heading with no content
            chunks.append({
                "id": f"{meta['source']}-{len(chunks):04d}",
                # the heading travels with every piece so it can be searched
                "text": part if part.startswith(meta["section"]) or meta["faq_id"]
                        else f"{meta['section']}\n{part}",
                "metadata": dict(meta),
            })
    return chunks


if __name__ == "__main__":
    chunks = chunk_pages(preprocess(load_all()))
    print(f"Created {len(chunks)} chunks ({sum(bool(c['metadata']['faq_id']) for c in chunks)} from FAQs)")
    for c in chunks:
        if c["metadata"]["source"] == "sample_5.pdf" and "6.2" in c["metadata"]["section"]:
            print(c["metadata"])
            print(c["text"])
            break