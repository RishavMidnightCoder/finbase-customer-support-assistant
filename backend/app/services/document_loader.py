"""Load the FinBase PDFs into one record per page."""
from pathlib import Path

import pymupdf

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

CATEGORIES = {
    "sample_1.pdf": "fixed_deposits_wealth",
    "sample_2.pdf": "payments_upi",
    "sample_3.pdf": "credit_cards",
    "sample_4.pdf": "savings_banking",
    "sample_5.pdf": "personal_loans",
    "sample_6.pdf": "kyc_security",
}


def load_pdf(path: Path) -> list[dict]:
    with pymupdf.open(path) as doc:
        return [
            {
                # sort=True reads in visual order, which keeps table rows together
                "text": page.get_text("text", sort=True),
                "metadata": {
                    "source": path.name,
                    "page": number,
                    "category": CATEGORIES[path.name],
                },
            }
            for number, page in enumerate(doc, start=1)
        ]


def load_all(data_dir: Path = DATA_DIR) -> list[dict]:
    missing = [name for name in CATEGORIES if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing PDFs in {data_dir}: {', '.join(missing)}")
    return [page for name in CATEGORIES for page in load_pdf(data_dir / name)]