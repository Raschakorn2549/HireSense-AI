"""Step 2.1 robustness pass — does PDF-to-lines survive real resumes we did not design?

Input : dataset/raw/external/kaggle-resume/data/data/*/*.pdf  (CC0, git-ignored, real people)
Output: experiments/03-extraction/output/kaggle-robustness.json   AGGREGATES ONLY

No resume text is written or printed. The one exception is the list of unrecognised
heading candidates, and only those that appear in at least MIN_DOCS_FOR_HEADING different
resumes — a line that many resumes share is a generic heading, not personal data.

Run from the project root:
    .venv/Scripts/python.exe -I -X utf8 experiments/03-extraction/kaggle_robustness.py
"""

from __future__ import annotations

import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hiresense.pdf_text import extract, heading_section  # noqa: E402

KAGGLE = ROOT / "dataset" / "raw" / "external" / "kaggle-resume" / "data" / "data"
OUT = Path(__file__).parent / "output" / "kaggle-robustness.json"
MIN_DOCS_FOR_HEADING = 25
MAIN_SECTIONS = ("summary", "skills", "experience", "education")
# A heading-like line: short, starts with a capital, no sentence punctuation, no digits.
_HEADING_LIKE = re.compile(r"^[A-Z][A-Za-z&/ ]{2,40}$")


def pct(part: int, whole: int) -> float:
    return round(100 * part / whole, 1) if whole else 0.0


def main() -> None:
    pdfs = sorted(KAGGLE.glob("*/*.pdf"))
    if not pdfs:
        sys.exit(f"no PDFs under {KAGGLE}")
    failures: Counter[str] = Counter()
    empty = 0
    seconds: list[float] = []
    line_counts: list[int] = []
    has_section: Counter[str] = Counter()
    all_main = 0
    no_heading = 0
    hidden_docs: Counter[str] = Counter()
    hidden_chars: Counter[str] = Counter()
    heading_candidates: Counter[str] = Counter()   # counted once per document
    by_category: dict[str, Counter[str]] = {}

    for n, pdf in enumerate(pdfs, start=1):
        category = pdf.parent.name
        cat = by_category.setdefault(category, Counter())
        cat["docs"] += 1
        start = time.perf_counter()
        try:
            resume = extract(pdf)
        except Exception as exc:  # noqa: BLE001 — counting crashes is the point
            failures[type(exc).__name__] += 1
            cat["failed"] += 1
            continue
        seconds.append(time.perf_counter() - start)
        if not resume.lines:
            empty += 1
            cat["empty"] += 1
            continue
        line_counts.append(len(resume.lines))
        sections = set(resume.sections())
        for s in sections:
            has_section[s] += 1
        if sections <= {"header"}:
            no_heading += 1
            cat["no_heading"] += 1
        if all(s in sections for s in MAIN_SECTIONS):
            all_main += 1
            cat["all_main"] += 1
        for reason in {h.reason for h in resume.hidden}:
            hidden_docs[reason] += 1
        for h in resume.hidden:
            hidden_chars[h.reason] += len(h.text.replace(" ", ""))
        heading_candidates.update({line.text.strip().rstrip(":") for line in resume.lines
                                   if heading_section(line.text) is None and _HEADING_LIKE.match(line.text)})
        if n % 250 == 0:
            print(f"  {n}/{len(pdfs)}", flush=True)

    ok = len(seconds)
    total = len(pdfs)
    result = {
        "source": "Kaggle snehaanbhawal/resume-dataset (CC0), zip sha256 b12c4ab3...6b2b7aa4",
        "extractor": "hiresense.pdf_text.extract (pypdfium2, char level)",
        "documents": total,
        "failed_to_open": dict(failures),
        "empty_text": empty,
        "seconds_per_doc": {"median": round(statistics.median(seconds), 3),
                            "p90": round(sorted(seconds)[int(ok * 0.9)], 3),
                            "max": round(max(seconds), 3)},
        "lines_per_doc": {"median": statistics.median(line_counts),
                          "p10": sorted(line_counts)[len(line_counts) // 10],
                          "p90": sorted(line_counts)[len(line_counts) * 9 // 10]},
        "pct_docs_with_section": {s: pct(has_section[s], ok) for s in sorted(has_section)},
        "pct_docs_with_all_main_sections": pct(all_main, ok),
        "main_sections": list(MAIN_SECTIONS),
        "docs_with_no_heading_found": no_heading,
        "hidden_text": {"docs": dict(hidden_docs), "chars": dict(hidden_chars)},
        "unrecognised_heading_candidates": {
            name: count for name, count in heading_candidates.most_common()
            if count >= MIN_DOCS_FOR_HEADING},
        "by_category": {c: {"docs": v["docs"],
                            "pct_all_main": pct(v["all_main"], v["docs"] - v["failed"] - v["empty"]),
                            "no_heading": v["no_heading"], "failed": v["failed"], "empty": v["empty"]}
                        for c, v in sorted(by_category.items())},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in result.items() if k != "by_category"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
