"""Experiment 02 — how realistic are our synthetic resumes?

Compares our generated resumes (smoke + Tier B, read back from the PDFs) with
5,029 real IT resumes from the Mehyaar dataset, and re-checks the inter-annotator
agreement CareerCorpus reports.

Privacy: the external files contain real people's resumes. This script writes
AGGREGATE STATISTICS ONLY — no resume text, no names, no e-mail addresses.
The external data stays in dataset/raw/ (git-ignored). See docs/archive/v1/02 §2.3.

Run from the project root:
    .venv/Scripts/python.exe -I -X utf8 experiments/02-realism-check/run.py
"""

from __future__ import annotations

import json
import re
import statistics as st
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import resumegen as g  # noqa: E402

OUT = Path(__file__).parent / "results.json"
MEHYAAR = ROOT / "dataset/raw/external/mehyaar/extracted"
CAREERCORPUS = ROOT / "dataset/raw/external/careercorpus/CareerCorpus.xlsx"

# Fields real resumes often carry that matter for fairness (protected or sensitive
# characteristics). Our synthetic resumes contain none of them by design.
SENSITIVE = {
    "date of birth / age": r"\b(date of birth|d\.?o\.?b\.?|age\s*:)",
    "gender / sex": r"\b(gender|sex)\s*:",
    "marital status": r"\bmarital status\b",
    "nationality": r"\bnationality\b",
    "religion": r"\breligion\b",
    "father's name": r"\bfather'?s name\b",
    "photo mention": r"\bphoto(graph)?\b",
}
# Common technical terms our taxonomy 0.1 does not know yet (candidates for v1).
MISSING_TERM_CANDIDATES = {
    "C (language)": r"(?<![\w#+])C(?![\w#+])(?=\s*(,|/|\||and|\+\+|programming|language))",
    "C++": r"C\+\+", "MS Office": r"\bms[- ]?office\b|\bmicrosoft office\b", "AutoCAD": r"\bautocad\b",
    "MATLAB": r"\bmatlab\b", "Oracle": r"\boracle\b", "SAP": r"\bsap\b", "Android": r"\bandroid\b",
    ".NET": r"\.net\b|\basp\.net\b", "jQuery": r"\bjquery\b", "Bootstrap": r"\bbootstrap\b",
    "Photoshop": r"\bphotoshop\b", "Networking": r"\bnetworking\b", "Tally": r"\btally\b",
}
SECTION_WORDS =r"(education|experience|skills|projects|summary|profile|objective|certifications?|achievements|languages|hobbies|declaration|personal (details|information))"


def pdf_text(path: Path) -> str:
    doc = pdfium.PdfDocument(str(path))
    try:
        return "\n".join(p.get_textpage().get_text_range() for p in doc)
    finally:
        doc.close()


def profile_stats(texts: list[str], tax: dict, norm: dict) -> dict:
    words = [len(t.split()) for t in texts]
    skills = [len(g.find_skills(t, tax, norm)) for t in texts]
    headers = [len(re.findall(rf"(?im)^\s*{SECTION_WORDS}\s*:?\s*$", t)) for t in texts]
    upper = [sum(c.isupper() for c in t) / max(1, sum(c.isalpha() for c in t)) for t in texts]
    non_ascii = [sum(ord(c) > 127 for c in t) / max(1, len(t)) for t in texts]
    sensitive = {k: sum(bool(re.search(p, t, re.I)) for t in texts) / len(texts) for k, p in SENSITIVE.items()}

    def q(xs: list[float]) -> dict:
        xs = sorted(xs)
        return {"p10": round(xs[len(xs) // 10], 3), "median": round(st.median(xs), 3), "p90": round(xs[len(xs) * 9 // 10], 3)}

    return {
        "n": len(texts),
        "words": q(words),
        "distinct_taxonomy_skills": q(skills),
        "standalone_section_headers": q(headers),
        "uppercase_letter_ratio": q(upper),
        "non_ascii_char_ratio": q(non_ascii),
        "share_with_sensitive_field": {k: round(v, 3) for k, v in sensitive.items()},
    }


def careercorpus_agreement() -> dict:
    m = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    z = zipfile.ZipFile(CAREERCORPUS)
    shared = ["".join(t.text or "" for t in si.iter(m + "t"))
              for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(m + "si")]

    def val(c: ET.Element) -> str:
        if c.get("t") == "inlineStr":
            return "".join(x.text or "" for x in c.iter(m + "t"))
        v = c.find(m + "v")
        return "" if v is None else (shared[int(v.text)] if c.get("t") == "s" else v.text or "")

    rows = [{re.match(r"[A-Z]+", c.get("r")).group(0): val(c) for c in r.iter(m + "c")}
            for r in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(m + "row")]
    data = [r for r in rows[1:] if r.get("G") and r.get("H")]
    by_domain: dict[str, list[tuple[float, float]]] = {}
    for r in data:
        by_domain.setdefault(r["B"].strip().title(), []).append((float(r["G"]), float(r["H"])))
    pearson = {d: round(st.correlation([a for a, _ in xs], [b for _, b in xs]), 2) for d, xs in sorted(by_domain.items())}
    allp = [x for xs in by_domain.values() for x in xs]
    return {"n": len(data), "pearson_by_domain": pearson,
            "pearson_overall": round(st.correlation([a for a, _ in allp], [b for _, b in allp]), 2)}


def main() -> None:
    _, tax = g.load_taxonomy()
    norm = g.normalized_ids(tax)

    ours = [pdf_text(p) for p in sorted((ROOT / "dataset").glob("smoke/pdf/*.pdf"))]
    ours += [pdf_text(p) for p in sorted((ROOT / "dataset").glob("pdf/eval/*.pdf"))]
    real = [json.loads(p.read_text(encoding="utf-8"))["text"] for p in sorted(MEHYAAR.rglob("*.json"))]

    # Mehyaar is broader than software development; compare against the subset that
    # looks like our job families too (>= 3 skills our taxonomy knows).
    tech = [t for t in real if len(g.find_skills(t, tax, norm)) >= 3]

    results = {
        "synthetic (smoke + Tier B, from PDF)": profile_stats(ours, tax, norm),
        "real IT resumes (Mehyaar text)": profile_stats(real, tax, norm),
        "real IT resumes - tech subset (>=3 known skills)": profile_stats(tech, tax, norm),
        "share_of_real_resumes_using_terms_missing_from_taxonomy": {
            name: round(sum(bool(re.search(p, t, re.I)) for t in real) / len(real), 3)
            for name, p in MISSING_TERM_CANDIDATES.items()
        },
        "careercorpus_inter_annotator_agreement": careercorpus_agreement(),
    }
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
