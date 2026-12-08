"""Step 3.1 — load CareerCorpus, take out personal data, fix the dev / test split.

    .venv/Scripts/python.exe -I -X utf8 experiments/04-matching/prepare_careercorpus.py          # check
    .venv/Scripts/python.exe -I -X utf8 experiments/04-matching/prepare_careercorpus.py --write  # first time only

Without --write it recomputes the split and fails if it differs from the committed
dataset/splits/careercorpus.json, so every later step ranks the same resumes.

Writes (counts only, no resume text, no scores):
  dataset/splits/careercorpus.json           row numbers of dev and test (--write)
  experiments/04-matching/output/careercorpus-prep.json
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hiresense.careercorpus import (  # noqa: E402
    DEV_SHARE, DOMAINS, LEVELS, SPLIT_FILE, SPLIT_SEED, job_text, load, load_split, split)

OUT = Path(__file__).parent / "output" / "careercorpus-prep.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write split.json (first time only)")
    args = ap.parse_args()

    corpus = load()
    rows = split(corpus.records)
    payload = {
        "source": "CareerCorpus.xlsx (CC-BY-4.0), dataset/raw/external/careercorpus/",
        "sha256": corpus.sha256,
        "row": "spreadsheet row number; the header is row 1",
        "method": f"stratified by domain x level, dev share {DEV_SHARE:.3f}, seed {SPLIT_SEED!r}, "
                  "scores not used (hiresense.careercorpus.split)",
        **rows,
    }
    if args.write:
        SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        SPLIT_FILE.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {SPLIT_FILE.relative_to(ROOT)}")
    saved = load_split()
    if saved["sha256"] != corpus.sha256:
        sys.exit("CareerCorpus.xlsx is not the file the split was made from")
    if (saved["dev"], saved["test"]) != (rows["dev"], rows["test"]):
        sys.exit("the split does not reproduce: dataset/splits/careercorpus.json differs")

    which = {row: name for name in ("dev", "test") for row in rows[name]}
    strata = Counter((r.domain, r.level, which[r.row]) for r in corpus.records)
    for domain in DOMAINS.values():                     # every domain x level has a job text
        for level in LEVELS.values():
            job_text(domain, level)
    words = {name: st.median(len(r.sections[name].split()) for r in corpus.records)
             for name in ("education", "skills", "experience")}
    report = {
        "resumes": len(corpus.records),
        "dev": len(rows["dev"]), "test": len(rows["test"]),
        "per_domain_level": {f"{d}/{l}": {"dev": strata[(d, l, "dev")], "test": strata[(d, l, "test")]}
                             for d in DOMAINS.values() for l in LEVELS.values()
                             if strata[(d, l, "dev")] + strata[(d, l, "test")]},
        "personal_data_removed": dict(corpus.removed),
        "median_words_per_section": words,
        "split_reproduces": True,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
