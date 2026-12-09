"""Step 4.2 — write dataset/rag/questions.jsonl from the RAG corpus's answer key.

    .venv/Scripts/python.exe -I -X utf8 tools/ragquestions.py

Deterministic: the same corpus gives the same file (tests/test_questions.py checks it).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hiresense.questions import QUOTAS, RAG, generate, load_corpus, write_jsonl  # noqa: E402
from hiresense.taxonomy import load_taxonomy  # noqa: E402


def main() -> int:
    _, taxonomy = load_taxonomy()
    corpus = load_corpus()
    questions = generate(corpus, taxonomy)
    sha = write_jsonl(questions, RAG / "questions.jsonl")

    table = {}
    for kind in QUOTAS:
        row = {}
        for split in ("dev", "test"):
            qs = [q for q in questions if q.kind == kind and q.split == split and q.wording == "name"]
            row[split] = {"questions": len(qs),
                          "description_twins": sum(1 for q in questions if q.kind == kind and q.split == split
                                                   and q.wording == "description"),
                          "answers": dict(sorted(Counter(len(q.answers) for q in qs).items())),
                          "with_traps": sum(1 for q in qs if q.traps)}
        table[kind] = row
    stats = {"questions": len(questions), "sha256": sha,
             "by_split": dict(Counter(q.split for q in questions)),
             "by_wording": dict(Counter(q.wording for q in questions)),
             "kinds": table}
    (RAG / "questions-stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "kinds"}))
    for kind, row in table.items():
        print(f"  {kind:14s} dev {row['dev']['questions']:3d} (+{row['dev']['description_twins']})"
              f"   test {row['test']['questions']:3d} (+{row['test']['description_twins']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
