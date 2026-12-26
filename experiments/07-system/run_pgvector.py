"""Step 6.1 — does the database give the same search as the files did? Dev questions only.

    .venv/Scripts/python.exe -I -B -X utf8 experiments/07-system/run_pgvector.py

Two pools from the same 150 resumes: one read from the PDFs with vectors in sqlite-vec (Phases
4 and 5), one loaded from PostgreSQL (tools/seed.py first). Every dev question goes through both.
Target, fixed in the plan (§5) before running: the vector top 20 the same for 100% of the questions.
The top 100 is reported too, not judged: that deep, chunks with practically equal similarity can
swap places, because each engine rounds 32-bit floats in its own way.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT)]

from hiresense.agent_tools import SEARCH_K, build_pool, load_jobs  # noqa: E402
from hiresense.db import database_url, open_pool  # noqa: E402
from hiresense.embed import RAG_MODELS, CachedEmbedder, OllamaEmbedder  # noqa: E402
from hiresense.pdf_text import extract  # noqa: E402
from hiresense.questions import read_jsonl  # noqa: E402
from hiresense.retrieve import Dense  # noqa: E402
from hiresense.scenarios import pdf_path, pool_ids  # noqa: E402
from hiresense.store_pg import DIM, EMBED, job_spec, load_pool  # noqa: E402
from hiresense.taxonomy import load_taxonomy  # noqa: E402
from hiresense.vectorstore import SqliteVecStore  # noqa: E402

TARGET, DEPTH = 20, 100


def main() -> int:
    questions = [q for q in read_jsonl() if q.split == "dev"]
    ids = [r for r in pool_ids("dev") if int(r[2:]) <= 150]
    _, taxonomy = load_taxonomy()
    embedder = CachedEmbedder(OllamaEmbedder(EMBED, spec=RAG_MODELS[EMBED]))
    dense: dict[str, Dense] = {}

    def sqlite(index):
        index.add_vectors(EMBED, embedder, SqliteVecStore(DIM))
        dense["files"] = Dense(index, EMBED, embedder)
        return [dense["files"]]

    files = build_pool({rid: extract(pdf_path(rid)) for rid in ids}, load_jobs(), None, taxonomy, dense=sqlite)
    db = open_pool(database_url())
    try:
        stored = load_pool(db, None, taxonomy, embedder, ids)
        dense["db"] = stored.retriever.parts[1]
        report = {"split": "dev", "questions": len(questions), "resumes": len(ids), "chunks": len(files.chunks),
                  "same_text": {r: v.lines for r, v in files.resumes.items()} == {r: v.lines for r, v in stored.resumes.items()},
                  "same_chunks": files.chunks == stored.chunks, "same_jobs": ({j: (v.text, job_spec(v)) for j, v in files.jobs.items()}
                                == {j: (v.text, v.spec) for j, v in stored.jobs.items()}),
                  f"same_vector_top{TARGET}": 0, f"same_vector_top{DEPTH}": 0,
                  "first_rank_that_differs": None, "largest_gap_between_swapped": 0.0, f"same_search_top{SEARCH_K}": 0, "largest_similarity_gap": 0.0}
        ms = {"files": 0.0, "db": 0.0}
        for q in questions:
            hits = {}
            for name, d in dense.items():
                t = time.perf_counter()
                hits[name] = d.index.dense(EMBED, embedder, q.text, DEPTH)
                ms[name] += 1000 * (time.perf_counter() - t)
            a, b = hits["files"], hits["db"]
            report[f"same_vector_top{DEPTH}"] += [i for i, _ in a] == [i for i, _ in b]
            report[f"same_vector_top{TARGET}"] += [i for i, _ in a[:TARGET]] == [i for i, _ in b[:TARGET]]
            for n, ((i, s), (j, _)) in enumerate(zip(a, b), 1):
                if i != j:
                    report["first_rank_that_differs"] = min(report["first_rank_that_differs"] or n, n)
                    report["largest_gap_between_swapped"] = max(report["largest_gap_between_swapped"],
                                                                abs(s - dict(a).get(j, 9.0)))
            gap = max(abs(x - dict(b).get(i, 9.0)) for i, x in a)
            report["largest_similarity_gap"] = max(report["largest_similarity_gap"], gap)
            report[f"same_search_top{SEARCH_K}"] += (files.retriever.search(q.text, SEARCH_K)
                                                     == stored.retriever.search(q.text, SEARCH_K))
        report["ms_per_vector_search"] = {k: round(v / len(questions), 1) for k, v in ms.items()}
    finally:
        db.close()
    (HERE / "output").mkdir(exist_ok=True)
    (HERE / "output" / "pgvector-dev.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))
    n = len(questions)
    ok = (report["same_text"] and report["same_chunks"] and report["same_jobs"]
          and report[f"same_vector_top{TARGET}"] == n and report[f"same_search_top{SEARCH_K}"] == n)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
