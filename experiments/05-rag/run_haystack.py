"""Step 4.4 — the haystack: are the synthetic answers still found among 2,484 real Kaggle resumes?
DEV QUESTIONS ONLY. Section chunks; BM25, bge-m3 and rrf(bm25+bge-m3), the setups kept on dev.

    .venv/Scripts/python.exe -I -X utf8 experiments/05-rag/run_haystack.py

Kaggle resumes go through the same private_view as the synthetic ones. Their text, chunks and
vectors stay in cache/ (git-ignored). Only counts reach output/haystack-dev.json.

Measured: recall@k of the SYNTHETIC answers only. Precision is not measured, because a Kaggle
resume may truly answer a question while the key does not know it. "kaggle_in_top10" is the share
of the top 10 chunks that come from Kaggle: how crowded the list gets.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(HERE), str(ROOT / "experiments" / "04-matching")]

from build_index import load_private  # noqa: E402
from run_baselines import kaggle_resumes  # noqa: E402
from run_retrieval import GROUPS, questions_for  # noqa: E402

from hiresense.chunk import section_chunks  # noqa: E402
from hiresense.embed import RAG_MODELS, CachedEmbedder, OllamaEmbedder  # noqa: E402
from hiresense.judge import private_view  # noqa: E402
from hiresense.metrics import bootstrap_ci_strata  # noqa: E402
from hiresense.ragindex import ChunkIndex  # noqa: E402
from hiresense.retrieve import Bm25, Dense, Rrf, mean, score  # noqa: E402
from hiresense.vectorstore import SqliteVecStore  # noqa: E402

MODEL = "bge-m3"


def evaluate(index, embedder, questions) -> dict:
    bm25 = Bm25(index)
    dense = Dense(index, MODEL, embedder)
    out, per_q = {}, {}
    for r in (bm25, dense, Rrf([bm25, dense])):
        t = time.time()
        results = {q.qid: r.search(q.text, 100) for q in questions}
        ms = 1000 * (time.time() - t) / len(questions)
        scored = {q.qid: score(q, results[q.qid], (5, 10, 20)) for q in questions}
        main = [q for q in questions if q.wording == "name" and q.answers and q.kind != "many"]
        desc = [q for q in questions if q.wording == "description" and q.answers]
        out[r.name] = {
            **{f"recall@{k}": round(mean(scored[q.qid].recall[k] for q in main), 4) for k in (5, 10, 20)},
            "mrr": round(mean(scored[q.qid].rr for q in main), 4),
            "description_recall@10": round(mean(scored[q.qid].recall[10] for q in desc), 4),
            "groups": {g: round(mean(scored[q.qid].recall[10] for q in main if GROUPS[q.kind] == g), 4)
                       for g in ("single", "two", "trap")},
            "kaggle_in_top10": round(mean(sum(c.startswith("kaggle-") for c in results[q.qid][:10]) / 10
                                          for q in main), 4),
            "ms_per_question": round(ms, 1)}
        per_q[r.name] = {q.qid: scored[q.qid].recall[10] for q in questions}
        print(f"  {r.name:24s} R@10 {out[r.name]['recall@10']:.3f}  R@20 {out[r.name]['recall@20']:.3f}"
              f"  desc {out[r.name]['description_recall@10']:.3f}  kaggle in top10 {out[r.name]['kaggle_in_top10']:.2f}"
              f"  {ms:.0f} ms", flush=True)
    # Paired: hybrid minus BM25, recall@10, same questions (as run_retrieval.paired).
    hybrid, lexical = Rrf([bm25, dense]).name, bm25.name
    for which, qs in (("main", [q for q in questions if q.wording == "name" and q.answers and q.kind != "many"]),
                      ("description", [q for q in questions if q.wording == "description" and q.answers])):
        groups = sorted({GROUPS[q.kind] for q in qs}) if which == "main" else ["all"]
        strata = [[q.qid for q in qs if which != "main" or GROUPS[q.kind] == g] for g in groups]
        diffs = [[per_q[hybrid][i] - per_q[lexical][i] for i in s] for s in strata]
        ci = bootstrap_ci_strata(lambda idx: mean(diffs[g][i] for g, ix in enumerate(idx) for i in ix),
                                 [len(s) for s in strata], seed="phase4")
        out[f"{hybrid} - {lexical} [{which}]"] = {"n": sum(map(len, diffs)),
                                                  "difference": round(mean(d for s in diffs for d in s), 4),
                                                  "ci95": [round(x, 4) for x in ci]}
        print(f"  {hybrid} - {lexical} [{which}] {out[f'{hybrid} - {lexical} [{which}]']}", flush=True)
    return out


def run(split: str = "dev", allow_test: bool = False) -> dict:
    questions = questions_for(split, allow_test)
    embedder = CachedEmbedder(OllamaEmbedder(MODEL, spec=RAG_MODELS[MODEL]))

    synthetic = [c for rid, r in load_private().items() for c in section_chunks(rid, r)]
    t = time.time()
    kaggle = [c for rid, _, r in kaggle_resumes() for c in section_chunks(rid, private_view(r).resume)]
    report = {"split": split, "synthetic_chunks": len(synthetic), "kaggle_chunks": len(kaggle),
              "kaggle_chunk_seconds": round(time.time() - t, 1), "model": MODEL, "results": {}}

    for name, chunks in (("synthetic only", synthetic), ("synthetic + kaggle", synthetic + kaggle)):
        print(name, len(chunks), "chunks", flush=True)
        index = ChunkIndex(chunks)
        (probe,) = embedder.embed([chunks[0].text], "document")
        path = ROOT / "cache" / "rag" / f"haystack-{name.replace(' ', '').replace('+', '-')}-{MODEL}.sqlite"
        path.unlink(missing_ok=True)
        store = SqliteVecStore(len(probe), path)
        t = time.time()
        index.add_vectors(MODEL, embedder, store)
        entry = {"chunks": len(chunks), "embed_seconds": round(time.time() - t, 1),
                 "too_long": len(index.too_long[MODEL]), "store_mb": round(path.stat().st_size / 1e6, 1)}
        entry["retrievers"] = evaluate(index, embedder, questions)
        store.close()
        report["results"][name] = entry
        print(f"  embed {entry['embed_seconds']} s · too long {entry['too_long']} · store {entry['store_mb']} MB", flush=True)
    return report


def main() -> int:
    report = run("dev")
    (HERE / "output" / "haystack-dev.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8",
                                                       newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
