"""Step 4.4 — which retrieval finds the answer resumes? DEV QUESTIONS ONLY.

    .venv/Scripts/python.exe -I -X utf8 experiments/05-rag/run_retrieval.py

Seven retrievers × two chunk schemes:
    bm25 · dense-qwen3-embedding · dense-bge-m3 · rrf(bm25+qwen) · rrf(bm25+bge) · rrf(bm25+qwen+bge) · rrf(qwen+bge)

Main number: recall@10 (share of answer resumes with a chunk in the top 10 chunks), averaged over
dev questions worded by NAME that have answers, "many" excluded (it is reported on its own).
95% interval: bootstrap over questions, stratified by question group, 1,000 rounds, seed "phase4".
Also reported:
  - recall@5/@20, MRR, nDCG@10
  - each question group
  - name vs description twins
  - answer resumes with and without fallback bullets
  - trap resumes in the top 10

Writes output/retrieval-dev.json (counts and means only).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(HERE)]

from build_index import RAG, load_private  # noqa: E402

from hiresense.chunk import SCHEMES, chunks_for  # noqa: E402
from hiresense.embed import RAG_MODELS, CachedEmbedder, OllamaEmbedder  # noqa: E402
from hiresense.metrics import bootstrap_ci_strata  # noqa: E402
from hiresense.questions import read_jsonl  # noqa: E402
from hiresense.ragcorpus import fallback_count  # noqa: E402
from hiresense.ragindex import ChunkIndex  # noqa: E402
from hiresense.retrieve import Bm25, Dense, Rrf, mean, score  # noqa: E402
from hiresense.taxonomy import load_taxonomy  # noqa: E402
from hiresense.vectorstore import SqliteVecStore  # noqa: E402

KS = (5, 10, 20)
GROUPS = {"used_at_work": "single", "any_skill": "single", "title": "single", "degree": "single",
          "certification": "single", "two_skills": "two", "title_skill": "two",
          "trap_learning": "trap", "trap_hidden": "trap", "many": "many", "none": "none"}


def retrievers(index: ChunkIndex, embedders: dict) -> list:
    bm25 = Bm25(index)
    qwen = Dense(index, "qwen3-embedding:0.6b", embedders["qwen3-embedding:0.6b"])
    bge = Dense(index, "bge-m3", embedders["bge-m3"])
    return [bm25, qwen, bge, Rrf([bm25, qwen]), Rrf([bm25, bge]), Rrf([bm25, qwen, bge]), Rrf([qwen, bge])]


def summarise(questions, scored, fallback_rids) -> dict:
    by_q = {s.qid: s for s in scored}
    main = [q for q in questions if q.wording == "name" and q.answers and q.kind != "many"]
    groups = sorted({GROUPS[q.kind] for q in main})
    strata = [[q for q in main if GROUPS[q.kind] == g] for g in groups]

    def recall10(idx_lists):
        vals = [by_q[strata[g][i].qid].recall[10] for g, idx in enumerate(idx_lists) for i in idx]
        return mean(vals)

    out = {"questions": len(main),
           "recall@10": round(mean(by_q[q.qid].recall[10] for q in main), 4),
           "ci95": [round(x, 4) for x in bootstrap_ci_strata(recall10, [len(s) for s in strata], seed="phase4")],
           **{f"recall@{k}": round(mean(by_q[q.qid].recall[k] for q in main), 4) for k in (5, 20)},
           "mrr": round(mean(by_q[q.qid].rr for q in main), 4),
           "ndcg@10": round(mean(by_q[q.qid].ndcg10 for q in main), 4),
           "groups": {g: {"n": len(s), "recall@10": round(mean(by_q[q.qid].recall[10] for q in s), 4)}
                      for g, s in zip(groups, strata)}}
    many = [q for q in questions if q.wording == "name" and q.kind == "many"]
    out["many"] = {"n": len(many), "recall@10": round(mean(by_q[q.qid].recall[10] for q in many), 4),
                   "recall@20": round(mean(by_q[q.qid].recall[20] for q in many), 4)}
    twins = [(q, next(t for t in questions if t.qid == q.qid + "-d")) for q in questions
             if q.wording == "name" and q.answers and any(t.qid == q.qid + "-d" for t in questions)]
    out["name_vs_description"] = {"pairs": len(twins),
                                  "name": round(mean(by_q[a.qid].recall[10] for a, _ in twins), 4),
                                  "description": round(mean(by_q[b.qid].recall[10] for _, b in twins), 4)}
    pairs = [(rid, rid in by_q[q.qid].found[10]) for q in main for rid in q.answers]
    with_fb = [hit for rid, hit in pairs if rid in fallback_rids]
    without = [hit for rid, hit in pairs if rid not in fallback_rids]
    out["answer_found@10_by_resume"] = {
        "has_fallback_bullets": {"pairs": len(with_fb), "found": round(sum(with_fb) / len(with_fb), 4)},
        "no_fallback_bullets": {"pairs": len(without), "found": round(sum(without) / len(without), 4)}}
    traps = [q for q in questions if q.wording == "name" and q.traps]
    out["traps_in_top10"] = {"questions": len(traps),
                             "share_of_trap_resumes": round(sum(by_q[q.qid].traps_in[10] for q in traps)
                                                            / sum(len(q.traps) for q in traps), 4)}
    return out


COMPARISONS = [  # (a, b, which questions): recall@10 of a minus b, paired by question
    ("section/rrf(bm25+dense-bge-m3)", "section/bm25", "main"),
    ("section/rrf(bm25+dense-qwen3-embedding+dense-bge-m3)", "section/bm25", "main"),
    ("section/bm25", "window/bm25", "main"),
    ("section/rrf(bm25+dense-bge-m3)", "section/bm25", "description"),
    ("section/rrf(bm25+dense-qwen3-embedding+dense-bge-m3)", "section/bm25", "description"),
    ("section/bm25", "section/dense-bge-m3", "main"),
]


def questions_for(split: str, allow_test: bool = False) -> list:
    """The questions of one split. Test is read only by run_test.py (step 4.6, pre-registered)."""
    if split != "dev" and not allow_test:
        raise SystemExit("refusing: test questions are read only by run_test.py")
    questions = [q for q in read_jsonl() if q.split == split]
    assert questions and all(q.split == split for q in questions)
    return questions


def paired(questions, per_question) -> dict:
    """Bootstrap interval of a paired difference. "main": the main question set, resampled within
    question groups. "description": the description-worded twins only."""
    main = [q for q in questions if q.wording == "name" and q.answers and q.kind != "many"]
    desc = [q for q in questions if q.wording == "description" and q.answers]
    out = {}
    for a, b, which in COMPARISONS:
        if which == "main":
            groups = sorted({GROUPS[q.kind] for q in main})
            strata = [[q.qid for q in main if GROUPS[q.kind] == g] for g in groups]
        else:
            strata = [[q.qid for q in desc]]
        diffs = [[per_question[a][qid] - per_question[b][qid] for qid in s] for s in strata]
        flat = [d for s in diffs for d in s]

        def stat(idx_lists):
            return mean(diffs[g][i] for g, idx in enumerate(idx_lists) for i in idx)

        out[f"{a} - {b} [{which}]"] = {
            "n": len(flat), "difference": round(mean(flat), 4),
            "ci95": [round(x, 4) for x in bootstrap_ci_strata(stat, [len(s) for s in strata], seed="phase4")],
            "a_better": sum(d > 0 for d in flat), "b_better": sum(d < 0 for d in flat)}
    return out


def run(split: str = "dev", allow_test: bool = False) -> dict:
    questions = questions_for(split, allow_test)
    _, taxonomy = load_taxonomy()
    build = yaml.safe_load((RAG / "build.yaml").read_text(encoding="utf-8"))
    fallback_rids = set()
    for e in build["resumes"]:
        p = yaml.safe_load((RAG / "profiles" / f"{e['profile']}.yaml").read_text(encoding="utf-8"))
        if fallback_count(p, taxonomy):
            fallback_rids.add(e["resume_id"])

    resumes = load_private()
    embedders = {m: CachedEmbedder(OllamaEmbedder(m, spec=spec)) for m, spec in RAG_MODELS.items()}
    report = {"split": split, "questions": len(questions), "resumes": len(resumes),
              "resumes_with_fallback_bullets": len(fallback_rids), "results": {}}
    per_question: dict[str, dict[str, float]] = {}
    for scheme in SCHEMES:
        chunks = [c for rid, r in resumes.items() for c in chunks_for(rid, r, scheme)]
        index = ChunkIndex(chunks)
        for model, emb in embedders.items():
            (probe,) = emb.embed([chunks[0].text], "document")
            index.add_vectors(model, emb, SqliteVecStore(len(probe)))
        for r in retrievers(index, embedders):
            t = time.time()
            scored = [score(q, r.search(q.text, 100), KS) for q in questions]
            entry = summarise(questions, scored, fallback_rids)
            entry["ms_per_question"] = round(1000 * (time.time() - t) / len(questions), 1)
            report["results"][f"{scheme}/{r.name}"] = entry
            per_question[f"{scheme}/{r.name}"] = {s.qid: s.recall[10] for s in scored}
            print(f"{scheme:8s} {r.name:28s} R@10 {entry['recall@10']:.3f} {entry['ci95']}  R@5 {entry['recall@5']:.3f}"
                  f"  R@20 {entry['recall@20']:.3f}  MRR {entry['mrr']:.3f}  desc {entry['name_vs_description']['description']:.3f}"
                  f"  traps {entry['traps_in_top10']['share_of_trap_resumes']:.2f}", flush=True)

    report["paired_differences"] = paired(questions, per_question)
    for name, d in report["paired_differences"].items():
        print(f"  {name:60s} {d['difference']:+.3f} {d['ci95']}  (n={d['n']})")
    return report


def main() -> int:
    report = run("dev")
    (HERE / "output").mkdir(exist_ok=True)
    (HERE / "output" / "retrieval-dev.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8",
                                                        newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
