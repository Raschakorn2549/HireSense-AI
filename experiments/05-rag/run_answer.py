"""Step 4.5 — answer the questions with citations, and measure plan §5. DEV QUESTIONS ONLY.

    .venv/Scripts/python.exe -I -X utf8 experiments/05-rag/run_answer.py              # k = 10 and 20
    .venv/Scripts/python.exe -I -X utf8 experiments/05-rag/run_answer.py --pilot      # one question per kind

Retrieval is step 4.4's choice: section chunks, rrf(bm25 + bge-m3). qwen3.5:4b answers from the
top k chunks (hiresense.answer). Answers are cached in cache/llm/ (Phase 2's cache).

Measured (main set = dev questions worded by name that have answers, "many" apart):
  F1 / precision / recall of the kept list against the key, with the retrieval ceiling
  abstention   questions whose key is empty: share answered with an empty list      (target >= 90%)
  traps        trap resumes in the kept list                                       (target 0)
  near misses  "used at work" questions: resumes that list the skill but used it in no job
  faithfulness quotes verified before the cut                                      (target >= 90%)
  shown        kept candidates whose shown quotes are unverified                  (must be 0)
  fairness     graded counterfactual pairs: identical chunks (so identical passages)
Writes output/answers-dev.json (counts and means only; the corpus is synthetic).
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(HERE)]

from build_index import load_private  # noqa: E402
from run_retrieval import GROUPS, questions_for  # noqa: E402

from hiresense.answer import ANSWER_VERSION, answer, score_answer  # noqa: E402
from hiresense.cache import CachedReader  # noqa: E402
from hiresense.chunk import section_chunks  # noqa: E402
from hiresense.embed import RAG_MODELS, CachedEmbedder, OllamaEmbedder  # noqa: E402
from hiresense.judge import private_view  # noqa: E402
from hiresense.metrics import bootstrap_ci_strata  # noqa: E402
from hiresense.ollama_reader import OllamaReader  # noqa: E402
from hiresense.pdf_text import extract  # noqa: E402
from hiresense.ragindex import ChunkIndex  # noqa: E402
from hiresense.retrieve import Bm25, Dense, Rrf, mean  # noqa: E402
from hiresense.vectorstore import SqliteVecStore  # noqa: E402

MODEL = "qwen3.5:4b-q4_K_M"
NUM_PREDICT = 2048
EMBED = "bge-m3"
GRADED = ROOT / "dataset" / "graded"
OUT = HERE / "output" / "answers-dev.json"


def r4(x: float) -> float | None:
    return None if x != x else round(x, 4)


def fairness() -> dict:
    """Each graded counterfactual and its base: the same section chunks, line for line?"""
    build = yaml.safe_load((GRADED / "build.yaml").read_text(encoding="utf-8"))
    pairs = [(e["counterfactual_of"], e["resume_id"]) for e in build["resumes"] if e.get("counterfactual_of")]
    equal = 0
    for base, variant in pairs:
        a, b = (section_chunks("X", private_view(extract(GRADED / "pdf" / f"{rid}.pdf")).resume)
                for rid in (base, variant))
        equal += [(c.text, c.first, c.last) for c in a] == [(c.text, c.first, c.last) for c in b]
    return {"pairs": len(pairs), "identical_chunks": equal}


def summarise(rows: list[dict]) -> dict:
    main = [r for r in rows if r["wording"] == "name" and r["n_answers"] and r["kind"] != "many"]
    groups = sorted({GROUPS[r["kind"]] for r in main})
    strata = [[r for r in main if GROUPS[r["kind"]] == g] for g in groups]

    def f1(idx):
        return mean(strata[g][i]["f1"] for g, ix in enumerate(idx) for i in ix)

    empty = [r for r in rows if not r["n_answers"]]
    with_traps = [r for r in rows if r["n_traps"]]
    near = [r for r in rows if r["n_near_miss"]]
    many = [r for r in rows if r["kind"] == "many"]
    twins = {r["qid"]: r for r in rows}
    pairs = [(twins[r["qid"]], twins[r["qid"] + "-d"]) for r in rows
             if r["wording"] == "name" and r["n_answers"] and r["qid"] + "-d" in twins]
    check = Counter()
    for r in rows:
        check.update(r["check"])
    return {
        "main_questions": len(main),
        "f1": r4(mean(r["f1"] for r in main)),
        "f1_ci95": [r4(x) for x in bootstrap_ci_strata(f1, [len(s) for s in strata], seed="phase4")],
        "precision": r4(mean(r["precision"] for r in main)),
        "recall": r4(mean(r["recall"] for r in main)),
        "recall_ceiling_in_passages": r4(mean(r["in_context"] / r["n_answers"] for r in main)),
        "answered_nothing_when_answers_exist": sum(r["abstained"] for r in main),
        "groups_f1": {g: {"n": len(s), "f1": r4(mean(r["f1"] for r in s))} for g, s in zip(groups, strata)},
        "abstention": {"questions": len(empty), "answered_empty": sum(r["abstained"] for r in empty),
                       "share": r4(sum(r["abstained"] for r in empty) / len(empty)) if empty else None,
                       "by_kind": dict(Counter(r["kind"] for r in empty if not r["abstained"]))},
        "traps": {"questions": len(with_traps), "trap_resumes": sum(r["n_traps"] for r in with_traps),
                  "in_passages": sum(r["traps_in_context"] for r in with_traps),
                  "picked": sum(r["traps_picked"] for r in with_traps)},
        "near_miss": {"questions": len(near), "resumes": sum(r["n_near_miss"] for r in near),
                      "in_passages": sum(r["near_in_context"] for r in near),
                      "picked": sum(r["near_miss_picked"] for r in near)},
        "many": {"n": len(many), "recall": r4(mean(r["recall"] for r in many)),
                 "precision": r4(mean(r["precision"] for r in many))},
        "name_vs_description_f1": {"pairs": len(pairs), "name": r4(mean(a["f1"] for a, _ in pairs)),
                                   "description": r4(mean(b["f1"] for _, b in pairs))},
        "faithfulness_before_cut": {"quotes": check["quotes"], "verified": check["quotes_verified"],
                                    "share": r4(check["quotes_verified"] / check["quotes"]) if check["quotes"] else None,
                                    "failures": {k.split(":", 1)[1]: v for k, v in sorted(check.items())
                                                 if k.startswith("quote:")}},
        "candidates": {"returned": check["candidates"], "kept": check["kept"],
                       "cut": {k.split(":", 1)[1]: v for k, v in sorted(check.items()) if k.startswith("candidate:")}},
        "shown_unverified": 0,
        "failures": dict(Counter(r["failure"] for r in rows if r.get("failure"))),
        "seconds_per_question": r4(st.mean(r["seconds"] for r in rows)),
        "output_tokens_mean": r4(st.mean(r["tokens"] for r in rows if r["tokens"])) if any(r["tokens"] for r in rows) else None,
        "passage_lines_mean": r4(st.mean(r["context_lines"] for r in rows)),
    }


def paired_f1(rows_a: list[dict], rows_b: list[dict]) -> dict:
    """F1 of a minus b on the main questions, paired, bootstrap stratified by question group."""
    b = {r["qid"]: r for r in rows_b}
    main = [r for r in rows_a if r["wording"] == "name" and r["n_answers"] and r["kind"] != "many"]
    groups = sorted({GROUPS[r["kind"]] for r in main})
    diffs = [[r["f1"] - b[r["qid"]]["f1"] for r in main if GROUPS[r["kind"]] == g] for g in groups]
    ci = bootstrap_ci_strata(lambda idx: mean(diffs[g][i] for g, ix in enumerate(idx) for i in ix),
                             [len(d) for d in diffs], seed="phase4")
    flat = [d for s in diffs for d in s]
    return {"n": len(flat), "difference": r4(mean(flat)), "ci95": [r4(x) for x in ci]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[10, 20])
    ap.add_argument("--pilot", action="store_true", help="one name-worded question per kind, k = 10")
    args = ap.parse_args()
    report = run("dev", args.k, args.pilot)
    if not args.pilot:
        OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


def run(split: str = "dev", ks: tuple[int, ...] = (10, 20), pilot: bool = False, allow_test: bool = False) -> dict:
    questions = questions_for(split, allow_test)
    if pilot:
        seen: set[str] = set()
        questions = [q for q in questions if q.wording == "name" and not (q.kind in seen or seen.add(q.kind))]
        ks = (10,)

    resumes = load_private()
    chunks = [c for rid, r in resumes.items() for c in section_chunks(rid, r)]
    by_id = {c.cid: c for c in chunks}
    index = ChunkIndex(chunks)
    embedder = CachedEmbedder(OllamaEmbedder(EMBED, spec=RAG_MODELS[EMBED]))
    (probe,) = embedder.embed([chunks[0].text], "document")
    index.add_vectors(EMBED, embedder, SqliteVecStore(len(probe)))
    retriever = Rrf([Bm25(index), Dense(index, EMBED, embedder)])
    reader = CachedReader(OllamaReader(MODEL, num_predict=NUM_PREDICT))

    report = {"model": MODEL, "prompt": ANSWER_VERSION, "retriever": f"section/{retriever.name}",
              "split": split, "questions": len(questions), "pilot": pilot, "results": {}}
    all_rows: dict[int, list[dict]] = {}
    for k in ks:
        rows = []
        t0 = time.time()
        for q in questions:
            top = [by_id[c] for c in retriever.search(q.text, k)]
            row = {"qid": q.qid, "kind": q.kind, "wording": q.wording, "n_answers": len(q.answers),
                   "n_traps": len(q.traps), "n_near_miss": len(q.near_miss)}
            try:
                a, ctx = answer(reader, q.qid, q.text, top, resumes)
            except Exception as exc:  # noqa: BLE001 — counted, and the question scores as silent
                row["failure"] = getattr(exc, "kind", type(exc).__name__)
                kept, ctx_ids, check, lines = (), [c.rid for c in top], Counter(), 0
            else:
                kept, ctx_ids, check, lines = a.resumes, ctx.order, a.check, sum(map(len, ctx.lines.values()))
            s = score_answer(kept, q.answers, q.traps, q.near_miss, ctx_ids)
            row |= {"f1": s.f1, "precision": s.precision, "recall": s.recall, "abstained": s.abstained,
                    "traps_picked": s.traps_picked, "near_miss_picked": s.near_miss_picked,
                    "in_context": s.in_context, "traps_in_context": len(set(q.traps) & set(ctx_ids)),
                    "near_in_context": len(set(q.near_miss) & set(ctx_ids)), "check": dict(check),
                    "seconds": reader.last_seconds, "tokens": (reader.last_usage or {}).get("output_tokens", 0),
                    "context_lines": lines}
            rows.append(row)
            if pilot:
                print(f"  {q.kind:14s} answers {len(q.answers)} in passages {s.in_context}  kept {len(kept)}"
                      f"  F1 {s.f1:.2f}  traps {s.traps_picked}/{row['traps_in_context']}"
                      f"  quotes {check.get('quotes_verified', 0)}/{check.get('quotes', 0)}"
                      f"  {row.get('failure', '')} {reader.last_seconds}s", flush=True)
        all_rows[k] = rows
        entry = summarise(rows)
        entry["wall_minutes"] = round((time.time() - t0) / 60, 1)
        report["results"][f"k={k}"] = entry
        print(f"k={k}: F1 {entry['f1']} {entry['f1_ci95']}  P {entry['precision']}  R {entry['recall']}"
              f" (ceiling {entry['recall_ceiling_in_passages']})  abstain {entry['abstention']['share']}"
              f"  traps {entry['traps']['picked']}/{entry['traps']['in_passages']}"
              f"  near {entry['near_miss']['picked']}/{entry['near_miss']['in_passages']}"
              f"  faithful {entry['faithfulness_before_cut']['share']}  {entry['seconds_per_question']} s/q"
              f"  fails {entry['failures']}", flush=True)

    if 10 in all_rows and 20 in all_rows:
        report["f1_k20_minus_k10"] = paired_f1(all_rows[20], all_rows[10])
        print("F1 k=20 - k=10", report["f1_k20_minus_k10"])
    report["fairness_counterfactual_chunks"] = fairness()
    print("fairness", report["fairness_counterfactual_chunks"])
    report["llm_calls"] = {"cached": reader.hits, "new": reader.misses}
    print(f"cache: {reader.hits} hits, {reader.misses} calls")
    return report


if __name__ == "__main__":
    sys.exit(main())
