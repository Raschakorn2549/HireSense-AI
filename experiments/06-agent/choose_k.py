"""Step 5.1 — choose k for the agent's search tool again, on NEW questions (phase-5-plan §4.3).

    .venv/Scripts/python.exe -I -X utf8 experiments/06-agent/choose_k.py

Why: Phase 4 chose k = 20 on dev and it missed two answer targets on test (findings #65).
That choice is not reused. New questions come from the same 150-resume corpus with a new seed
("phase5-k"). Every question whose conditions equal those of ANY Phase 4 question (dev or
test) is dropped, so no question here was seen before. Only the conditions are compared; no
Phase 4 result is read. The questions are written to dataset/agent/k-questions.jsonl.

Pipeline: Phase 4 as it stands (section chunks, rrf(bm25 + bge-m3), qwen3.5:4b, answer-v3).
Nothing in Phase 4's code changes, so Phase 4's numbers stay reproducible.

THE RULE, fixed before this script was first run:
    k = 10, unless k = 20 is better on F1 (paired 95% CI above 0) AND not worse on abstention
    share AND picks no more traps. k = 10 is the default because it is half the passage text
    per call: faster, and a shorter tool result inside the agent's context.
The result is the agent's k. Phase 4's conclusions are not revised by it.

Writes output/choose-k.json (counts and means only; the corpus is synthetic).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments" / "05-rag")]

from build_index import load_private  # noqa: E402
from run_answer import EMBED, MODEL, NUM_PREDICT, paired_f1, summarise  # noqa: E402

from hiresense.answer import ANSWER_VERSION, answer, score_answer  # noqa: E402
from hiresense.cache import CachedReader  # noqa: E402
from hiresense.chunk import section_chunks  # noqa: E402
from hiresense.embed import RAG_MODELS, CachedEmbedder, OllamaEmbedder  # noqa: E402
from hiresense.ollama_reader import OllamaReader  # noqa: E402
from hiresense.questions import Question, generate, load_corpus, read_jsonl, write_jsonl  # noqa: E402
from hiresense.ragindex import ChunkIndex  # noqa: E402
from hiresense.retrieve import Bm25, Dense, Rrf  # noqa: E402
from hiresense.taxonomy import load_taxonomy  # noqa: E402
from hiresense.vectorstore import SqliteVecStore  # noqa: E402

SEED = "phase5-k"
KS = (10, 20)
QUESTIONS = ROOT / "dataset" / "agent" / "k-questions.jsonl"
OUT = HERE / "output" / "choose-k.json"


def _key(q: Question) -> str:
    return json.dumps(q.conditions, sort_keys=True)


def new_questions() -> tuple[list[Question], dict]:
    """Questions from the new seed whose conditions no Phase 4 question has. Split set to "k";
    ids keep the seed's own dev/test prefix so they stay unique (k-dev-..., k-test-...)."""
    _, taxonomy = load_taxonomy()
    seen = {_key(q) for q in read_jsonl()}            # conditions only, dev and test
    made = generate(load_corpus(), taxonomy, seed=SEED)
    fresh = [replace(q, qid=f"k-{q.qid}", split="k") for q in made if _key(q) not in seen]
    return fresh, {"generated": len(made), "dropped_seen_in_phase4": len(made) - len(fresh), "kept": len(fresh)}


def choose(results: dict, diff: dict) -> tuple[int, str]:
    a, b = results["k=10"], results["k=20"]
    better = diff["ci95"][0] is not None and diff["ci95"][0] > 0
    abstain_ok = (b["abstention"]["share"] or 0) >= (a["abstention"]["share"] or 0)
    traps_ok = b["traps"]["picked"] <= a["traps"]["picked"]
    if better and abstain_ok and traps_ok:
        return 20, "k = 20: F1 better (CI above 0), abstention and traps not worse"
    why = [w for w, bad in (("F1 CI not above 0", not better), ("abstention worse", not abstain_ok),
                            ("more traps", not traps_ok)) if bad]
    return 10, "k = 10 (default): k = 20 failed the rule: " + "; ".join(why)


def main() -> int:
    questions, made = new_questions()
    QUESTIONS.parent.mkdir(parents=True, exist_ok=True)
    sha = write_jsonl(questions, QUESTIONS)
    print(f"questions: {made}  sha256 {sha[:12]}  kinds {dict(Counter(q.kind for q in questions))}", flush=True)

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
              "seed": SEED, "questions": made | {"sha256": sha, "kinds": dict(Counter(q.kind for q in questions))},
              "results": {}}
    rows_by_k: dict[int, list[dict]] = {}
    for k in KS:
        rows, t0 = [], time.time()
        for i, q in enumerate(questions, 1):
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
            if i % 25 == 0:
                print(f"  k={k}: {i}/{len(questions)}", flush=True)
        rows_by_k[k] = rows
        entry = summarise(rows)
        entry["wall_minutes"] = round((time.time() - t0) / 60, 1)
        report["results"][f"k={k}"] = entry
        print(f"k={k}: F1 {entry['f1']} {entry['f1_ci95']}  abstain {entry['abstention']['share']}"
              f"  traps {entry['traps']['picked']}/{entry['traps']['in_passages']}"
              f"  faithful {entry['faithfulness_before_cut']['share']}  {entry['seconds_per_question']} s/q", flush=True)

    report["f1_k20_minus_k10"] = paired_f1(rows_by_k[20], rows_by_k[10])
    report["chosen_k"], report["why"] = choose(report["results"], report["f1_k20_minus_k10"])
    report["llm_calls"] = {"cached": reader.hits, "new": reader.misses}
    print("F1 k=20 - k=10", report["f1_k20_minus_k10"], "->", report["why"], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
