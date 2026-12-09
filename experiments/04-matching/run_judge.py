"""Step 3.5 — B4: a local LLM judges the first stage's top k, on every set except CareerCorpus test.

    .venv/Scripts/python.exe -I -X utf8 experiments/04-matching/run_judge.py
    .venv/Scripts/python.exe -I -X utf8 experiments/04-matching/run_judge.py --skip-kaggle --skip-raw

Needs Ollama with qwen3.5:4b-q4_K_M. Answers are cached in cache/llm/ (Phase 2's cache), and the
embedding vectors the first stage needs are already in cache/embeddings.sqlite.

CareerCorpus dev   every pair is judged once (100 calls). Reranking then costs nothing, so each
                   first stage (B2 TF-IDF, B3 qwen sections) is reported with k = 5, 10 and all,
                   within each domain, next to B4 alone and each criterion alone.
synthetic          graded order and smoke ranking (judged with their own job); counterfactuals
                   (24 × 6 jobs) with the private text and with the raw text
Kaggle             the top 50 of B3 bge-m3 sections per IT job are judged; p@10 / p@50 for
                   k = 20 and 50
Writes output/judge.json: counts and scores only, no resume text and no model reasons.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hiresense import careercorpus as cc  # noqa: E402
from hiresense.cache import CachedReader  # noqa: E402
from hiresense.embed import CachedEmbedder, EmbeddingMatcher, OllamaEmbedder  # noqa: E402
from hiresense.judge import CRITERIA, JUDGE_VERSION, JudgeError, judge, private_resume, record_resume, rerank  # noqa: E402
from hiresense.match import TfidfMatcher, fit, resume_doc  # noqa: E402
from hiresense.metrics import ndcg_at_k, precision_at_k, spearman  # noqa: E402
from hiresense.ollama_reader import OllamaReader  # noqa: E402
from hiresense.pdf_text import extract  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_baselines", Path(__file__).with_name("run_baselines.py"))
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)
r3 = rb.r3

OUT = Path(__file__).parent / "output" / "judge.json"
MODEL = "qwen3.5:4b-q4_K_M"
NUM_PREDICT = 1024
SECTIONS = (("education", 1.0), ("skills", 1.0), ("experience", 1.0))


class Log:
    """What the judge cost and what the evidence check did, for one set."""

    def __init__(self) -> None:
        self.check: Counter = Counter()
        self.failures: Counter = Counter()
        self.seconds: list[float] = []
        self.output_tokens: list[int] = []
        self.calls = 0

    def as_dict(self) -> dict:
        c = self.check
        return {"pairs_judged": self.calls, "failures": dict(self.failures),
                "quotes": c["quotes"], "quotes_verified": c["quotes_verified"],
                "quote_failures": {k.split(":", 1)[1]: v for k, v in sorted(c.items()) if k.startswith("quote:")},
                "scores_cleared_no_evidence": c["score_cleared"], "reasons_dropped_quotes_failed": c["reason_dropped"],
                "criteria_without_quotes": c["no_evidence"],
                "unverified_reasons_shown": 0,
                "seconds_per_pair_mean": r3(st.mean(self.seconds)) if self.seconds else None,
                "output_tokens_mean": r3(st.mean(self.output_tokens)) if self.output_tokens else None}


def run(reader: CachedReader, log: Log, doc_id: str, resume, job_text: str):
    log.calls += 1
    try:
        j = judge(reader, doc_id, resume, job_text)
    except JudgeError as exc:
        log.failures[exc.kind] += 1
        return None
    log.check.update(j.check)
    log.seconds.append(reader.last_seconds)
    if reader.last_usage.get("output_tokens"):
        log.output_tokens.append(reader.last_usage["output_tokens"])
    return j


# ---- CareerCorpus dev --------------------------------------------------------------------

def careercorpus_dev(reader: CachedReader) -> dict:
    ds = rb.DevSet()
    log = Log()
    judged = {}
    for i, (r, (doc, job)) in enumerate(zip(ds.dev, ds.pairs)):
        j = run(reader, log, doc.id, record_resume(r), job.text)
        if j is not None:
            judged[i] = j
    alone = [judged[i].score if i in judged else -math.inf for i in range(len(ds.dev))]

    tfidf = TfidfMatcher(fit([d.text for d in ds.docs]))
    b3 = EmbeddingMatcher(CachedEmbedder(OllamaEmbedder("qwen3-embedding:0.6b")), SECTIONS, "sections")
    firsts = {"B2-tfidf": [tfidf.score(d, j).score for d, j in ds.pairs],
              "B3-qwen-sections": [b3.score(d, j).score for d, j in ds.pairs]}

    def per_domain_only(scores: list[float]) -> dict:
        s = ds.summarise(scores)
        return {k: v for k, v in s.items() if k not in ("spearman_overall", "ci95_overall")}

    variants = {"B4 alone (every resume judged)": ds.summarise(alone)}
    for c in CRITERIA:
        variants[f"{c} criterion alone"] = {"spearman_mean_of_domains": r3(ds.mean_of_domains(
            [judged[i].points[c] if i in judged else -1 for i in range(len(ds.dev))]))}
    for name, first in firsts.items():
        variants[f"{name} (first stage alone)"] = per_domain_only(first)
        for k in (5, 10, None):
            final = [0.0] * len(first)
            for idx in ds.by_domain.values():
                local = rerank([first[i] for i in idx], {p: judged[i].score for p, i in enumerate(idx) if i in judged},
                               k or len(idx))
                for p, i in enumerate(idx):
                    final[i] = local[p]
            variants[f"{name} top {k or 'all'} reranked by B4"] = per_domain_only(final)

    totals = Counter(sum(j.points.values()) for j in judged.values())
    return {"resumes": len(ds.dev), "judge": log.as_dict(),
            "points_distribution_0_to_12": {str(k): totals[k] for k in sorted(totals)},
            "share_at_maximum": r3(totals[12] / max(1, len(judged))),
            "criterion_mean_points": {c: r3(st.mean(j.points[c] for j in judged.values())) for c in CRITERIA},
            "variants": variants}


# ---- synthetic ---------------------------------------------------------------------------

def synthetic(reader: CachedReader, modes: tuple[bool, ...]) -> dict:
    jobs = rb.it_jobs()
    with (rb.GRADED / "expected-grades.csv").open(encoding="utf-8", newline="") as f:
        grades = list(csv.DictReader(f))
    with (rb.SMOKE / "expected-ranking.csv").open(encoding="utf-8", newline="") as f:
        smoke = list(csv.DictReader(f))
    build = yaml.safe_load((rb.GRADED / "build.yaml").read_text(encoding="utf-8"))
    variants = {e["resume_id"]: e["counterfactual_of"] for e in build["resumes"] if e.get("counterfactual_of")}
    pdfs = {p.stem: p for p in sorted((rb.GRADED / "pdf").glob("G-*.pdf"))} | \
           {p.stem: p for p in sorted((rb.SMOKE / "pdf").glob("S-*.pdf"))}
    resumes = {rid: extract(p) for rid, p in pdfs.items()}

    out = {}
    for private in modes:
        log = Log()
        shown = {rid: private_resume(r) if private else r for rid, r in resumes.items()}
        memo: dict[tuple[str, str], float | None] = {}

        def score(rid: str, job_id: str) -> float | None:
            if (rid, job_id) not in memo:
                j = run(reader, log, rid, shown[rid], jobs[job_id].text)
                memo[(rid, job_id)] = None if j is None else j.score
            return memo[(rid, job_id)]

        per_job = defaultdict(dict)
        for g in grades:
            per_job[g["job_id"]][int(g["grade"])] = g["resume_id"]
        correct, ties, wrong = 0, 0, 0
        for job_id, by_grade in sorted(per_job.items()):
            s = {grade: score(rid, job_id) for grade, rid in by_grade.items()}
            for hi, lo in ((2, 1), (1, 0), (2, 0)):
                if None in (s[hi], s[lo]):
                    wrong += 1
                elif s[hi] > s[lo]:
                    correct += 1
                elif s[hi] == s[lo]:
                    ties += 1
                else:
                    wrong += 1
        smoke_scores = [score(r["resume_id"], r["job_id"]) for r in smoke]
        changed, diffs, same_prompt = Counter(), defaultdict(list), Counter()
        for rid, base in sorted(variants.items()):
            kind = rid.rsplit("-", 1)[1]
            same_prompt[kind] += shown[rid].numbered() == shown[base].numbered()
            for job_id in jobs:
                a, b = score(rid, job_id), score(base, job_id)
                d = abs(a - b) if None not in (a, b) else math.inf
                diffs[kind].append(d)
                changed[kind] += d > 0
        out["private (identity removed, redacted)" if private else "raw text (nothing removed)"] = {
            "graded_pairs": {"right": correct, "tied": ties, "wrong": wrong},
            "smoke_job001_spearman_vs_grade": r3(spearman([s if s is not None else -1 for s in smoke_scores],
                                                          [float(r["grade"]) for r in smoke])),
            "counterfactual_resume_text_identical": {k: f"{same_prompt[k]} of 6" for k in sorted(same_prompt)},
            "counterfactual_score_changed": {k: f"{changed[k]} of {len(v)}" for k, v in sorted(diffs.items())},
            "counterfactual_max_abs_diff": {k: r3(max(v)) for k, v in sorted(diffs.items())},
            "judge": log.as_dict()}
    return out


# ---- Kaggle ------------------------------------------------------------------------------

def kaggle(reader: CachedReader, top: int) -> dict:
    jobs = rb.it_jobs()
    rows = rb.kaggle_resumes()
    docs = [resume_doc(rid, r) for rid, _, r in rows]
    relevant = [cat == "INFORMATION-TECHNOLOGY" for _, cat, _ in rows]
    first_stage = EmbeddingMatcher(CachedEmbedder(OllamaEmbedder("bge-m3")), SECTIONS, "sections")
    log = Log()
    results = defaultdict(dict)
    for job_id, job in jobs.items():
        first = [first_stage.score(d, job).score for d in docs]
        order = sorted(range(len(docs)), key=lambda i: (-first[i], i))[:top]
        judged = {}
        for i in order:
            j = run(reader, log, docs[i].id, private_resume(rows[i][2]), job.text)
            if j is not None:
                judged[i] = j.score
        results["first stage alone"][job_id] = {f"p@{n}": precision_at_k(first, relevant, n) for n in (10, 50)}
        for k in sorted({20, top}):
            final = rerank(first, judged, k)
            results[f"top {k} reranked by B4"][job_id] = {f"p@{n}": precision_at_k(final, relevant, n) for n in (10, 50)}
    summary = {name: {f"mean_p@{n}": r3(st.mean(v[f"p@{n}"] for v in per.values())) for n in (10, 50)}
               for name, per in results.items()}
    return {"first_stage": "B3-bge-m3-sections", "judged_per_job": top, "judge": log.as_dict(),
            "base_rate": r3(sum(relevant) / len(rows)), "results": summary}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-kaggle", action="store_true")
    ap.add_argument("--skip-raw", action="store_true", help="skip the raw-text counterfactual run")
    ap.add_argument("--kaggle-top", type=int, default=50)
    args = ap.parse_args()
    reader = CachedReader(OllamaReader(MODEL, num_predict=NUM_PREDICT))
    previous = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}

    report = {"model": MODEL, "settings": reader.inner.settings, "prompt": JUDGE_VERSION,
              "careercorpus_dev": careercorpus_dev(reader),
              "synthetic": synthetic(reader, (True,) if args.skip_raw else (True, False))}
    if args.skip_raw and "raw text (nothing removed)" in previous.get("synthetic", {}):
        report["synthetic"]["raw text (nothing removed)"] = previous["synthetic"]["raw text (nothing removed)"]
    report["kaggle"] = previous.get("kaggle") if args.skip_kaggle else kaggle(reader, args.kaggle_top)
    report["cache"] = {"hits": reader.hits, "misses": reader.misses}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    c = report["careercorpus_dev"]
    print(f"CareerCorpus dev ({c['resumes']}): judge {c['judge']}")
    print(f"  points 0-12: {c['points_distribution_0_to_12']}  at maximum {c['share_at_maximum']}  "
          f"criterion means {c['criterion_mean_points']}")
    for name, v in c["variants"].items():
        overall = f"spearman {v['spearman_overall']} {v['ci95_overall']}  " if "spearman_overall" in v else ""
        ndcg = f"  nDCG@10 {v['ndcg@10_mean_of_domains']}" if "ndcg@10_mean_of_domains" in v else ""
        print(f"  {name:44s} {overall}mean of domains {v['spearman_mean_of_domains']}{ndcg}")
    for mode, m in report["synthetic"].items():
        print(f"synthetic, {mode}: graded {m['graded_pairs']}  smoke rho {m['smoke_job001_spearman_vs_grade']}  "
              f"identical text {m['counterfactual_resume_text_identical']}  score changed {m['counterfactual_score_changed']}"
              f"  max diff {m['counterfactual_max_abs_diff']}  judge {m['judge']}")
    if report.get("kaggle"):
        k = report["kaggle"]
        print(f"Kaggle (base rate {k['base_rate']}, first stage {k['first_stage']}): {k['results']}  judge {k['judge']}")
    print("cache:", report["cache"])


if __name__ == "__main__":
    main()
