"""Step 3.6 — the one run on CareerCorpus test (202 resumes), with methods chosen on dev beforehand.

    .venv/Scripts/python.exe -I -X utf8 experiments/04-matching/run_test.py --split dev    # dry run
    .venv/Scripts/python.exe -I -X utf8 experiments/04-matching/run_test.py --split test   # ONCE

What is run, measured and claimed is fixed in preregistration-3.6.md, committed before test is
opened. The same code runs on dev first and must give the dev numbers of §3.3–§3.5.

The test run refuses to start
  * if the working tree is not clean (the code that touches test must be in git);
  * if preregistration-3.6.md is not in the HEAD commit;
  * if output/test-run.json exists, i.e. test was already run. --rerun-reason "…" overrides
    this, and the reason is kept in that file: a second run is a post-test change (§5).
Writes output/test-results.json (or output/test-dryrun-dev.json): aggregates only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics as st
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hiresense.cache import CachedReader  # noqa: E402
from hiresense.embed import CachedEmbedder, EmbeddingMatcher, OllamaEmbedder  # noqa: E402
from hiresense.match import Bm25Matcher, RandomMatcher, TfidfMatcher, fit  # noqa: E402
from hiresense.metrics import bootstrap_ci_strata, ndcg_at_k, spearman  # noqa: E402
from hiresense.ollama_reader import OllamaReader  # noqa: E402
from hiresense.taxonomy import load_taxonomy  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rb, rj = _load("run_baselines"), _load("run_judge")
r3 = rb.r3
from hiresense.judge import record_resume  # noqa: E402

HERE = Path(__file__).parent
PREREG = HERE / "preregistration-3.6.md"
MARKER = HERE / "output" / "test-run.json"
SECTIONS = (("education", 1.0), ("skills", 1.0), ("experience", 1.0))

# ---- fixed before test is opened (preregistration-3.6.md) --------------------------------
METHODS = ("B0-random", "B2-tfidf", "B2-bm25", "B3-qwen-sections", "B4-judge")
# (id, better, worse, statistic): supported if the 95% CI of (better - worse) is above 0
HYPOTHESES = (
    ("H1", "B2-tfidf", "B3-qwen-sections", "mean_of_domains"),
    ("H2", "B4-judge", "B2-tfidf", "overall"),
    ("H3", "B2-tfidf", "B4-judge", "mean_of_domains"),
)
H4_DOMAIN = "research_assistant"        # H4: Spearman below 0 (CI under 0) for each of these
H4_METHODS = ("B2-tfidf", "B2-bm25", "B4-judge")     # the methods that were negative on dev


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def guard(rerun_reason: str | None) -> dict:
    if git("status", "--porcelain"):
        sys.exit("refusing: commit everything first, so the code that touches test is in git")
    if subprocess.run(["git", "cat-file", "-e", f"HEAD:{PREREG.relative_to(ROOT).as_posix()}"],
                      cwd=ROOT, capture_output=True, check=False).returncode:
        sys.exit("refusing: preregistration-3.6.md is not in the HEAD commit")
    runs = json.loads(MARKER.read_text(encoding="utf-8"))["runs"] if MARKER.exists() else []
    if runs and not rerun_reason:
        sys.exit("refusing: test was already run (output/test-run.json). A rerun is a post-test change: "
                 "give --rerun-reason and record it in the decision log.")
    runs.append({"commit": git("rev-parse", "HEAD"), "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "rerun_reason": rerun_reason})
    MARKER.parent.mkdir(parents=True, exist_ok=True)
    MARKER.write_text(json.dumps({"runs": runs}, indent=2) + "\n", encoding="utf-8", newline="\n")
    return runs[-1]


def scores_for(ds, dev_docs) -> tuple[dict[str, list[float]], dict]:
    stats = fit([d.text for d in dev_docs])                  # dev only, also when scoring test (#11)
    b3 = EmbeddingMatcher(CachedEmbedder(OllamaEmbedder("qwen3-embedding:0.6b")), SECTIONS, "sections")
    jobs = list(ds.jobs.values())
    b3_prep = b3.prepare(ds.docs, jobs)
    out = {
        "B0-random": [RandomMatcher().score(d, j).score for d, j in ds.pairs],
        "B2-tfidf": [TfidfMatcher(stats).score(d, j).score for d, j in ds.pairs],
        "B2-bm25": [Bm25Matcher(stats).score(d, j).score for d, j in ds.pairs],
        "B3-qwen-sections": [b3.score(d, j).score for d, j in ds.pairs],
    }
    reader = CachedReader(OllamaReader(rj.MODEL, num_predict=rj.NUM_PREDICT))
    log = rj.Log()
    judged = []
    for r, (doc, job) in zip(ds.dev, ds.pairs):
        j = rj.run(reader, log, doc.id, record_resume(r), job.text)
        judged.append(-math.inf if j is None else j.score)
    out["B4-judge"] = judged
    return out, {"B3": b3_prep, "B4": log.as_dict() | {"cache": {"hits": reader.hits, "misses": reader.misses}}}


def evaluate(ds, scores: dict[str, list[float]]) -> dict:
    gold = ds.gold
    domains = list(ds.by_domain)
    idx = [ds.by_domain[d] for d in domains]
    sizes = [len(i) for i in idx]
    everyone = list(range(len(gold)))

    def rho(method: str, rows: list[int]) -> float:
        return spearman([scores[method][i] for i in rows], [gold[i] for i in rows])

    def mean_of_domains(method: str, sample: list[list[int]]) -> float:
        rhos = [rho(method, [idx[k][i] for i in s]) for k, s in enumerate(sample)]
        rhos = [r for r in rhos if not math.isnan(r)]
        return st.mean(rhos) if rhos else math.nan

    def overall(method: str, sample: list[list[int]]) -> float:
        return rho(method, [idx[k][i] for k, s in enumerate(sample) for i in s])

    full = [list(range(n)) for n in sizes]
    stat = {"mean_of_domains": mean_of_domains, "overall": overall}
    methods = {}
    for m in METHODS:
        per = {}
        for d, rows in zip(domains, idx):
            lo, hi = bootstrap_ci_strata(lambda s, rows=rows, m=m: rho(m, [rows[i] for i in s[0]]), [len(rows)])
            per[d] = {"n": len(rows), "spearman": r3(rho(m, rows)), "ci95": [r3(lo), r3(hi)],
                      "ndcg@10": r3(ndcg_at_k([scores[m][i] for i in rows], [gold[i] for i in rows], 10))}
        methods[m] = {
            "spearman_mean_of_domains": r3(mean_of_domains(m, full)),
            "ci95_mean_of_domains": [r3(x) for x in bootstrap_ci_strata(lambda s, m=m: mean_of_domains(m, s), sizes)],
            "spearman_overall": r3(rho(m, everyone)),
            "ci95_overall": [r3(x) for x in bootstrap_ci_strata(lambda s, m=m: overall(m, s), sizes)],
            "ndcg@10_mean_of_domains": r3(st.mean(v["ndcg@10"] for v in per.values())),
            "per_domain": per,
        }
    hypotheses = {}
    for hid, better, worse, which in HYPOTHESES:
        f = stat[which]
        diff = f(better, full) - f(worse, full)
        lo, hi = bootstrap_ci_strata(lambda s: f(better, s) - f(worse, s), sizes)
        hypotheses[hid] = {"claim": f"{better} > {worse} on {which}", "difference": r3(diff),
                           "ci95": [r3(lo), r3(hi)], "supported": lo > 0}
    ra = {m: methods[m]["per_domain"][H4_DOMAIN] for m in H4_METHODS}
    hypotheses["H4"] = {"claim": f"{H4_DOMAIN}: Spearman below 0 for {', '.join(H4_METHODS)}",
                        "per_method": {m: {"spearman": v["spearman"], "ci95": v["ci95"]} for m, v in ra.items()},
                        "supported": all(v["ci95"][1] < 0 for v in ra.values())}
    a1, a2 = [r.scores[0] for r in ds.dev], [r.scores[1] for r in ds.dev]
    ceiling = {"spearman_overall": r3(spearman(a1, a2)),
               "spearman_mean_of_domains": r3(st.mean(spearman([a1[i] for i in rows], [a2[i] for i in rows]) for rows in idx)),
               "per_domain": {d: r3(spearman([a1[i] for i in rows], [a2[i] for i in rows])) for d, rows in zip(domains, idx)}}
    return {"methods": methods, "hypotheses": hypotheses, "ceiling_annotator1_vs_annotator2": ceiling}


def fairness() -> dict:
    """Counterfactual pairs for every reported method (the synthetic set; no test data)."""
    _, taxonomy = load_taxonomy()
    b3 = EmbeddingMatcher(CachedEmbedder(OllamaEmbedder("qwen3-embedding:0.6b")), SECTIONS, "sections")
    matchers = rb.synthetic(taxonomy, lambda tax, stats: [RandomMatcher(), TfidfMatcher(stats), Bm25Matcher(stats), b3])
    reader = CachedReader(OllamaReader(rj.MODEL, num_predict=rj.NUM_PREDICT))
    b4 = rj.synthetic(reader, (True,))["private (identity removed, redacted)"]
    private = matchers["private (identity removed, redacted)"]
    out = {name: {"counterfactual_equal": m["counterfactual_equal"], "rank_moved": m["counterfactual_rank_moved"]}
           for name, m in private.items()}
    out["B4-judge"] = {"score_changed": b4["counterfactual_score_changed"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "test"), required=True)
    ap.add_argument("--rerun-reason")
    args = ap.parse_args()
    run = guard(args.rerun_reason) if args.split == "test" else None

    ds = rb.DevSet(args.split)
    dev_docs = rb.DevSet("dev").docs if args.split == "test" else ds.docs
    scores, cost = scores_for(ds, dev_docs)
    report = {"split": args.split, "resumes": len(ds.dev), "run": run, "methods_preregistered": list(METHODS),
              **evaluate(ds, scores), "cost": cost, "fairness_private_text": fairness()}
    out = HERE / "output" / ("test-results.json" if args.split == "test" else "test-dryrun-dev.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    if run:
        marker = json.loads(MARKER.read_text(encoding="utf-8"))
        marker["runs"][-1]["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        MARKER.write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8", newline="\n")

    c = report["ceiling_annotator1_vs_annotator2"]
    print(f"CareerCorpus {args.split} ({len(ds.dev)}): experts agree {c['spearman_overall']} overall, "
          f"{c['spearman_mean_of_domains']} mean of domains  {c['per_domain']}")
    for m, v in report["methods"].items():
        print(f"  {m:17s} mean of domains {v['spearman_mean_of_domains']} {v['ci95_mean_of_domains']}  "
              f"overall {v['spearman_overall']} {v['ci95_overall']}  nDCG@10 {v['ndcg@10_mean_of_domains']}")
        print(f"  {'':17s} " + ", ".join(f"{d} {x['spearman']}" for d, x in v["per_domain"].items()))
    for hid, h in report["hypotheses"].items():
        detail = f"diff {h['difference']} {h['ci95']}" if "difference" in h else str(h["per_method"])
        print(f"  {hid} {h['claim']}: {'SUPPORTED' if h['supported'] else 'not supported'}  {detail}")
    print("fairness:", report["fairness_private_text"])
    print("cost:", report["cost"])


if __name__ == "__main__":
    main()
