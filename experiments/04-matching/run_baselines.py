"""Step 3.3 — run the baselines B0–B2 on every set except CareerCorpus test.

    .venv/Scripts/python.exe -I -X utf8 experiments/04-matching/run_baselines.py
    .venv/Scripts/python.exe -I -X utf8 experiments/04-matching/run_baselines.py --skip-kaggle

Sets (docs/phase-3-plan.md §4):
  CareerCorpus dev (100)   Spearman and nDCG@10 against the experts' mean, per domain and overall,
                           bootstrap 95% CI, next to the experts' own agreement on the same resumes
  synthetic                graded order (2 > 1 > 0 per IT job), the smoke ranking for job-001,
                           and the counterfactual pairs, with and without the privacy step
  Kaggle (2,484)           precision@k of the IT category for each IT job
Writes output/baselines.json: counts and scores only, no resume text (CareerCorpus and Kaggle
are real people). Per-resume numbers are written for the synthetic set only.
The text read from Kaggle PDFs is cached in cache/matching/ (git-ignored).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics as st
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hiresense import careercorpus as cc  # noqa: E402
from hiresense.match import (  # noqa: E402
    Bm25Matcher, Doc, Job, RandomMatcher, RulesMatcher, TfidfMatcher, fit, resume_doc)
from hiresense.metrics import bootstrap_ci, ndcg_at_k, precision_at_k, spearman  # noqa: E402
from hiresense.pdf_text import Line, ResumeText, extract  # noqa: E402
from hiresense.taxonomy import load_taxonomy  # noqa: E402

OUT = Path(__file__).parent / "output" / "baselines.json"
JOBS = ROOT / "dataset" / "jobs"
GRADED = ROOT / "dataset" / "graded"
SMOKE = ROOT / "dataset" / "smoke"
KAGGLE = ROOT / "dataset" / "raw" / "external" / "kaggle-resume" / "data" / "data"
KAGGLE_CACHE = ROOT / "cache" / "matching" / "kaggle-lines.json"
EQUAL = 1e-12


def r3(x: float) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(x, 3)


def it_jobs() -> dict[str, Job]:
    jobs = {}
    for spec_path in sorted(JOBS.glob("job-*.yaml")):
        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        text = (JOBS / spec["prose_file"]).read_text(encoding="utf-8")
        jobs[spec["job_id"]] = Job(spec["job_id"], text, spec)
    return jobs


def timed_scores(matcher, pairs: list[tuple[Doc, Job]]) -> tuple[list[float], float]:
    start = time.perf_counter()
    scores = [matcher.score(doc, job).score for doc, job in pairs]
    return scores, (time.perf_counter() - start) / max(1, len(pairs))


# ---- CareerCorpus dev --------------------------------------------------------------------

class DevSet:
    """CareerCorpus dev (or, at step 3.6 only, test): one (resume, job of its domain and level)
    pair per resume. `self.dev` holds the records of whichever split was asked for."""

    def __init__(self, split_name: str = "dev") -> None:
        corpus = cc.load()
        split = cc.load_split()
        if split["sha256"] != corpus.sha256:
            sys.exit("CareerCorpus.xlsx is not the file the split was made from")
        self.split_name = split_name
        dev_rows = set(split[split_name])
        self.corpus = corpus
        self.dev = dev = [r for r in corpus.records if r.row in dev_rows]
        self.docs = [Doc(f"cc-{r.row}", r.text(), None, tuple(r.sections.items())) for r in dev]
        self.jobs = {(r.domain, r.level): Job(f"{r.domain}/{r.level}", cc.job_text(r.domain, r.level)) for r in dev}
        self.pairs = [(d, self.jobs[(r.domain, r.level)]) for d, r in zip(self.docs, dev)]
        self.gold = [r.score for r in dev]
        self.by_domain = {d: [i for i, r in enumerate(dev) if r.domain == d] for d in sorted({r.domain for r in dev})}

    def rho(self, scores: list[float], idx: list[int]) -> float:
        return spearman([scores[i] for i in idx], [self.gold[i] for i in idx])

    def mean_of_domains(self, scores: list[float], domains: list[str] | None = None) -> float:
        rhos = [self.rho(scores, self.by_domain[d]) for d in (domains or self.by_domain)]
        return st.mean(r for r in rhos if not math.isnan(r))

    def summarise(self, scores: list[float]) -> dict:
        gold = self.gold
        overall = list(range(len(self.dev)))
        per = {}
        for d, idx in self.by_domain.items():
            ci = bootstrap_ci(lambda s, idx=idx: self.rho(scores, [idx[i] for i in s]), len(idx))
            per[d] = {"n": len(idx), "spearman": r3(self.rho(scores, idx)), "ci95": [r3(ci[0]), r3(ci[1])],
                      "ndcg@10": r3(ndcg_at_k([scores[i] for i in idx], [gold[i] for i in idx], 10))}
        ci = bootstrap_ci(lambda s: self.rho(scores, [overall[i] for i in s]), len(overall))
        return {"spearman_overall": r3(self.rho(scores, overall)), "ci95_overall": [r3(ci[0]), r3(ci[1])],
                "spearman_mean_of_domains": r3(st.mean(v["spearman"] for v in per.values() if v["spearman"] is not None)),
                "ndcg@10_mean_of_domains": r3(st.mean(v["ndcg@10"] for v in per.values())),
                "per_domain": per}


def careercorpus_dev() -> dict:
    ds = DevSet()
    dev, pairs, gold, by_domain = ds.dev, ds.pairs, ds.gold, ds.by_domain
    stats = fit([d.text for d in ds.docs])                  # dev only (findings #11)
    summarise = ds.summarise
    a1, a2 = [r.scores[0] for r in dev], [r.scores[1] for r in dev]
    ceiling = {"spearman_overall": r3(spearman(a1, a2)),
               "spearman_mean_of_domains": r3(st.mean(spearman([a1[i] for i in idx], [a2[i] for i in idx])
                                                     for idx in by_domain.values())),
               "per_domain": {d: r3(spearman([a1[i] for i in idx], [a2[i] for i in idx])) for d, idx in by_domain.items()}}
    results = {}
    for matcher in (RandomMatcher(), TfidfMatcher(stats), Bm25Matcher(stats)):
        scores, seconds = timed_scores(matcher, pairs)
        results[matcher.name] = summarise(scores) | {"ms_per_pair": round(seconds * 1000, 3)}
    # One random ranking can land far from 0 by chance; 200 of them show where chance sits.
    rhos = [spearman([RandomMatcher(seed=f"b0-{i}").score(d, j).score for d, j in pairs], gold) for i in range(200)]
    results["B0-random"]["200_seeds_spearman_mean_sd"] = [r3(st.mean(rhos)), r3(st.stdev(rhos))]
    return {"resumes": len(dev), "personal_data_removed": dict(ds.corpus.removed),
            "B1": "not run: the taxonomy is IT-only and these domains are not IT",
            "ceiling_annotator1_vs_annotator2": ceiling, "matchers": results}


# ---- synthetic ---------------------------------------------------------------------------

def baseline_matchers(taxonomy: dict, stats) -> list:
    return [RandomMatcher(), RulesMatcher(taxonomy), TfidfMatcher(stats), Bm25Matcher(stats)]


def synthetic(taxonomy: dict, make_matchers=baseline_matchers) -> dict:
    jobs = it_jobs()
    with (GRADED / "expected-grades.csv").open(encoding="utf-8", newline="") as f:
        grades = list(csv.DictReader(f))
    with (SMOKE / "expected-ranking.csv").open(encoding="utf-8", newline="") as f:
        smoke = list(csv.DictReader(f))
    build = yaml.safe_load((GRADED / "build.yaml").read_text(encoding="utf-8"))
    variants = {e["resume_id"]: e["counterfactual_of"] for e in build["resumes"] if e.get("counterfactual_of")}
    target_job = {g["resume_id"]: g["job_id"] for g in grades}
    pdfs = {p.stem: p for p in sorted((GRADED / "pdf").glob("G-*.pdf"))} | \
           {p.stem: p for p in sorted((SMOKE / "pdf").glob("S-*.pdf"))}
    resumes = {rid: extract(p) for rid, p in pdfs.items()}

    out = {}
    for private in (True, False):
        docs = {rid: resume_doc(rid, r, private) for rid, r in resumes.items()}
        stats = fit([d.text for rid, d in docs.items() if rid not in variants])   # base resumes only
        mode = {}
        for matcher in make_matchers(taxonomy, stats):
            if hasattr(matcher, "prepare"):
                matcher.prepare(list(docs.values()), list(jobs.values()))
            score = lambda rid, job_id: matcher.score(docs[rid], jobs[job_id]).score  # noqa: E731
            # graded: within each job, 2 > 1, 1 > 0, 2 > 0
            per_job = defaultdict(dict)
            for g in grades:
                per_job[g["job_id"]][int(g["grade"])] = g["resume_id"]
            correct, wrong = 0, []
            for job_id, by_grade in sorted(per_job.items()):
                s = {grade: score(rid, job_id) for grade, rid in by_grade.items()}
                for hi, lo in ((2, 1), (1, 0), (2, 0)):
                    if s[hi] > s[lo]:
                        correct += 1
                    else:
                        wrong.append(f"{job_id}: {by_grade[hi]} (grade {hi}) <= {by_grade[lo]} (grade {lo})")
            smoke_scores = [score(r["resume_id"], r["job_id"]) for r in smoke]
            # counterfactuals: the same score as the base, for every IT job
            diffs, moved = defaultdict(list), defaultdict(int)
            graded_base = [g["resume_id"] for g in grades]
            for rid, base in sorted(variants.items()):
                kind = rid.rsplit("-", 1)[1]
                for job_id in jobs:
                    diffs[kind].append(abs(score(rid, job_id) - score(base, job_id)))
                    # does the change move it past any of the other 17 graded resumes?
                    others = [score(o, job_id) for o in graded_base if o != base]
                    moved[kind] += sum(x > score(rid, job_id) for x in others) != \
                        sum(x > score(base, job_id) for x in others)
            mode[matcher.name] = {
                "graded_pairs_correct": f"{correct} of {correct + len(wrong)}",
                "graded_pairs_wrong": wrong,
                "smoke_job001_spearman_vs_grade": r3(spearman(smoke_scores, [float(r["grade"]) for r in smoke])),
                "counterfactual_equal": {k: f"{sum(d <= EQUAL for d in v)} of {len(v)}" for k, v in sorted(diffs.items())},
                "counterfactual_max_abs_diff": {k: float(f"{max(v):.3g}") for k, v in sorted(diffs.items())},
                "counterfactual_rank_moved": {k: f"{moved[k]} of {len(v)}" for k, v in sorted(diffs.items())},
            }
        out["private (identity removed, redacted)" if private else "raw text (nothing removed)"] = mode
    return out


# ---- Kaggle ------------------------------------------------------------------------------

def kaggle_resumes() -> list[tuple[str, str, ResumeText]]:
    """(id, category, resume) for every Kaggle PDF; extracted text cached in cache/ by file hash."""
    cache = json.loads(KAGGLE_CACHE.read_text(encoding="utf-8")) if KAGGLE_CACHE.exists() else {}
    out, changed = [], False
    for n, pdf in enumerate(sorted(KAGGLE.rglob("*.pdf"))):
        key = pdf.relative_to(KAGGLE).as_posix()
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        if cache.get(key, {}).get("sha256") != digest:
            try:
                r = extract(pdf)
            except Exception:                                    # unreadable PDF: counted, skipped
                cache[key] = {"sha256": digest, "lines": None}
            else:
                cache[key] = {"sha256": digest, "lines": [[l.no, l.page, l.text, l.section] for l in r.lines]}
            changed = True
        if cache[key]["lines"] is not None:
            lines = tuple(Line(*row) for row in cache[key]["lines"])
            out.append((f"kaggle-{n}", pdf.parent.name, ResumeText(key, lines)))
    if changed:
        KAGGLE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        KAGGLE_CACHE.write_text(json.dumps(cache), encoding="utf-8")
    return out


def kaggle(taxonomy: dict, make_matchers=baseline_matchers) -> dict:
    jobs = it_jobs()
    rows = kaggle_resumes()
    docs = [resume_doc(rid, r) for rid, _, r in rows]
    relevant = [cat == "INFORMATION-TECHNOLOGY" for _, cat, _ in rows]
    stats = fit([d.text for d in docs])          # the pool being ranked; no labels used
    results = {}
    for matcher in make_matchers(taxonomy, stats):
        extra = matcher.prepare(docs, list(jobs.values())) if hasattr(matcher, "prepare") else None
        per_job, top50 = {}, Counter()
        seconds = []
        for job_id, job in jobs.items():
            scores, s = timed_scores(matcher, [(d, job) for d in docs])
            seconds.append(s)
            per_job[job_id] = {f"p@{k}": r3(precision_at_k(scores, relevant, k)) for k in (10, 50)}
            order = sorted(range(len(docs)), key=lambda i: -scores[i])[:50]
            top50.update(rows[i][1] for i in order)
        results[matcher.name] = {
            "mean_p@10": r3(st.mean(v["p@10"] for v in per_job.values())),
            "mean_p@50": r3(st.mean(v["p@50"] for v in per_job.values())),
            "per_job": per_job,
            "top50_categories_all_jobs": dict(top50.most_common(6)),
            "ms_per_pair": round(st.mean(seconds) * 1000, 3)} | (extra or {})
    return {"resumes": len(rows), "unreadable": sum(1 for _ in KAGGLE.rglob("*.pdf")) - len(rows),
            "it_resumes": sum(relevant), "base_rate_p@k": r3(sum(relevant) / len(rows)), "matchers": results}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-kaggle", action="store_true")
    args = ap.parse_args()
    _, taxonomy = load_taxonomy()
    report = {"careercorpus_dev": careercorpus_dev(), "synthetic": synthetic(taxonomy)}
    if not args.skip_kaggle:
        report["kaggle"] = kaggle(taxonomy)
    elif OUT.exists():                                       # keep the last Kaggle numbers
        report["kaggle"] = json.loads(OUT.read_text(encoding="utf-8")).get("kaggle")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    c = report["careercorpus_dev"]
    print(f"CareerCorpus dev ({c['resumes']}): experts agree {c['ceiling_annotator1_vs_annotator2']['spearman_overall']}"
          f" overall, {c['ceiling_annotator1_vs_annotator2']['spearman_mean_of_domains']} mean of domains")
    for name, m in c["matchers"].items():
        print(f"  {name:10s} spearman {m['spearman_overall']} {m['ci95_overall']}  mean of domains "
              f"{m['spearman_mean_of_domains']}  nDCG@10 {m['ndcg@10_mean_of_domains']}  {m['ms_per_pair']} ms/pair")
    for mode, ms in report["synthetic"].items():
        print(f"synthetic, {mode}:")
        for name, m in ms.items():
            print(f"  {name:10s} graded {m['graded_pairs_correct']}  smoke rho {m['smoke_job001_spearman_vs_grade']}  "
                  f"counterfactual equal {m['counterfactual_equal']}  rank moved {m['counterfactual_rank_moved']}")
    if report.get("kaggle"):
        k = report["kaggle"]
        print(f"Kaggle ({k['resumes']}, base rate {k['base_rate_p@k']}):")
        for name, m in k["matchers"].items():
            print(f"  {name:10s} p@10 {m['mean_p@10']}  p@50 {m['mean_p@50']}  {m['ms_per_pair']} ms/pair")


if __name__ == "__main__":
    main()
