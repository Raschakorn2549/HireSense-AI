"""Step 4.6 — the pre-registered run on the TEST questions (preregistration-4.6.md).

    .venv/Scripts/python.exe -I -X utf8 experiments/05-rag/run_test.py --split dev    # dry run
    .venv/Scripts/python.exe -I -X utf8 experiments/05-rag/run_test.py --split test   # once

What is run, measured and claimed is fixed in preregistration-4.6.md, committed before test is
opened. The dry run on dev must reproduce the dev numbers of steps 4.4–4.5.

The test run refuses to start
  * if the working tree is not clean (the code that touches test must be in git);
  * if preregistration-4.6.md is not in the HEAD commit;
  * if output/test-run.json exists, unless --rerun-reason is given (it is written into the file).

Writes output/test-dryrun-dev.json or output/test-run.json: counts and means only.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(HERE)]

import run_answer  # noqa: E402
import run_haystack  # noqa: E402
import run_retrieval  # noqa: E402

PREREG = HERE / "preregistration-4.6.md"
OUT = {"dev": HERE / "output" / "test-dryrun-dev.json", "test": HERE / "output" / "test-run.json"}

# ---- fixed before test is opened (preregistration-4.6.md) --------------------------------
K_MAIN = 20
HYPOTHESES = {   # name: (where the paired difference is found, the claim)
    "H1": ("haystack", "synthetic + kaggle", "rrf(bm25+dense-bge-m3) - bm25 [description]",
           "hybrid > BM25 on description-worded questions, among the Kaggle resumes"),
    "H2": ("retrieval", None, "section/bm25 - section/dense-bge-m3 [main]",
           "BM25 > dense bge-m3 on name-worded questions"),
    "H3": ("retrieval", None, "section/bm25 - window/bm25 [main]",
           "section chunks > window chunks with BM25 on name-worded questions"),
    "H4": ("answers", None, "f1_k20_minus_k10", "answer F1 at k = 20 > at k = 10"),
}
NULL = ("retrieval", None, "section/rrf(bm25+dense-bge-m3) - section/bm25 [main]",
        "hybrid vs BM25 on name-worded questions: expected not distinguishable")
TARGETS = {   # plan §5, for answer-v3 at K_MAIN
    "faithfulness_before_cut >= 0.90": lambda e: e["faithfulness_before_cut"]["share"] >= 0.90,
    "no-one questions answered empty >= 0.90": lambda e: e["abstention"]["share"] >= 0.90,
    "trap resumes picked = 0": lambda e: e["traps"]["picked"] == 0,
    "shown but unverifiable = 0": lambda e: e["shown_unverified"] == 0,
}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def guard(rerun_reason: str | None) -> None:
    if git("status", "--porcelain"):
        sys.exit("refusing: commit everything first, so the code that touches test is in git")
    if subprocess.run(["git", "cat-file", "-e", f"HEAD:{PREREG.relative_to(ROOT).as_posix()}"],
                      cwd=ROOT, capture_output=True).returncode:
        sys.exit("refusing: preregistration-4.6.md is not in the HEAD commit")
    if OUT["test"].exists() and not rerun_reason:
        sys.exit("refusing: test was already run; a rerun needs --rerun-reason")


def lookup(report: dict, where: str, pool: str | None, key: str) -> dict:
    if where == "retrieval":
        return report["retrieval"]["paired_differences"][key]
    if where == "haystack":
        return report["haystack"]["results"][pool]["retrievers"][key]
    return report["answers"][key]


def verdicts(report: dict) -> dict:
    out = {}
    for name, (where, pool, key, claim) in HYPOTHESES.items():
        d = lookup(report, where, pool, key)
        out[name] = {"claim": claim, "difference": d["difference"], "ci95": d["ci95"], "n": d["n"],
                     "supported": d["ci95"][0] > 0}
    where, pool, key, claim = NULL
    d = lookup(report, where, pool, key)
    out["null"] = {"claim": claim, "difference": d["difference"], "ci95": d["ci95"], "n": d["n"],
                   "interval_includes_0": d["ci95"][0] <= 0 <= d["ci95"][1]}
    main = report["answers"]["results"][f"k={K_MAIN}"]
    out["targets"] = {t: bool(check(main)) for t, check in TARGETS.items()}
    out["targets"]["counterfactual chunks identical"] = (report["answers"]["fairness_counterfactual_chunks"]["identical_chunks"]
                                                        == report["answers"]["fairness_counterfactual_chunks"]["pairs"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--rerun-reason")
    args = ap.parse_args()
    test = args.split == "test"
    if test:
        guard(args.rerun_reason)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report = {"split": args.split, "commit": git("rev-parse", "HEAD"), "started": started,
              "rerun_reason": args.rerun_reason}
    print("== retrieval", flush=True)
    report["retrieval"] = run_retrieval.run(args.split, allow_test=test)
    print("== haystack", flush=True)
    report["haystack"] = run_haystack.run(args.split, allow_test=test)
    print("== answers", flush=True)
    report["answers"] = run_answer.run(args.split, (10, K_MAIN), allow_test=test)
    report["verdicts"] = verdicts(report)
    report["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    OUT[args.split].write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report["verdicts"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
