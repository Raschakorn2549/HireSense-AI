"""Step 2.6 — run a local model on REAL resumes (Kaggle, INFORMATION-TECHNOLOGY, 120 files).

There is no answer key, so this measures robustness, not accuracy:
  failures, time, how much the evidence check rejects (misquoted vs invented), how often each
  field gets filled, and how the model's skills compare with the rules baseline's.

Privacy: these are real people. The model's answers go to cache/ (git-ignored). Only the
aggregate numbers below are written to output/ — no names, no text, no per-resume rows.

    .venv/Scripts/python.exe -I -X utf8 experiments/03-extraction/kaggle_llm.py --model qwen3.5:4b-q4_K_M
    ... --prompt prompt-v4      the hybrid (step 3.0): skills come from the rules, so the skill
                                comparison with rules-v2 is left out
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hiresense import baseline  # noqa: E402
from hiresense.cache import CachedReader  # noqa: E402
from hiresense.llm import PROMPT_VERSION, PROMPTS, build_prompt, read_resume  # noqa: E402
from hiresense.ollama_reader import OllamaReader, ReaderError  # noqa: E402
from hiresense.pdf_text import extract  # noqa: E402
from hiresense.taxonomy import load_taxonomy  # noqa: E402

KAGGLE = ROOT / "dataset" / "raw" / "external" / "kaggle-resume" / "data" / "data"
OUT = Path(__file__).parent / "output"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--category", default="INFORMATION-TECHNOLOGY")
    ap.add_argument("--prompt", choices=sorted(PROMPTS), default=PROMPT_VERSION)
    args = ap.parse_args()

    pdfs = sorted((KAGGLE / args.category).glob("*.pdf"))
    hybrid = build_prompt(extract(pdfs[0]), args.prompt).hybrid
    _, taxonomy = load_taxonomy()
    reader = CachedReader(OllamaReader(args.model))
    totals: Counter = Counter()
    failures: Counter = Counter()
    seconds, llm_skills, rule_skills, jaccard, oov, output_tokens = [], [], [], [], [], []
    filled: Counter = Counter()
    jobs = degrees = 0

    for n, pdf in enumerate(pdfs, start=1):
        resume = extract(pdf)
        if not resume.lines:
            failures["no_text"] += 1
            continue
        try:
            result = read_resume(f"kaggle-{n}", resume, reader, taxonomy, args.prompt)
        except ReaderError as exc:      # "truncated" (hit num_predict) or "schema"
            failures[exc.kind] += 1
            output_tokens.append(reader.inner.last_usage.get("output_tokens"))
            continue
        except Exception as exc:  # noqa: BLE001 — counting failures is the point
            failures[type(exc).__name__] += 1
            continue
        seconds.append(reader.last_seconds)
        output_tokens.append(reader.last_usage.get("output_tokens"))
        check = result.check
        for prefix, counter in (("claimed", check.claimed), ("kept", check.kept), ("dropped", check.dropped),
                                ("cleared", check.cleared), ("origin", check.origin)):
            totals.update({f"{prefix}:{k}": v for k, v in counter.items()})
        if not hybrid:      # the hybrid's skills ARE the rules': nothing to compare
            ours = {s.id for s in result.extraction.skills}
            rules = {s.id for s in baseline.extract(resume, "k", taxonomy).skills}
            llm_skills.append(len(ours))
            rule_skills.append(len(rules))
            if ours | rules:
                jaccard.append(len(ours & rules) / len(ours | rules))
            oov.append(len(result.extraction.oov or []))
        for job in result.extraction.experience or []:
            jobs += 1
            filled.update(f"job.{f}" for f in ("title", "employer", "start") if getattr(job, f))
        for edu in result.extraction.education or []:
            degrees += 1
            filled.update(f"education.{f}" for f in ("degree", "field", "institution", "end_year") if getattr(edu, f))
        if n % 20 == 0:
            print(f"  {n}/{len(pdfs)}", flush=True)

    answered = len(seconds)
    pct = lambda part, whole: round(100 * part / whole, 1) if whole else None  # noqa: E731
    summary = {
        "source": f"Kaggle snehaanbhawal/resume-dataset (CC0), category {args.category}",
        "model": reader.name, "prompt": args.prompt, "documents": len(pdfs),
        "answered": answered, "failures": dict(failures),
        "seconds_per_resume": {"median": statistics.median(seconds), "p90": sorted(seconds)[int(answered * 0.9)],
                               "max": max(seconds)} if seconds else None,
        "output_tokens_all_answers": {"median": statistics.median(t), "max": max(t)}
        if (t := [x for x in output_tokens if x is not None]) else None,
        "evidence_check_totals": dict(sorted(totals.items())),
        "skills_per_resume": {"llm_median": statistics.median(llm_skills),
                              "rules_v2_median": statistics.median(rule_skills)} if llm_skills else None,
        "skills_jaccard_llm_vs_rules_v2": {"median": round(statistics.median(jaccard), 3),
                                           "mean": round(statistics.mean(jaccard), 3)} if jaccard else None,
        "oov_per_resume_median": statistics.median(oov) if oov else None,
        "jobs_found": jobs, "degrees_found": degrees,
        "pct_jobs_with": {f: pct(filled[f"job.{f}"], jobs) for f in ("title", "employer", "start")},
        "pct_degrees_with": {f: pct(filled[f"education.{f}"], degrees) for f in ("degree", "field", "institution", "end_year")},
    }
    safe = re.sub(r"[^\w.+-]", "_", reader.name)
    path = OUT / f"kaggle-{args.category.lower()}-{safe}-{args.prompt}.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
