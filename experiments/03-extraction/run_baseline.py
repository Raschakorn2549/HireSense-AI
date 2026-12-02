"""Step 2.2 — run both rules baselines on the synthetic resumes and score them.

Writes (synthetic resumes only — no real people):
  output/predictions/<system>/<resume_id>.json      for rules-v1 and rules-v2
  output/scores-<system>.json

Run from the project root:
    .venv/Scripts/python.exe -I -X utf8 experiments/03-extraction/run_baseline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hiresense import baseline  # noqa: E402
from hiresense.evaluate import load_generator_keys, load_human_keys, score  # noqa: E402
from hiresense.pdf_text import extract  # noqa: E402
from hiresense.taxonomy import load_taxonomy  # noqa: E402

PDFS = sorted((ROOT / "dataset" / "smoke" / "pdf").glob("S-*.pdf")) + sorted(
    (ROOT / "dataset" / "pdf" / "eval").glob("E-*.pdf"))
OUT = Path(__file__).parent / "output"


def run(system: str, taxonomy_version, taxonomy) -> dict:
    pred_dir = OUT / "predictions" / system
    pred_dir.mkdir(parents=True, exist_ok=True)
    predictions = {}
    for pdf in PDFS:
        result = baseline.extract(extract(pdf), pdf.stem, taxonomy, system=system)
        predictions[pdf.stem] = result
        (pred_dir / f"{pdf.stem}.json").write_text(result.model_dump_json(indent=2) + "\n",
                                                   encoding="utf-8", newline="\n")
    scores = {"system": system, "taxonomy_version": taxonomy_version,
              "dev (smoke, generator key)": score(predictions, load_generator_keys("dev")).as_dict(),
              "test (eval, generator key)": score(predictions, load_generator_keys("test")).as_dict(),
              "test (5 human labels)": score(predictions, load_human_keys(), human=True).as_dict()}
    path = OUT / f"scores-{system}.json"
    path.write_text(json.dumps(scores, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return scores


def main() -> None:
    taxonomy_version, taxonomy = load_taxonomy()
    fmt = lambda d: "—" if d is None else f"{d['f1']}"  # noqa: E731
    print(f"{'system':9s} {'split':30s} {'skills P/R/F1':>19s} {'listed F1':>9s} {'dates F1':>8s} "
          f"{'degree F1':>9s} {'learn trap':>10s} {'hidden trap':>11s}")
    for system in baseline.SYSTEMS:
        scores = run(system, taxonomy_version, taxonomy)
        for name, s in scores.items():
            if not isinstance(s, dict):
                continue
            sk = s["skills"]
            print(f"{system:9s} {name:30s} {sk['precision']!s:>6}/{sk['recall']!s:>5}/{sk['f1']!s:>5} "
                  f"{fmt(s['skills_listed_only']):>9s} {fmt(s['job_dates']):>8s} "
                  f"{fmt(s['education_degree_and_year']):>9s} {s['trap_learning_goal_extracted']:>10s} "
                  f"{s['trap_hidden_text_extracted']:>11s}")
    print(f"\nwritten: {(OUT / 'scores-<system>.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
