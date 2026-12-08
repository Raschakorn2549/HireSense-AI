"""Step 3.4 — B3 embeddings on every set except CareerCorpus test.

    .venv/Scripts/python.exe -I -X utf8 experiments/04-matching/run_embeddings.py
    .venv/Scripts/python.exe -I -X utf8 experiments/04-matching/run_embeddings.py --skip-kaggle

Needs Ollama with qwen3-embedding:0.6b and bge-m3. Vectors are cached in cache/embeddings.sqlite
(git-ignored), so a rerun only reads them. The sets and measurements are the ones in
run_baselines.py, imported from it, so B3 is measured exactly as B0–B2 were.

CareerCorpus dev, per model:
  whole text                      one vector per resume
  sections, equal weights         education / skills / experience embedded apart, cosines averaged
  <section> only                  one section alone: which part carries the signal
  weights tuned on dev            the best of a 0.1 grid on dev itself: optimistic, in-sample
  leave-one-domain-out weights    tuned on five domains, scored on the sixth: an honest estimate
Writes output/embeddings.json: counts and scores only, no resume text.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics as st
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hiresense.embed import MODELS, CachedEmbedder, EmbeddingMatcher, OllamaEmbedder, combine  # noqa: E402
from hiresense.taxonomy import load_taxonomy  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_baselines", Path(__file__).with_name("run_baselines.py"))
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)
r3 = rb.r3

OUT = Path(__file__).parent / "output" / "embeddings.json"
SECTIONS = ("education", "skills", "experience")
EQUAL = tuple((s, 1.0) for s in SECTIONS)
# every weighting in steps of 0.1 that sums to 1 (66 of them)
GRID = [tuple(zip(SECTIONS, (a / 10, b / 10, (10 - a - b) / 10)))
        for a, b in product(range(11), repeat=2) if a + b <= 10]


def careercorpus_dev(embedders: dict) -> dict:
    ds = rb.DevSet()
    jobs = list(ds.jobs.values())
    out = {}
    for name, emb in embedders.items():
        whole = EmbeddingMatcher(emb)
        sections = EmbeddingMatcher(emb, EQUAL, "sections")
        prep_whole = whole.prepare(ds.docs, jobs)
        prep_sections = sections.prepare(ds.docs, jobs)
        sims = [sections.section_sims(d, j) for d, j in ds.pairs]

        def scores(weights) -> list[float]:
            return [combine(s, weights).score for s in sims]

        def tuned(domains: list[str]) -> tuple:
            return max(GRID, key=lambda w: ds.mean_of_domains(scores(w), domains))   # first best on ties

        variants = {
            "whole text": ds.summarise([whole.score(d, j).score for d, j in ds.pairs]) | prep_whole,
            "sections, equal weights": ds.summarise(scores(EQUAL)) | prep_sections,
        }
        for s in SECTIONS:
            variants[f"{s} only"] = ds.summarise(scores(((s, 1.0),)))
        best = tuned(list(ds.by_domain))
        variants["sections, weights tuned on dev (optimistic)"] = ds.summarise(scores(best)) | {"weights": dict(best)}
        held = {}
        for d, idx in ds.by_domain.items():
            w = tuned([o for o in ds.by_domain if o != d])
            held[d] = {"weights": dict(w), "spearman": r3(ds.rho(scores(w), idx))}
        variants["sections, leave-one-domain-out weights"] = {
            "spearman_mean_of_domains": r3(st.mean(v["spearman"] for v in held.values())), "per_domain": held}
        out[name] = variants
    return {"resumes": len(ds.dev), "models": out}


def b3_matchers(embedders: dict):
    def make(taxonomy, stats) -> list:
        return [m for emb in embedders.values()
                for m in (EmbeddingMatcher(emb), EmbeddingMatcher(emb, EQUAL, "sections"))]
    return make


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-kaggle", action="store_true")
    ap.add_argument("--models", default=",".join(MODELS))
    args = ap.parse_args()
    embedders = {m: CachedEmbedder(OllamaEmbedder(m)) for m in args.models.split(",")}
    _, taxonomy = load_taxonomy()

    report = {"models": {m: {"digest": e.inner.digest, "num_ctx": e.inner.spec.num_ctx,
                             "query_prefix": e.inner.spec.query_prefix,
                             "document_prefix": e.inner.spec.document_prefix} for m, e in embedders.items()},
              "careercorpus_dev": careercorpus_dev(embedders),
              "synthetic": rb.synthetic(taxonomy, b3_matchers(embedders))}
    if not args.skip_kaggle:
        report["kaggle"] = rb.kaggle(taxonomy, b3_matchers(embedders))
    elif OUT.exists():
        report["kaggle"] = json.loads(OUT.read_text(encoding="utf-8")).get("kaggle")
    report["cache"] = {m: {"hits": e.hits, "misses": e.misses} for m, e in embedders.items()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    c = report["careercorpus_dev"]
    print(f"CareerCorpus dev ({c['resumes']}):")
    for model, variants in c["models"].items():
        for name, v in variants.items():
            extra = f"  weights {v['weights']}" if "weights" in v else ""
            overall = f"spearman {v['spearman_overall']} {v['ci95_overall']}  " if "spearman_overall" in v else ""
            print(f"  {model:22s} {name:46s} {overall}mean of domains {v['spearman_mean_of_domains']}{extra}")
        per = variants["whole text"]["per_domain"]
        print(f"  {'':22s} whole text per domain: " + ", ".join(f"{d} {per[d]['spearman']}" for d in per))
    for mode, ms in report["synthetic"].items():
        print(f"synthetic, {mode}:")
        for name, m in ms.items():
            print(f"  {name:34s} graded {m['graded_pairs_correct']}  smoke rho {m['smoke_job001_spearman_vs_grade']}  "
                  f"counterfactual equal {m['counterfactual_equal']}  max diff {m['counterfactual_max_abs_diff']}  "
                  f"rank moved {m['counterfactual_rank_moved']}")
    if report.get("kaggle"):
        k = report["kaggle"]
        print(f"Kaggle ({k['resumes']}, base rate {k['base_rate_p@k']}):")
        for name, m in k["matchers"].items():
            print(f"  {name:34s} p@10 {m['mean_p@10']}  p@50 {m['mean_p@50']}  too long {m.get('too_long')} of "
                  f"{m.get('texts_embedded')}  embed {m.get('embed_seconds')} s  {m['ms_per_pair']} ms/pair")
    print("cache:", report["cache"])


if __name__ == "__main__":
    main()
