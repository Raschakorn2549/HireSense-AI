# Plan v1 (2026-11-16 → 2026-12-01) — archived

These documents describe the first plan for HireSense AI: a research-style
evaluation design that required ~13 hours of manual labelling (30 resumes +
180 ranking judgements) before any model was built.

They were replaced on 2026-12-01 when the learning goal was clarified as
**AI Engineer: LLM, RAG, Agents** (see `docs/00-project-charter.md`).
They are kept because the tooling in `tools/` and the experiments in
`experiments/` were built against them, and their reasoning is still useful.

| File | What it was | Still used? |
|---|---|---|
| 00-project-charter.md | first charter | replaced by docs/00 |
| 01-evaluation-plan.md | full evaluation design (metrics, fairness, leakage) | ideas carried into docs/01; fairness section still applies |
| 02-dataset-strategy.md | Tier A/B/C design, experiments 01–02 results | experiment results summarised in docs/02-findings.md |

`docs/03-annotation-guidelines.md` and `docs/04-related-work.md` were NOT
archived: both are still in use.
