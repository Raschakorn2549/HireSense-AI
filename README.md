# HireSense AI

An AI assistant for recruiters that reads resumes, ranks candidates against a job,
answers questions about the candidate pool with citations, and drafts follow-up work —
built as a learning project in **LLM engineering, RAG and agents**.

> **Decision support only.** HireSense never accepts or rejects a candidate, never acts
> without a human approving it, and every fact it states about a candidate must point
> back to a line in that candidate's resume.

## Status

| Phase | Feature | Focus | Status |
|---|---|---|---|
| 1 | Data | dataset quality, synthetic resume generator | ✅ done |
| 2 | Read a resume into structured data | LLM structured output, local models | ✅ done |
| 3 | Match and rank candidates | embeddings, LLM reranking, ML baselines | ⏳ next |
| 4 | Ask questions about the candidate pool | RAG with citations | ⏳ |
| 5 | HR assistant | LangGraph agent with human approval | ⏳ |
| 6 | API, UI, deployment | FastAPI | ⏳ |

Plan: [`docs/00-project-charter.md`](docs/00-project-charter.md) ·
per-phase evaluation: [`docs/01-roadmap.md`](docs/01-roadmap.md) ·
what we have learned so far: [`docs/02-findings.md`](docs/02-findings.md)

## How it is evaluated

Every phase reports at least one number against a simpler baseline.

- **Synthetic resumes with known answers.** `tools/resumegen.py` renders resumes from a
  structured profile, so the ground truth is known by construction. It also builds
  counterfactual pairs that differ only in name, gender, age, religion and nationality —
  matching scores must not change.
- **Expert judgements.** Candidate ranking is compared with two human experts' scores
  from CareerCorpus (CC-BY-4.0). The experts agree with each other at Pearson 0.79, which
  is the ceiling we report against.
- **Real resumes** (used locally, never committed) check that parsing survives layouts we
  did not design.

## Selected findings from Phase 1

- A dataset advertised as manually annotated turned out to have **2% real skills** among
  538,482 "SKILL" labels (`is`, `can`, `gmail` were labelled as skills). Its labels are not used.
- Our synthetic resumes were **~6× shorter** than real tech resumes and contained **none** of
  the personal details 16–66% of real resumes carry. The generator now supports both.
- The skill alias `js` matched inside `Node.js`; `sql` inside `SQL Server`. Skill matching
  resolves overlaps **longest match first**.
- Text hidden with `color: transparent` reports as **black** to PDF extractors, so
  colour-based detection of hidden keywords fails.


## Selected findings from Phase 2

- A local 4B model (qwen3.5:4b, 6 GB GPU) read synthetic test resumes with job title + employer
  F1 **1.0** and **0 invented values** — every value must quote the line it came from, and a checker
  drops what it cannot find. It did not beat simple rules at skills (0.925).
- On 120 real IT resumes, **38% of answers hit the output-token cap**: the model listed 40 skills
  with quotes before it reached jobs and education. Next phase: rules for skills, LLM for structure.
- LangChain's JSON parser **silently closes a truncated answer** and validates it as complete;
  the reader now checks Ollama's `done_reason`.
- Temperature 0 with a fixed seed was not fully deterministic (1 of 28 answers changed between
  runs), so results are reproduced from a cache of raw answers.

Full list with evidence: [`docs/02-findings.md`](docs/02-findings.md).

## Repository layout

```text
docs/          plan, roadmap, findings, annotation guide (v1 plan in docs/archive/)
tools/         resume generator, dataset checker, taxonomy cheat sheet, PDF templates
dataset/       taxonomy, job descriptions, synthetic resumes and their labels
               dataset/raw/ holds external data and is git-ignored
experiments/   reproducible experiments with their scripts and aggregate results
```

## Running the tools

Requires Python 3.12 and Microsoft Edge (used to print PDFs; no Chromium download needed).

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

```bash
# render the smoke set and check that re-rendering gives identical bytes
.venv/Scripts/python.exe -I -X utf8 tools/resumegen.py dataset/smoke/build.yaml --verify-determinism

# run the 22 dataset integrity checks
.venv/Scripts/python.exe -I -X utf8 tools/check_dataset.py
```

`-X utf8` is required on Windows with a Thai locale (console code page cp874).

## Stack

Python 3.12 · LangChain + LangGraph · Ollama (local LLMs) · FastAPI · Playwright + Edge
(test PDFs) · pypdfium2 / pdfplumber
