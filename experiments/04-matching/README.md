# Experiment 04 — matching and ranking (Phase 3)

Plan: [`docs/phase-3-plan.md`](../../docs/phase-3-plan.md). Every output here is counts only. No
resume text and no per-resume score is written, because CareerCorpus holds real people's
resumes and stays in `dataset/raw/` (git-ignored).

## Step 3.1 — CareerCorpus ready to rank

```bash
.venv/Scripts/python.exe -I -X utf8 experiments/04-matching/prepare_careercorpus.py          # check the split
.venv/Scripts/python.exe -I -X utf8 experiments/04-matching/prepare_careercorpus.py --write  # first time only
```

- **Loader** — `hiresense/careercorpus.py` reads the sheet with zipfile + ElementTree (no new
  dependency). Each resume is known by its **spreadsheet row**. The ID column cannot be used:
  Excel stored the IDs as numbers, so 225 are in scientific notation and two collapsed into one.
  `Record.text()` joins Education / Skills and Achievements / Experience under headings.
  `Record.score` is the two experts' mean.
- **Personal data** — `hiresense/redact.py` removes labelled fields (date of birth, age, sex,
  marital status, nationality, religion, parent's name, passport) and contact details (e-mail,
  phone, links). Every matcher reads the text that comes out. Ordinary words that only look
  personal ("single-handedly", "female students", "LinkedIn") are kept.
- **Split** — `dataset/splits/careercorpus.json` holds row numbers only, with the sheet's
  sha256. Each domain × level stratum is shuffled with its own string seed. Scores are not used,
  and the result does not depend on file order. The script fails if the split stops reproducing.
- **Job descriptions** — `dataset/jobs/careercorpus/` has one per domain plus a line per level.
  They were written before any score or resume text was seen, and are locked
  ([README](../../dataset/jobs/careercorpus/README.md)).

### Result (`output/careercorpus-prep.json`)

| | |
|---|---|
| Resumes loaded | **302** of 302 |
| Dev / test | **100 / 202**, stratified by domain × level (15 strata, smallest: 2 resumes → 1 / 1) |
| Personal data removed | **0** — the corpus has no personal-data fields |
| Median words per section | education 17 · skills 34 · experience 43 |

- **CareerCorpus is already cleaned.** It is not like the raw resumes behind findings #9 (those
  numbers come from Mehyaar). A scan for personal-data patterns found 9 cells, and every hit
  was an ordinary word: "LinkedIn" twice, "Street", "address", "single" three times,
  "citizenship", and one number pattern. The redactor removes nothing from them, as intended. It
  is still the first step of every matcher, because the Kaggle PDFs used later do carry such
  fields.
- **The texts are short excerpts** (about 95 words per resume), not full resumes. A matcher
  sees little text, which limits methods that need context, such as embeddings and an LLM judge.
- Strata are uneven: Research Assistant is entry level only (51), and Finance has no entry level.
  Per-domain numbers will rest on 20–34 test resumes.
