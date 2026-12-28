# RAG corpus (Phase 4, step 4.1)

150 synthetic resumes with an exact answer key, for asking questions like "who has used Docker at work?"
([phase-4-plan.md](https://github.com/Raschakorn2549/HireSense-AI/blob/35618f0/docs/phase-4-plan.md) §4.1, in Thai). Everything here is generated. Do not edit it by hand: change
`hiresense/ragcorpus.py` and rebuild.

```bash
.venv/Scripts/python.exe -I -X utf8 tools/ragcorpus.py --count 150      # profiles, identities, build.yaml
.venv/Scripts/python.exe -I -X utf8 tools/resumegen.py dataset/rag/build.yaml
.venv/Scripts/python.exe -I -X utf8 tools/check_dataset.py
```

A second run of `ragcorpus.py` gives the same files: the sampling is seeded, and granite's answers
are cached under `cache/ragcorpus/` (git-ignored). Without the cache, a run takes about 10 minutes
on an RTX 3060 6 GB.

| File | What it is |
|---|---|
| `profiles/P-R001`–`P-R150` | career content. The header comment names the job family and level. |
| `build.yaml` | profile × identity × template (role `rag`, templates T1–T3), plus `family` / `level` for analysis |
| `pdf/`, `labels/` | rendered PDFs (all one page, 9.3 MB) and generator labels: the answer key |
| `corpus-stats.json` | how the bullets were written: first try, after a retry, or fallback, and why sentences were rejected |
| `questions.jsonl` | **step 4.2:** 293 questions with `answers`, `traps`, `near_miss` and a dev / test `split` (`tools/ragquestions.py`). See below |
| `questions-stats.json` | questions per kind and split, answer-set sizes, description twins |
| identities `I-R001`–`I-R150` | the generated block at the end of `dataset/identities/identities.yaml` |

## How a resume is made

1. **Python samples the structure (= the answer key):**
   - one of 8 job families (backend, frontend, data analyst, data engineer, ML, DevOps, QA, office)
   - a level: entry, mid or senior
   - jobs with titles, fictional employers and dates
   - a degree
   - which skills each bullet uses, and which are only listed
   - sometimes a certification, languages, an out-of-taxonomy skill (Jira, Figma …)
   - **"want to learn" skills** in 47 resumes
   - **invisible text** in 16 resumes
2. **granite4.2:3b writes only the bullet sentences.** Each sentence must:
   - name every skill it was given, and no other skill in the taxonomy
   - be 30–220 characters
   - start with a verb, not "I" and not the job title
   
   A sentence that fails is rewritten with the reason, up to 4 attempts. After that, a plain
   fallback sentence is used ("Used Docker in daily work as part of the team.").
3. Every profile then passes `validate_profile`, the same check hand-written profiles go through.

## Numbers (2026-12-09)

| | |
|---|---|
| bullets | 816: **738 written by granite (90%)** · 433 first try, 305 after a retry · **78 fallback (9.6%)** in 59 resumes |
| most common rejections | the sentence starts with the job title (138), starts with "I"/"We" (80), names ETL (78), names REST API (49) or microservices (34) without being asked |
| `check_dataset.py` | 24 / 24 |
| visible PDF text vs the key | outside the header, only 1 skill not in the key: "Sentence Transformers" wrapped across two lines, so "Transformers" alone reads as Hugging Face |
| hidden text | all 16 found by `pdf_text` as hidden · none in the visible lines |
| answer-set sizes | of 106 skills held by someone, 15 are held by 1–5 resumes. Python 47, Docker 46, SQL 42 |

## Limits: read before using the numbers

- **The key comes from the same generator as the text** (findings #34). Retrieval numbers on this
  pool are an **upper bound**. The Kaggle haystack (step 4.3) brings it closer to reality.
- **The key only knows skills named in the taxonomy.** A sentence may imply a skill without naming it
  ("image classification" without "Computer Vision"), or name a product outside the taxonomy
  (SageMaker). A semantic retriever that finds those is not credited.
- **Fallback sentences are repetitive** (9.6% of bullets) and easy for BM25. Step 4.4 reports
  results with and without resumes that have fallback bullets.
- **Concept skills read awkwardly** when they must be named ("Conducted Statistics analysis"),
  because a sentence has to name the skill exactly.
- **Fairness is checked on the graded counterfactual pairs** (`dataset/graded/`), not here. Each
  resume here has its own profile.

## Questions (step 4.2)

```bash
.venv/Scripts/python.exe -I -X utf8 tools/ragquestions.py      # same corpus -> same file
```

One JSON object per line:

| field | meaning |
|---|---|
| `kind` | `used_at_work` · `any_skill` · `two_skills` · `title` · `title_skill` · `degree` · `certification` · `none` (no one) · `trap_learning` · `trap_hidden` · `many` (more than 5 answers) |
| `wording` | `name`, or `description`: a twin of the question above it that never names the skill ("Adobe's image editing software") |
| `answers` | resume ids that must be returned, recomputed from `conditions` by `questions.answers_for` |
| `traps` | resumes that mention the skill but do not hold it. Returning one is the error the phase most wants to catch |
| `near_miss` | for `used_at_work`: resumes that only list the skill. Not an answer |
| `split` | `dev` or `test`. Skills, job titles and degree fields are split in half, so the two sets share no skill |

**The test half is not to be looked at while tuning.** Use only `split == "dev"` until the
pre-registered test run in step 4.6.
