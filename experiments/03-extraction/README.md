# Experiment 03 — reading resumes (Phase 2)

Plan: [phase-2-plan.md](https://github.com/Raschakorn2549/HireSense-AI/blob/35618f0/docs/phase-2-plan.md) (Thai). This folder collects the measurements
for each step. Only aggregate numbers are kept here; Kaggle resumes are real people and stay in
the git-ignored `dataset/raw/`.

## Step 2.1 — PDF to numbered lines (`hiresense/pdf_text.py`)

```bash
.venv/Scripts/python.exe -I -X utf8 -m pytest                                   # 97 tests, synthetic resumes
.venv/Scripts/python.exe -I -X utf8 experiments/03-extraction/kaggle_robustness.py   # -> output/kaggle-robustness.json
```

### Synthetic resumes (14, templates T1–T5)

| Check | Result |
|---|---|
| Labelled skills found on a single line | 102 / 102 (none split by a line wrap) |
| Name, e-mail, phone, pronouns outside header/personal sections | 0 (T2 prints pronouns after Experience — caught by a pattern rule) |
| Hidden-text payload kept out of the lines and reported | E-004 (white) ✓ · experiment 01 page: white, transparent, tiny ✓ |
| Words changed by space restoration (Edge writes real spaces) | 0 |

### Kaggle (2,484 real PDFs)

| | Before space restoration | After |
|---|---|---|
| Glued words per 1,000 (100-file sample; pdfplumber = 1.5) | 42.6 | **1.8** |
| Words found vs pdfplumber (same sample) | −25% | −1% |
| Resumes with summary + skills + experience + education | 53.4% | **86.4%** |
| Experience section found | 83.3% | 99.0% |

Unchanged by the fix: 0 files failed to open · 1 file has no text layer (likely a scan; OCR is out
of scope) · ~0.07 s per file · white-on-light text in 3 files (20 characters in total).

### What we learned

1. **PDFium drops spaces that are only gaps.** These PDFs position words without a space
   character. A gap test on the loose (advance-width) box, relative to the line's typical letter
   gap, restores them. A fixed threshold on font size failed twice: PDFium's reported size is
   unscaled (19 for ~10 pt text), and tight glyph boxes made "EXPERIENCE" into "EXPERI ENCE".
2. **PDFium tells all three hidden-text techniques apart**: transparent has fill alpha 0
   (pdfplumber reports it as black — docs/findings.md #4), tiny has size 1, white has
   RGB 255. White is only hidden on a light background, so the page is rendered and the pixels
   around the character are sampled — template T2 prints the name in white on a dark band.
3. Tests that pass on the first run were checked by breaking the code on purpose: removing the
   pronoun rule fails 3 identity tests; a zero space threshold fails all 14 spacing tests.

## Step 2.2 — rules baseline and scoring (`hiresense/baseline.py`, `hiresense/evaluate.py`)

```bash
.venv/Scripts/python.exe -I -X utf8 experiments/03-extraction/run_baseline.py   # -> output/scores-rules-v1.json
```

Skill matching moved to `hiresense/taxonomy.py`; the generator imports it, and re-rendering both
sets gave byte-identical PDFs and labels. The parser side adds the taxonomy's context rules
("R", "Go", "ML", "Excel" count only in a skills list or next to another skill).

| System | Split · key | Skills P / R / F1 | Listed-only F1 | Job dates F1 | Degree + year F1 | Learning-goal trap | Hidden-text trap |
|---|---|---|---|---|---|---|---|
| rules-v1 | dev · generator (6) | 0.857 / 1.0 / 0.923 | 0.625 | 1.0 | 1.0 | **5 of 5 extracted** | — |
| rules-v1 | test · generator (8) | 0.947 / 1.0 / 0.973 | 0.8 | 1.0 | 1.0 | **4 of 4 extracted** | 0 of 3 |
| rules-v1 | test · 5 human labels | 0.935 / 1.0 / 0.966 | 0.167 | 0.625 | 0.8 | — | — |
| **rules-v2** | dev · generator (6) | **1.0 / 1.0 / 1.0** | 0.909 | 1.0 | 1.0 | 0 of 5 | — |
| **rules-v2** | test · generator (8) | **1.0 / 1.0 / 1.0** ⚠️ | 0.903 | 1.0 | 1.0 | 0 of 4 ⚠️ | 0 of 3 |
| rules-v2 | test · 5 human labels | 0.935 / 1.0 / 0.966 | 0.167 | 0.625 | 0.8 | — | — |

Title, employer, field of study and institution: not attempted by either baseline.

**rules-v2** adds intent cues ("currently learning", "interested in", "no experience with", …)
from the decision table in the annotation guidelines §4.3 and the dev set, and drops skills in the
rest of that sentence. ⚠️ The four test-set trap sentences had been seen while analysing v1, so
v2's perfect test score on traps is **not** a clean held-out result.
On real resumes the cues fire in 49 of 2,484 Kaggle files and drop 2 of 7,614 skills (0.03%) —
v2 does not over-fire, but whether those 2 drops were right is unknown (no key).

### What the numbers mean

1. **Recall 1.0 is circular.** The generator's key is built and checked with the same taxonomy
   matcher (its reverse check forces every mention to be declared), so a matcher cannot miss.
   Synthetic recall tells us nothing about an LLM's advantage.
2. **Every skill error is an intent trap**: "Eager to learn …", "Interested in …",
   "Currently learning …", "No commercial experience with …". Rules have no notion of intent.
3. **Hidden text is already handled by step 2.1** (0 of 3), not by the baseline.
4. **Against the human key, the baseline's "errors" are the annotator's slips** found in the
   pilot (leadership, rest_api, algorithms, three dates, one expected year) — the generator key
   was right in each case.
5. Dates and degrees are perfect on synthetic resumes because the templates print them in
   regular formats. Real formats (Kaggle) are untested for lack of a key.
6. **With rules-v2 the synthetic set is saturated**: skills F1 = 1.0 on dev and test. On these
   14 resumes an LLM can at best tie on skills; it can only show value on the fields rules do not
   attempt (title, employer, field, institution) and on resumes whose key does not come from the
   taxonomy — which needs hand-labelled real resumes (decide at step 2.6).
7. On Kaggle, rules find only ~3 taxonomy skills per resume (7,614 / 2,484): most categories are
   not IT, and the taxonomy (118 skills) is IT-heavy.

## Step 2.3 — evidence contract (`hiresense/evidence.py`)

No data run yet: this step is the checker the LLM output will go through in 2.4. It is tested
with 22 hand-written answers (`tests/test_evidence.py`): invented skills, wrong line, paraphrased
quote, quoting hidden text, quoting the name line, a line that does not exist, invented job and
education fields. Two safeguards were switched off on purpose to make sure the tests notice:
showing identity lines fails 1 test, accepting any quote fails 7.

Design choices:
- The model writes skill **names as written**; code maps them to taxonomy ids. The model never
  has to memorise ids, and an unknown name becomes `oov` instead of a wrong id.
- Job and education fields are checked **one by one**: an invented employer is cleared to null
  while the supported title and dates are kept.
- `listed_only` is computed from the document, not from whichever line the model quoted.

## Step 2.4 (mock part) — the pipeline with no model (`hiresense/llm.py`, `hiresense/mock_llm.py`)

`PDF -> prompt (identity and hidden text left out) -> Reader -> evidence check -> Extraction -> score`

Two mock readers test the evidence check from both sides on all 14 synthetic resumes
(`tests/test_llm_pipeline.py`):

| Reader | What it does | Must happen | Result |
|---|---|---|---|
| oracle | answers from the answer key, quoting real lines | nothing dropped or cleared; every score 1.0 | ✅ 14/14 |
| liar | oracle + 5 lies (invented skill, real skill on a wrong line, quote from the name line, invented employer, invented year) | exactly the 5 lies removed, the truth untouched | ✅ 14/14 |

The oracle first failed on E-007: it quoted "Mathematics" from the summary ("Former mathematics
teacher…") instead of the degree line, and the check rightly cleared the degree. A real model can
make the same choice, so evidence must be quoted from the right place, not just any place.

The scorer now also grades job title + employer and field + institution; the rules baselines
do not attempt these and are reported as "not attempted" rather than zero.

## Step 2.4 (real models) — Ollama 0.40.19 on an RTX 3060 Laptop, 6 GB

```bash
.venv/Scripts/python.exe -I -X utf8 experiments/03-extraction/run_llm.py --model qwen3.5:4b-q4_K_M --split dev
.venv/Scripts/python.exe -I -X utf8 experiments/03-extraction/run_llm.py --model granite4.2:3b --split dev
# re-check and re-score saved answers without calling the model:
.venv/Scripts/python.exe -I -X utf8 experiments/03-extraction/run_llm.py --model granite4.2:3b --split dev --rescore
```

Both models are Apache-2.0 (`ollama show <model> --license`). Temperature 0, seed 0, thinking off.

### prompt-v1 → prompt-v2 (tuned on S-001, a dev resume)

With every job and education field optional and evidence listed last, qwen3.5:4b quoted
"Backend Developer Mar 2022 – Present" correctly and still returned title, start and end as null
(job and education F1 = 0). prompt-v2 lists evidence first and marks every field required in the
schema the model sees; on S-001 every score became 1.0.

### Dev set, prompt-v2 (6 smoke resumes, generator key)

| | rules-v2 | qwen3.5:4b-q4_K_M | granite4.2:3b |
|---|---|---|---|
| Failed answers (not valid JSON) | 0 | **2 of 6** | 0 |
| Skills F1 | 1.0 | 0.80 | **0.966** |
| Listed-only F1 | 0.909 | — | 1.0 |
| Learning-goal trap | 0 of 5 | 0 of 5 | 0 of 5 |
| Job dates F1 | 1.0 | 0.833 | 0.667 |
| Degree + year F1 | 1.0 | 0.6 | 0.545 |
| Job title + employer F1 | not attempted | **0.667** | 0.0 |
| Field + institution F1 | not attempted | **0.8** | 0.0 |
| Evidence check: misquoted / invented | — | 3 / 9 | 13 / 5 |
| Seconds per resume (total ÷ answered) | 0.07 | ~20 | ~10 |

Failed resumes count as empty answers (every item missed).

### What we learned

1. **Neither 4B-class model beats the rules on the synthetic set yet** — and on skills it cannot
   (rules-v2 is at 1.0, finding #34). Both pass the learning-goal trap the v1 rules failed.
2. **qwen3.5:4b's errors are structural.** Two answers ran on until the token limit cut the JSON;
   others put all skills in one item named "skills", or listed every skill's evidence under
   "Python". The evidence check drops those, so true skills are lost. Its 9 "invented" are mostly
   these malformed items, not made-up skills.
3. **granite4.2:3b is careful with skills and careless with citations**: 13 of its 18 rejected
   values exist in the resume but on a line it did not quote (e.g. the employer one line below the
   job title). It also answered `field: "education"` — the section heading.
4. Tuning continues on dev only (prompt-v3); the test set stays untouched until step 2.6.

### prompt-v3 (tuned on dev only)

What changed, each from a dev failure above:
- **`maxItems` on every list** (40 skills, 10 jobs, 5 degrees, 3 quotes per item). qwen's two broken
  answers were a loop: it repeated the item "IT Support Technician" until the 4,096-token limit
  (`done_reason: length`). Ollama compiles `maxItems` into the decoding grammar, so the list *must*
  close.
- One skill per item, each once; job titles and headings are not skills.
- Quote every line a value comes from (title, employer and dates are often on different lines).
- `field` is the subject studied, never a section heading.
- A worked example built from an invented resume whose words appear nowhere in the dataset.

| Dev (6), generator key | rules-v2 | qwen3.5:4b v2 → **v3** | granite4.2:3b v2 → **v3** |
|---|---|---|---|
| Failed answers | 0 | 2 → **0** | 0 → 0 |
| Skills F1 | 1.0 | 0.80 → **0.966** | 0.966 → 0.947 |
| Listed-only F1 | 0.909 | — → **1.0** | 1.0 → 1.0 |
| Learning-goal trap | 0 of 5 | 0 → 0 of 5 | 0 → 0 of 5 |
| Job dates F1 | 1.0 | 0.833 → **1.0** | 0.667 → 0.857 |
| Degree + year F1 | 1.0 | 0.6 → **1.0** | 0.545 → 0.5 |
| Job title + employer F1 | not attempted | 0.667 → **1.0** | 0.0 → 0.429 |
| Field + institution F1 | not attempted | 0.8 → **1.0** | 0.0 → 0.5 |
| Rejected values: misquoted / invented | — | 3 / 9 → **0 / 0** | 13 / 5 → 14 / **0** |
| Seconds per resume | 0.07 | ~20 → **~11** | ~10 → ~10 |

Both models now miss the same two skills, and both are alias judgements by the taxonomy:
"Wrote step-by-step **documentation**" → `technical_writing`, and "B.Sc. **Statistics**" →
`statistics` (a skill named only in a degree, finding #7). The prompt is not tuned towards them:
that would teach the model our key, not resume reading.

**qwen3.5:4b + prompt-v3 is the candidate for step 2.6.** On dev it matches rules-v2 on everything
the rules attempt except those two skills, and fills the four fields the rules cannot. granite
invents nothing (0 invented) but still cites the wrong lines for 14 values.
The test set has not been run with any model.

## Step 2.5 — answer cache (`hiresense/cache.py`)

The model's raw answer is cached under `cache/llm/` (git-ignored) with a key built from the model
name, the **digest of the pulled weights**, the settings (context, seed, thinking), and sha256 of
the **exact prompt text** and of the **JSON schema** — so a silent prompt edit or a re-pulled model
is always a miss. The evidence check and the scoring run again on every replay, so improving the
checker never costs a model call. Failed answers are not cached; a damaged entry is a miss.

| Check (dev, 6 resumes) | qwen3.5:4b | granite4.2:3b |
|---|---|---|
| Fresh run vs the committed prompt-v3 run (no cache existed then) | answers byte-identical; only `seconds` differ | same |
| Second run | 6 of 6 cache hits, 0 model calls, every output file byte-identical | — |

**Ollama at temperature 0 with a fixed seed is *almost* deterministic on this machine** (same GPU,
same Ollama 0.40.19, same weights): two separate runs gave the same answers for all 12 dev resumes.
A third full run (2026-12-07, 28 answers, after the step 2.6 reader fix changed the cache key) was
identical for qwen3.5:4b on all 14 resumes, but **granite4.2:3b answered E-003 differently**. So the
cache, not the model, is what makes a result reproducible — and it is needed for speed too.

## Step 2.6 — test set, first and only run (prompt-v3, unchanged after seeing these numbers)

| Test (8 eval resumes), generator key | rules-v2 | **qwen3.5:4b** | granite4.2:3b |
|---|---|---|---|
| Failed answers | 0 | 0 | 0 |
| Skills P / R / F1 | 1.0 / 1.0 / 1.0 ⚠️ | **1.0** / 0.861 / 0.925 | 1.0 / 0.667 / 0.8 ¹ |
| Listed-only F1 | 0.903 | 0.929 | 0.929 |
| Learning-goal trap | 0 of 4 ⚠️ | **0 of 4** | 0 of 4 |
| Hidden-text trap | 0 of 3 | 0 of 3 | 0 of 3 |
| Job dates F1 | 1.0 | **1.0** | 0.727 |
| Degree + year F1 | 1.0 | 0.875 | 0.5 |
| Job title + employer F1 | not attempted | **1.0** | 0.818 |
| Field + institution F1 | not attempted | **0.875** | 0.5 |
| Rejected: misquoted / invented | — | 2 / **0** | 28 / 2 ¹ |
| Seconds per resume | 0.07 | ~14 | ~10 |

¹ The second run (2026-12-07, see step 2.5) gave a different granite answer for E-003 only:
skills 1.0 / 0.722 / 0.839, rejected 24 / 2; every other granite number is unchanged. The files in
`output/llm/granite4.2_3b/prompt-v3/` are from that run. qwen's test answers were byte-identical.

⚠️ rules-v2's test numbers are not held-out: its intent cues were written after seeing the test
trap sentences (2.2). The LLM numbers are held-out: no prompt change was made after this run.

**Against the 5 human labels** (qwen3.5:4b): skills F1 0.94, job title + employer 1.0. The low
scores on dates (0.625) and degree + year (0.6) are mostly the annotator's own slips found in the
pilot (findings #27); the LLM agrees with the PDF there.

### What qwen3.5:4b misses

All 10 missed skills are true per the generator key; 4 of them are also in the human labels:
- **Skills named only inside an experience sentence**: "Moved reporting queries from **MySQL** to
  PostgreSQL", "Deployed the API on AWS (**S3**, **EC2**)", "building booking **REST APIs**". The
  model takes the skills list and some sentences, but not every sentence.
- Alias and soft-skill judgements: leadership ("Led a team"), presentation ("presented"),
  unit_testing, data_modeling ("Modelled the warehouse"), etl.
- One citation slip: an institution that wraps onto a second line was quoted from one line only,
  so the check cleared it (misquoted, not invented).

Precision stays 1.0: **across 16 test answers from two models the evidence check found 2 invented
values (granite) and 0 from qwen.**

## Step 2.6 — real resumes (Kaggle, INFORMATION-TECHNOLOGY, 120 PDFs, no answer key)

`kaggle_llm.py` runs qwen3.5:4b + prompt-v3 (same settings as the test run) on all 120 IT resumes.
Without an answer key this measures robustness only. Answers stay in `cache/` (git-ignored); only
aggregates are written to `output/kaggle-information-technology-qwen3.5_4b-q4_K_M-prompt-v3.json`.

Two runs. The first (2026-12-03) trusted LangChain's parser; the second (2026-12-07) runs after the
fix below, so an answer cut off at the token cap counts as a failure.

| Kaggle IT, 120 resumes | Run 1 (before fix) | **Run 2 (after fix)** | Synthetic test (8) |
|---|---|---|---|
| Failed | 29 (reason not recorded) | **46 — all `truncated`**, 0 schema errors | 0 |
| Accepted answers | 91, of which **16 hit the 4,096-token cap** and were silently repaired | **74**, all complete | 8 |
| Output tokens (every answer, failed included) | median 3,353 | median **3,824**, max 4,096 | max 1,066 |
| Seconds per resume (median / p90) | 57 / 70 | 53 / 69 | ~14 |
| Skill items per answer | median **40 = `maxItems`** | same | well under the cap |
| Skill items rejected by the evidence check | 44% (1,390 of 3,152) | **44%** (1,081 of 2,476) | 0–2 per resume |
| Rejections: misquoted / "invented" (upper bound, see 4.) | 1,520 / 138 | 1,198 / 113 | 2 / 0 |
| Taxonomy skills kept per resume (rules-v2: 4) | median 1 | median **1** · Jaccard with rules-v2 0.33 | — |
| Out-of-taxonomy skills kept per resume | median 16 | median 14.5 | — |
| Jobs kept — with title / employer / start | 230 — 84% / 63% / 86% | 180 — **85% / 66% / 88%** | — |
| Degrees kept — with degree / field / institution / year | 106 — 35% / 89% / 72% / 58% | 98 — 37% / 92% / 74% / 59% | — |

Prompt tokens: median 2,390, max 4,665 — the input always fits `num_ctx` 8,192.

What went wrong (diagnosed from the cached answers, no extra model calls):

1. **The output budget, not the input.** Real IT resumes list many tools, so the model fills all 40
   skill slots, each with a quote, and needs ~3,400 tokens before it reaches jobs and education.
   Run 2 measured it: **every one of the 46 failures is a truncated answer** (38% of the resumes).
2. **LangChain repaired truncated JSON without telling us** — fixed. `parse_json_markdown` uses
   `parse_partial_json` even for a final answer, so a reply cut off at `num_predict` was closed and
   validated as if complete. `OllamaReader` now checks Ollama's `done_reason == "length"` and raises
   `ReaderError(kind="truncated")`; `reject_truncated` is part of the cache key, so answers cached
   before the check are never replayed. (Run 2 has 46 failures, not 29 + 16 = 45: one more answer
   reached the cap.)
3. **Citation spans.** The biggest rejection reason is `bad_line_range` (run 1: 677, run 2: 462). In run 1, 638 of 680 skill
   citations span more than the allowed `line + 2` — Kaggle skills sections are long comma
   paragraphs, and prompt-v3 says "quote every line". Another 370 quotes are not on the cited lines.
4. **Taxonomy coverage.** IT here means help desk, networks and system administration; most of what
   the model reads (median 16 per resume) is not among the 118 taxonomy skills. Of the 40 names per
   answer only ~3 map to the taxonomy. "Invented" for an out-of-taxonomy name means its exact
   wording is not in the text, so a normalised name ("Microsoft Excel" for "MS Excel") counts as
   invented — 138 (run 1) and 113 (run 2) are upper bounds.

**Conclusion for step 2.6.** On synthetic resumes qwen3.5:4b beats the rules on everything the rules
cannot attempt (title, employer, field, institution) with no invented values, but it is not better
at skills. On real resumes, asking one small model for *everything* in one answer does not fit the
output budget: skills crowd out structure. This points to a **hybrid** for Phase 3 — rules (plus
the intent cues) for taxonomy skills, the LLM only for jobs and education, which also cuts the answer
to a fraction of its length.

## Step 3.0 — hybrid reader (prompt-v4): the model reads jobs and degrees, rules read skills

Plan: [phase-3-plan.md](https://github.com/Raschakorn2549/HireSense-AI/blob/35618f0/docs/phase-3-plan.md) (Thai) §3.0. The model answers in `LLMStructure`
(experience + education only); `check_answer` evidence-checks it and takes skills from rules-v2.
Same model and settings as 2.6 (qwen3.5:4b-q4_K_M, temperature 0, seed 0, `num_predict` 4,096).

```bash
.venv/Scripts/python.exe -I -X utf8 experiments/03-extraction/run_llm.py --model qwen3.5:4b-q4_K_M --split dev --prompt prompt-v4
.venv/Scripts/python.exe -I -X utf8 experiments/03-extraction/kaggle_llm.py --model qwen3.5:4b-q4_K_M --prompt prompt-v4
```

Refactoring check: after the change, the prompt-v3 dev run replayed 6/6 answers from the cache
and wrote byte-identical files — the v3 cache keys did not move.

### Dev (tuned here only, three drafts)

| Draft | What went wrong on dev | Fix |
|---|---|---|
| 1 | S-004 (first line shown is L003): right values, but the model **counted lines itself** (1, 3, 5, …) | rule 1 names the `Lnnn` label and says never to count lines |
| 2 | S-004: glued the title line and the dates line into one quote that is on no line — the prompt's example had title and dates on one line | the example's job spans three lines, each quoted on its own |
| 3 | none: every field F1 1.0, nothing rejected, ~4 s per resume | frozen |

### Test (8 eval resumes), first and only run with prompt-v4

| Test, generator key | rules-v2 | qwen prompt-v3 (2.6) | **hybrid prompt-v4** |
|---|---|---|---|
| Failed answers | 0 | 0 | 0 |
| Skills F1 | 1.0 ⚠️ | 0.925 | **1.0** (the rules') |
| Listed-only F1 | 0.903 | 0.929 | 0.903 |
| Traps (learning goal / hidden) | 0 of 4 / 0 of 3 | 0 / 0 | 0 / 0 |
| Job dates F1 | 1.0 | **1.0** | 0.957 |
| Degree + year F1 | 1.0 | **0.875** | 0.75 |
| Job title + employer F1 | not attempted | **1.0** | 0.87 |
| Field + institution F1 | not attempted | 0.875 | **1.0** |
| Rejected: misquoted / invented | — | 2 / 0 | 3 / **0** |
| Seconds per resume | 0.07 | ~14 | **~5** |

Against the 5 human labels: skills 0.966, title + employer 0.824, field + institution 1.0.

What the hybrid loses on test (the answers were read, the prompt was not changed):
- **Off-by-one citations** on one resume: a title and a degree year quoted from the line next to
  them, so the check cleared both (misquoted, not invented).
- **Empty jobs** on a resume with no work history: two items quoting long lines with every field
  null. They survive the check (the quotes are real) and count as false positives.

### Kaggle IT, 120 resumes (aggregates only)

| Kaggle IT, 120 resumes | prompt-v3 (2.6, run 2) | **hybrid prompt-v4** |
|---|---|---|
| Failed | 46 — all truncated | **0** |
| Output tokens (median / max) | 3,824 / 4,096 | **801 / 1,715** |
| Seconds per resume (median / p90) | 53 / 69 | **16 / 32** |
| Jobs kept — with title / employer / start | 180 — 85% / 66% / 88% | **398** — 78% / 69% / 79% |
| Degrees kept — with degree / field / institution / year | 98 — 37% / 92% / 74% / 59% | **202** — 47% / 92% / 78% / 65% |
| Structure items dropped (no verified quote) | 60 of 338 | 150 of 750 |
| Rejections: misquoted / "invented" (upper bound) | 1,198 / 113 (skills included) | 487 / 150 (jobs and degrees only) |

Why fields are cleared (diagnosed from the cache, counts only):
- **Degree level, 106 of 253:** degree line not quoted 36 · no level word anywhere in the resume
  (the model guessed) 28 · level differs from what is written 28 (18 of them "bachelor" for a
  diploma / associate quote) · **abbreviations without dots (BS, BA, MS) the checker does not know: 14** —
  these are false rejections.
- **Job title, 72:** on another line of the resume 47 · not in the resume 25.

**Conclusion for step 3.0.** The hybrid fixes what it was built for: no truncated answers, a fifth of
the output and a third of the time, and every resume answered. On the synthetic test set it is
better on field + institution and worse on title + employer (0.87 vs 1.0) and degree + year — the
plan's criterion "title + employer not worse than prompt-v3" is **not met**. Two checker / pipeline
gaps are visible (BS/BA abbreviations; jobs with no value left) but were found after the test run.

### ⚠️ Post-test checker fixes (2026-12-08, made after seeing the test results)

Both gaps above were fixed in the **evidence check**, not the prompt or the model. The saved
answers were re-checked: no model call, every answer replayed from `output/llm` or the cache.
Because the fixes were found by looking at test, **the numbers below are no longer held-out**. The
table above is the held-out result.

- `baseline.degree_level` also reads capital-letter abbreviations: `BS`, `B.S,`, `BA`, `BSBA`, `MS`,
  `M.S`, `M.A`, `AAS`. Bare `MA` is left out because it is also a state (Massachusetts). Only the
  evidence check uses this, so rules-v2's own education reading is unchanged.
- `evidence.verify` drops a job with no title, employer, start or end left after checking
  (`job:no_value`). It does the same for a degree with no level, field, institution or year
  (`education:no_value`).

| Re-checked, same answers | prompt-v3 | hybrid v4, held-out | **hybrid v4, after the fixes** |
|---|---|---|---|
| Test: job dates F1 | 1.0 | 0.957 | **1.0** |
| Test: job title + employer F1 | **1.0** | 0.87 | 0.909 |
| Test: degree + year F1 | **0.875** | 0.75 | 0.75 |
| Test: title + employer F1 vs 5 human labels | 1.0 | 0.824 | 0.875 |
| Kaggle: degree levels cleared | — | 106 | **80** |
| Kaggle: jobs / degrees kept | 180 / 98 | 398 / 202 | 382 / 199 (16 + 3 empty items dropped) |
| Kaggle: jobs with title / employer / start | 85% / 66% / 88% | 78% / 69% / 79% | 81% / 72% / 83% |
| Kaggle: degrees with level / field / institution / year | 37% / 92% / 74% / 59% | 47% / 92% / 78% / 65% | **60%** / 94% / 79% / 66% |

- **prompt-v3 did not move.** Dev and test were re-checked with the new checker, and the output
  files are byte-identical. The older folders (prompt-v1/v2, granite) were scored with the
  earlier checker and were not re-checked.
- **Kaggle: 26 degree levels are no longer cleared.** Each one was accepted by a degree
  abbreviation (B.S 9 · BS 8 · M.S 3 · MS 2 · BSBA 2 · M.A 1 · BA 1). None was accepted by
  "MS Office" or "MS SQL".
- **Still not met.** Title + employer stays below prompt-v3 (0.909 vs 1.0). What is left is the
  off-by-one citation that clears a right title. Making the check accept the neighbouring line
  would also accept real misquotes, so it was not done.
