# Experiment 03 — reading resumes (Phase 2)

Plan: [`docs/phase-2-plan.md`](../../docs/phase-2-plan.md). This folder collects the measurements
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
   (pdfplumber reports it as black — docs/02-findings.md #4), tiny has size 1, white has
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

**Ollama at temperature 0 with a fixed seed is deterministic on this machine** (same GPU, same
Ollama 0.40.19, same weights): two separate runs gave the same answers for all 12 resumes. The cache
is still needed — for speed (0 s instead of ~10 s per resume) and because determinism is not
guaranteed across GPUs, drivers or Ollama versions.
