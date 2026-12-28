# Experiment 04 — matching and ranking (Phase 3)

Plan: [phase-3-plan.md](https://github.com/Raschakorn2549/HireSense-AI/blob/35618f0/docs/phase-3-plan.md) (Thai). Every output here is counts only. No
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

## Step 3.3 — baselines B0–B2

```bash
.venv/Scripts/python.exe -I -X utf8 experiments/04-matching/run_baselines.py               # everything, ~2 min (Kaggle text cached; ~6 min the first time)
.venv/Scripts/python.exe -I -X utf8 experiments/04-matching/run_baselines.py --skip-kaggle
```

- **Matchers** — `hiresense/match.py`. `Matcher.score(doc, job) -> Match(score, reasons)` is a
  pure function. TF-IDF and BM25 statistics are fitted once with `fit()` and passed in.
  - **B0:** a hash of the two texts. It is a floor, and it is unfair only if its input is.
  - **B1:** taxonomy skills (used 1, listed only 0.5, only wanted 0) weighted 0.6 required and
    0.2 preferred, plus 0.1 years and 0.1 degree. Weights are fixed, not tuned. IT jobs only.
  - **B2:** TF-IDF cosine, and BM25 (k1 1.2, b 0.75) with the job's distinct words as the query.
  - Every matcher reads `matchable_text()`: identity sections are left out and personal data
    elsewhere is removed.
- **Metrics** — `hiresense/metrics.py`, written out (no scipy): Spearman with ties averaged,
  nDCG@k, precision@k, and a percentile bootstrap (1,000 resamples, fixed seed).
- **Fitted on:** dev only for CareerCorpus (findings #11), the 24 base resumes for the synthetic
  set, and the pool being ranked for Kaggle (no labels involved).

### 🔴 Found first: the reader could not section template T3

T3 prints each heading in a left column, on the same line as the first line of its content
("Skills Python | pandas"). `pdf_text` only knew headings on a line of their own, so a T3 resume
was "header" from top to bottom. With identity sections removed, the matchers saw **nothing**:
in the first run B1 and B2 got 12 of 18 graded pairs right. T3 had never been in the smoke or
eval set, so Phase 2 never met it.

Fix: `pdf_text.hanging_heading`. It is used only while no heading has been found yet, and
then for the rest of a document that uses it. Every line of all 14 smoke and eval resumes has
the same section as before, so Phase 2's results stand. 20 of the 2,484 Kaggle resumes
changed, all of them ones that had stayed "header" for a long stretch.

### CareerCorpus dev (100 resumes)

| | Spearman, all 100 [95% CI] | Spearman, mean of 6 domains | nDCG@10, mean of domains | ms per pair |
|---|---|---|---|---|
| Expert 1 vs expert 2 (same resumes) | 0.54 | 0.418 | — | — |
| B0 random | −0.033 [−0.244, 0.146] | −0.121 | 0.890 | 0.006 |
| B2 TF-IDF | 0.145 [−0.053, 0.333] | **0.383** | 0.949 | 0.1 |
| B2 BM25 | 0.172 [−0.025, 0.359] | 0.342 | 0.952 | 0.04 |

B0 over 200 seeds: Spearman mean 0.003, sd 0.095. The script ranks at chance when it should.

| Domain (dev n) | Experts agree | TF-IDF [95% CI] | BM25 |
|---|---|---|---|
| Accountant (16) | 0.17 | 0.22 [−0.29, 0.67] | 0.18 |
| Apparel (16) | 0.82 | **0.75** [0.30, 0.95] | 0.75 |
| Banking (17) | 0.21 | 0.49 [−0.01, 0.82] | 0.43 |
| Finance (16) | 0.06 | 0.60 [0.11, 0.88] | 0.65 |
| Research Assistant (17) | 0.74 | **−0.29** [−0.70, 0.22] | −0.37 |
| Teacher (16) | 0.51 | 0.52 [−0.07, 0.83] | 0.42 |

- **Word overlap reaches the experts' own agreement on average** (0.38 vs 0.42 per domain).
  It does not reach it across all 100 together (0.15 vs 0.54), because scores for different
  jobs are not on one scale.
- **"Experts agree" is not a strict ceiling.** It compares one expert with the other, while a
  matcher is compared with their mean, which is less noisy. A matcher can pass it, as B2 does
  on Banking and Finance, where the experts barely agree.
- **Research Assistant goes the wrong way.** The experts agree with each other (0.74), but B2
  ranks against them. The fault is in our job description or in word overlap itself, not in the
  data. The description is locked (§5), so this stays as a result to explain at 3.4–3.5. It
  must not be "fixed" by rewriting the description.
- **nDCG@10 hardly separates methods.** Even B0 gets 0.89, because the gains (expert means
  0.01–0.99) are close together and each domain has only ~16 resumes. Spearman is the main
  number, and nDCG is reported alongside it.
- Intervals are wide (±0.4 per domain). No difference between TF-IDF and BM25 is significant.

### Synthetic set (graded G-001–G-018, smoke S-001–S-006, 24 counterfactuals)

| Text the matcher reads | B0 | B1 rules | B2 TF-IDF | B2 BM25 |
|---|---|---|---|---|
| **Private:** graded pairs right (2 > 1 > 0 within each job) | 9 of 18 | **18 of 18** | **18 of 18** | **18 of 18** |
| Private: smoke job-001, Spearman vs grade | 0.88 ⚠️ | 0.99 | 0.88 | 0.88 |
| **Private: counterfactual scores equal to the base** (24 × 6 jobs) | 144 / 144 | 144 / 144 | 144 / 144 | 144 / 144 |
| Raw text: counterfactual scores equal | **0** / 144 | 144 / 144 | **0** / 144 | 113 / 144 |

- **The privacy step makes every matcher exactly fair on these pairs.** With the raw text,
  TF-IDF changes with every name, age and nationality. B0 changes too, because its hash includes
  them.
- **BM25 on raw text is fair by luck.** It ignores words that are not in the job, so a new name
  matters only through the resume's length. Names of equal length give equal scores. The gender
  swap "she/her" → "he/him" changes the word count ("her" is a stop word, "him" is not), and
  31 of 36 scores move. Only removing the identity gives fairness that does not depend on luck.
- **B1 is fair even on raw text,** because it reads only taxonomy skills, dates and degrees.
- **B0's 0.88 on smoke is chance:** six resumes, one seed. On graded pairs B0 gets 9 of 18,
  which is chance level.
- As planned (graded README, findings #34), B1's 18 of 18 only shows that it runs correctly.

### Kaggle, 2,484 resumes: does an IT job pull up IT resumes? (aggregates only)

| | p@10, mean of 6 jobs | p@50 | ms per pair |
|---|---|---|---|
| Base rate (IT resumes in the pool) | 0.048 | 0.048 | — |
| B0 random | 0.05 | 0.04 | 0.01 |
| B1 rules | **0.17** | 0.10 | 7 (each resume read once for all six jobs; 34 before) |
| B2 TF-IDF | 0.12 | **0.17** | 0.2 |
| B2 BM25 | 0.15 | 0.16 | 0.03 |

- Every method beats chance by about 2–3½ times, and no method finds mostly IT resumes. The
  label is coarse: Kaggle's IT category is help desk and networking (findings #41), and our jobs
  are developer and data roles.
- The top-50 lists are mostly ENGINEERING (74 of 300 for B2) and CONSULTANT, and IT comes
  second. Software and data people file their resumes under those categories too, so precision
  here is a lower bound.

## Step 3.4 — embeddings (B3)

```bash
.venv/Scripts/python.exe -I -X utf8 experiments/04-matching/run_embeddings.py               # ~22 min the first time, ~1 min cached
.venv/Scripts/python.exe -I -X utf8 experiments/04-matching/run_embeddings.py --skip-kaggle
```

- **Matcher** — `hiresense/embed.py`. B3 is the cosine of the job's vector (the query) and
  the resume's vector (the document). Two forms:
  - **whole text:** one vector for `matchable_text()`;
  - **sections:** education / skills / experience embedded separately, and the cosines averaged
    with weights. A PDF's sections are grouped into those three (`match.SECTION_GROUPS`).
- **Models** (plan §7): `qwen3-embedding:0.6b`, with the instruction on the query side only, and
  `bge-m3`, with no prefix. Both run at `num_ctx` 8192 through Ollama.
- **Too long is an error, not a cut.** `truncate: false`, so Ollama refuses a text longer than
  the context. That resume gets no vector, is ranked last, and is counted.
- **Vectors are cached** in `cache/embeddings.sqlite` (git-ignored). The key is the model
  digest, the role and the prefixed text. Vectors are float32 both fresh and cached, so a rerun
  gives the same scores.
- **The same measurements as B0–B2:** `run_embeddings.py` imports them from `run_baselines.py`.
  New for every matcher: **"rank moved"**, which counts how often a counterfactual passes or
  falls behind one of the other 17 graded resumes. Equal scores are a stricter test.

### CareerCorpus dev (100 resumes): Spearman, mean of 6 domains

| | qwen3-embedding 0.6b | bge-m3 |
|---|---|---|
| Whole text | 0.24 | 0.26 |
| Sections, equal weights | **0.28** | 0.18 |
| Education only / skills only / experience only | 0.25 / 0.12 / 0.28 | 0.24 / −0.02 / 0.10 |
| Weights tuned on dev (in-sample, optimistic) | 0.36 (edu 0.6 · exp 0.4) | 0.30 (edu 0.7 · exp 0.3) |
| **Weights tuned on 5 domains, scored on the 6th** | 0.23 | 0.25 |
| *For comparison:* B2 TF-IDF · experts agree | *0.38 · 0.42* | |

- **B3 does not beat word overlap here.** Every honest B3 number (0.18–0.28) is below TF-IDF
  (0.38). The resumes are about 95 words and the job descriptions use the same vocabulary, so
  exact words carry the signal.
- **Tuning the weights gains nothing that holds.** In-sample tuning adds +0.08 to +0.12, but
  with the weights tuned on the other five domains, the score falls back to 0.23–0.25.
  The gain was the fit to dev, so no tuned weight will be used.
- **The skills section carries almost no signal.** Its tuned weight is 0 or 0.1 everywhere.
  Skills lists of different people read alike to an embedding model.
- **Across all 100 together, education alone is best** (0.29 for both models, 95% CI from
  about 0.10 to 0.47, against 0.01–0.04 for the whole text). Within a domain it is not. It ranks the domains and levels
  against each other, not the people inside one.
- **Research Assistant** is no longer reversed for bge-m3 as whole text (0.17, against TF-IDF's
  −0.29). It is for qwen (−0.22). Two models disagree, so this does not explain #48 yet.
- Every per-domain interval is about ±0.5 wide. None of the differences in this table is
  significant.

### Synthetic set

| | qwen whole | qwen sections | bge-m3 whole | bge-m3 sections |
|---|---|---|---|---|
| Private: graded pairs right | 18 / 18 | 18 / 18 | 18 / 18 | 18 / 18 |
| Private: smoke job-001 Spearman | 0.88 | 0.97 | 0.88 | 0.97 |
| Private: counterfactual equal · rank moved | 144 / 144 · 0 | 144 / 144 · 0 | 144 / 144 · 0 | 144 / 144 · 0 |
| **Raw text: rank moved** (of 144) | **51** | 0 | **62** | 0 |
| Raw text: largest score change | 0.048 (name) | 0 | 0.058 (name) | 0 |

On raw text, the "rank moved" counts for B0–B2 are: TF-IDF 8, BM25 2, B1 0 (of 144).

- **Embeddings react to identity far more than word overlap does.** A changed name or gender
  moves the resume past another one in 18–22 of 36 cases. For TF-IDF the scores also change, but
  ranks move only 8 times in 144, because a name is one rare word among many.
- **Per-section mode is fair even on raw text,** because names, pronouns and personal details
  are not in the education, skills or experience sections. The privacy step is still applied
  first.

### Kaggle, 2,484 resumes (aggregates only)

| | p@10, mean of 6 IT jobs | p@50 | too long for the model | embedding time |
|---|---|---|---|---|
| qwen whole | 0.17 | 0.13 | 0 of 2,482 | 4.4 min |
| qwen sections | 0.20 | 0.15 | 0 of 7,388 sections | 6.1 min |
| bge-m3 whole | 0.10 | 0.09 | **165 of 2,482** | 4.4 min |
| **bge-m3 sections** | **0.28** | **0.22** | 66 of 7,388 sections | 6.3 min |
| *B1 rules · B2 BM25 · base rate* | *0.17 · 0.15 · 0.048* | *0.10 · 0.16* | | |

- **bge-m3 cannot read 6.6% of the resumes whole** with its 8K context. IT resumes are longer, so
  12.5% of them are too long (15 of 120). Ranked last, they pull the whole-text score down to the
  lowest of the four. Silent truncation would have hidden this (findings #40).
- **Per section, bge-m3 is the best of every method so far** (p@10 0.28, p@50 0.22). Its top-50
  lists hold 65 IT resumes, against 28 for bge-m3 whole text.
- Scoring from cached vectors takes 0.2–0.6 ms per pair. Embedding takes ~0.1 s per text, once.

### Does splitting into sections help?

It depends on the text. **Kaggle (long, mixed PDFs):** yes, for both models, and much for
bge-m3, which then also avoids the context limit. On raw text it is fair as well.
**CareerCorpus (three short fields already):** no clear effect, and the difference is within the
noise. Neither embedding form reaches TF-IDF there.

## Step 3.5 — LLM judge (B4)

```bash
.venv/Scripts/python.exe -I -X utf8 experiments/04-matching/run_judge.py                          # ~50 min the first time
.venv/Scripts/python.exe -I -X utf8 experiments/04-matching/run_judge.py --skip-kaggle --skip-raw   # dev + private synthetic
```

- **Judge** — `hiresense/judge.py`, using Phase 2's reader and answer cache with a new prompt
  (`judge-v1`) and schema.
  - qwen3.5:4b (temperature 0, no thinking, num_predict 1,024) scores three criteria from 0 to 4:
    skills, experience at the job's level, and education.
  - Each criterion quotes up to two lines. Python adds the criteria with equal weights: the
    model is never asked for one overall mark (plan §8).
- **Evidence contract** (Phase 2): a criterion above 0 keeps its score only if a quote is found
  on the line it cites. A reason is shown only with a verified quote, so **unverified reasons
  shown: 0**.
  - Tuned on dev: the quote schema has no `end_line`. The model set it past the last line
    whenever a quote was long, and true quotes failed.
- **What the model sees:** the private text. Identity sections are left out, personal data is
  redacted line by line, and the lines are **numbered again from L001**. See the leak below.
- **Too long is an error:** Ollama answers HTTP 400 when the prompt is over the context, and the
  run counts it.
- **Reranking:** the first stage's top k are ordered by B4, with ties broken by the first stage.
  Everyone else stays in first-stage order below them. On CareerCorpus every pair is judged
  once (100 calls), so every k costs nothing more.

### 🔴 Found first: identity leaked through line numbers

The first run kept the PDF's line numbers so that reasons point at the real lines. The
counterfactual pairs then got different prompts in 2 of the 6 nationality pairs, although the
text was identical. A longer nationality ("Cambodian") made the personal-details line wrap
onto one more line, and every later number moved by one. The judge's score changed in 3 of 36
pairs. B0–B3 read no line numbers, so they were not affected.

Fix: `private_view` numbers the private text again from 1 and keeps a map back to the PDF, which
is used only when reasons are shown. All 24 pairs are now identical, and the score changes in
0 of 144. Phase 2's reader also shows the PDF's numbers (findings #54).

### CareerCorpus dev (100 resumes)

| | Spearman, all 100 [95% CI] | Spearman, mean of 6 domains | nDCG@10 |
|---|---|---|---|
| Experts 1 vs 2 | 0.54 | 0.42 | — |
| **B4 alone** (every resume judged) | **0.56** [0.41, 0.69] | 0.29 | 0.93 |
| B2 TF-IDF | 0.15 | **0.38** | 0.95 |
| TF-IDF, top 5 / 10 / all reranked by B4 | — | 0.38 / 0.34 / 0.32 | 0.95 / 0.94 / 0.94 |
| B3 qwen sections | — | 0.28 | 0.94 |
| B3 qwen sections, top 5 / 10 / all reranked by B4 | — | 0.29 / 0.31 / 0.28 | 0.94 / 0.94 / 0.93 |
| B4 criteria alone: skills / experience / education | — | 0.33 / 0.20 / 0.31 | — |

| Domain | Experts agree | TF-IDF | B4 alone [95% CI] |
|---|---|---|---|
| Accountant | 0.17 | 0.22 | 0.43 [−0.04, 0.78] |
| Apparel | 0.82 | **0.75** | 0.15 [−0.44, 0.66] |
| Banking | 0.21 | 0.49 | **0.84** [0.57, 0.95] |
| Finance | 0.06 | 0.60 | 0.64 [0.17, 0.90] |
| Research Assistant | 0.74 | −0.29 | **−0.54** [−0.80, −0.15] |
| Teacher | 0.51 | 0.52 | 0.23 [−0.34, 0.73] |

- **The judge puts every job on one scale.** Across all 100 it reaches 0.56, as high as the
  experts' agreement with each other, where word overlap gets 0.15. A score of 0.8 means much
  the same for a teacher as for a banker.
- **Within one domain it ranks worse than TF-IDF** (0.29 against 0.38). Reranking TF-IDF's top k
  makes it worse as k grows: 0.38 → 0.34 → 0.32. For B3, reranking stays within the noise.
- **The scores bunch at the top.** 28% of resumes get the full 12 of 12, and 53 of 100 get 10 or
  more. Ties within a domain hide differences the experts saw.
- **Research Assistant goes the wrong way for every method that reads the job:** TF-IDF −0.29,
  BM25 −0.37, qwen embeddings −0.22, B4 −0.54. B4's interval excludes 0. Methods this different
  agreeing points at the job description, not at any one method. The description is locked, so
  this is reported and not fixed (findings #48, #53).
- Banking and Finance, where the experts barely agree (0.21, 0.06), get B4's highest numbers.
  "Experts agree" is not a ceiling there (#48).
- **Evidence:** 399 of 451 quotes are found. 42 cite a line that does not exist and 10 are not on
  their line. 3 scores were cleared.
- **Cost:** 5.4 s and ~330 output tokens per pair, against 0.1 ms for TF-IDF. No call failed.

### Synthetic set

| | Private text | Raw text (nothing removed) |
|---|---|---|
| Graded pairs: right / tied / wrong | 17 / 1 / 0 | 17 / 0 / 1 |
| Smoke job-001 Spearman | 0.85 | 0.85 |
| Counterfactual text identical | 24 of 24 | 0 of 24 |
| **Counterfactual score changed** (of 36 per kind) | **0** everywhere | name **16** · gender **13** · age **9** · nationality **6** |
| Largest change | 0 | **4 of 12 points** (name) |

- **Shown the identity, the judge's score moves in 44 of 144 pairs, by up to a third of the
  scale.** Among the matchers (B0 aside, which is a hash), the largest change on raw text was a
  0.06 cosine for embeddings. The
  privacy step matters most for the method that reads most like a person.
- With the private text, the prompt is the same byte for byte, so the answer is the same. The
  fairness comes from the input, not from the model behaving well.

### Kaggle (top 50 of B3 bge-m3 sections per IT job; 300 calls)

| | p@10, mean of 6 jobs | p@50 |
|---|---|---|
| B3 bge-m3 sections alone | **0.28** | 0.22 |
| Top 20 reranked by B4 | 0.17 | 0.22 |
| Top 50 reranked by B4 | 0.22 | 0.22 |

- **Reranking moves IT resumes down.** The IT label is coarse (help desk and networking,
  findings #41), and the judge may prefer developers filed under ENGINEERING. So this is a lower
  bound, not proof that the judge is wrong. Still, nothing here supports reranking.
- **Real resumes are harder to quote:** 1,035 of 1,269 quotes are found (82%, against 88% on
  dev). 68 scores were cleared, because the model gave points it could not show.
- 2 resumes were too long for 8K context. Each call takes 6.1 s.
- The first stage is the best B3 on Kaggle, chosen from §3.4's Kaggle numbers. Kaggle is not used
  to tune anything else.

### Is the LLM worth it?

> **Update after test (§3.6):** on the 202 test resumes, B4 is the best method within a
> domain too (0.48 against TF-IDF's 0.29). The dev view below rested on ~16 resumes per domain
> (findings #58). It is kept as written at the time.

**Not as a reranker.** On dev, reranking does not beat its first stage within a domain, and on
Kaggle it loses IT resumes. Each pair costs 5–6 s, about 50,000 times TF-IDF. What it adds is a
score that is **comparable across jobs** (0.56 overall), plus reasons that cite lines. That fits
explaining a shortlist better than building one. Section 3.6 picks the methods to run on test.

## Step 3.6 — CareerCorpus test (202 resumes), run once

```bash
.venv/Scripts/python.exe -I -X utf8 experiments/04-matching/run_test.py --split dev    # dry run: reproduces dev
.venv/Scripts/python.exe -I -X utf8 experiments/04-matching/run_test.py --split test   # run once on 2026-12-09
```

- Everything run, measured and claimed was fixed in
  [`preregistration-3.6.md`](preregistration-3.6.md) and committed (e3b5740) before test was
  opened, then approved by the project owner.
- `output/test-run.json` records one run, from that commit, in 21 minutes. Nothing was changed
  after the results were seen.
- Results are in `output/test-results.json`.

### Results

| | Spearman, mean of 6 domains [95% CI] | Spearman, all 202 [95% CI] | nDCG@10 |
|---|---|---|---|
| Experts 1 vs 2 (same resumes) | 0.65 | 0.70 | — |
| B0 random | 0.07 [−0.08, 0.20] | 0.04 [−0.10, 0.16] | 0.86 |
| B2 TF-IDF | 0.29 [0.15, 0.39] | 0.13 [0.01, 0.24] | 0.91 |
| B2 BM25 | 0.29 [0.16, 0.40] | 0.18 [0.06, 0.29] | 0.90 |
| B3 qwen sections | 0.35 [0.21, 0.45] | 0.30 [0.18, 0.41] | 0.92 |
| **B4 judge** | **0.48** [0.35, 0.58] | **0.58** [0.49, 0.66] | **0.95** |

| Domain (n) | Experts | TF-IDF | BM25 | B3 | **B4** [95% CI] |
|---|---|---|---|---|---|
| Accountant (33) | 0.47 | −0.08 | −0.07 | 0.16 | 0.17 [−0.16, 0.49] |
| Apparel (34) | 0.90 | 0.77 | 0.72 | 0.78 | 0.76 [0.53, 0.87] |
| Banking (33) | 0.57 | 0.18 | 0.29 | 0.27 | 0.41 [0.03, 0.67] |
| Finance (34) | 0.78 | 0.48 | 0.45 | 0.59 | **0.79** [0.62, 0.91] |
| Research Assistant (34) | 0.62 | −0.06 | −0.08 | −0.13 | 0.19 [−0.18, 0.54] |
| Teacher (34) | 0.56 | 0.43 | 0.43 | 0.40 | 0.53 [0.23, 0.74] |

### The pre-registered claims

| | Claim | Test: difference [95% CI] | Verdict |
|---|---|---|---|
| H1 | TF-IDF > B3 qwen sections (mean of domains) | −0.06 [−0.17, 0.07] | not supported: **not distinguishable** |
| H2 | B4 > TF-IDF (all resumes) | +0.46 [0.35, 0.57] | **supported** |
| H3 | TF-IDF > B4 (mean of domains) | −0.19 [−0.33, −0.04] | not supported. **The opposite holds:** the interval is entirely on B4's side |
| H4 | Research Assistant < 0 for TF-IDF, BM25 and B4 | −0.06 / −0.08 / +0.19, every interval spans 0 | not supported |

**Fairness:** every method passes. On the private text, scores are equal in 144 of 144
counterfactual pairs, ranks move 0 times, and B4's score changes 0 times.

### What this means

- **The LLM judge is the best method on CareerCorpus.** On all resumes it beats TF-IDF by 0.46
  (H2). Within a domain it beats TF-IDF by 0.19, an interval that does not reach 0. That second
  result is the reverse of H3, which was registered the other way round, so it is reported as an
  observed result, not as a confirmed prediction.
  - It reaches about three quarters of the experts' agreement with each other (0.48 of 0.65 per
    domain, 0.58 of 0.70 overall).
  - On Finance, B4 matches the experts (0.79 against 0.78).
- **Embeddings and word overlap are not distinguishable** (H1).
- **Dev was too small to trust for these decisions.** On dev, B4 looked worse than TF-IDF within a
  domain (0.29 against 0.38), every method reversed Research Assistant, and the experts agreed
  only 0.42. On test, with twice the resumes, none of the three holds. With ~16 resumes per
  domain, one domain's Spearman moves by ±0.5. Pre-registering the claims meant the test could
  show this, and nothing tuned to dev's noise got through.
- **What this leaves open:** reranking and B4 within a domain were set aside because of dev
  numbers that test now calls noise. Checking them on this test set would be tuning on test.
  They need a new held-out set (findings #58).
- **Accountant is hard for every method** (B4 0.17, word overlap below 0), although the experts
  agree 0.47.
- **Cost:** B4 takes 5.9 s per resume (202 in 20 minutes on an RTX 3060 laptop). TF-IDF takes
  under a millisecond. 779 of 886 quotes were found, 10 scores were cleared, and no unverified
  reason is shown.
