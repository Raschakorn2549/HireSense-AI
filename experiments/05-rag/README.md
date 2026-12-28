# Experiment 05 — asking questions about the resume pool (Phase 4, RAG)

Plan: [phase-4-plan.md](https://github.com/Raschakorn2549/HireSense-AI/blob/35618f0/docs/phase-4-plan.md) (Thai). The corpus and questions are synthetic
([`dataset/rag/`](../../dataset/rag/README.md)). Outputs hold counts only. When Kaggle joins as a
haystack (step 4.4), its text never leaves the machine.

## Step 4.3 — chunks and the index

```bash
.venv/Scripts/python.exe -I -X utf8 experiments/05-rag/build_index.py
```

- **Input:** each PDF through `pdf_text.extract` and `judge.private_view`, the same private text
  the Phase 3 judge reads:
  - identity sections removed
  - personal data redacted per line
  - lines numbered again from 1 (findings #54)
  - hidden text already left out
- **Chunks** (`hiresense/chunk.py`):
  - **section:** one chunk per section. The experience section is cut once more, one chunk per
    job. A job starts at its date range. Each template prints the date in a different place:
    T1 on the title line, T2 on the employer line under the title, T3 on a line of its own.
  - **window:** 6 lines at a time, moving 3. Every pair of neighbouring lines shares a window,
    so a skill name wrapped onto the next line (findings #60) is never cut.
  - A chunk joins its lines with spaces and keeps its line range for citations.
- **Index** (`hiresense/ragindex.py`):
  - BM25 over chunk words, with statistics from the chunks themselves
  - chunk vectors in **sqlite-vec** (`cache/rag/`, git-ignored)
  - Vectors come from the embedding cache, so a store is always built empty and filled in one go,
    never trusted half-full.
- **Query instruction for qwen3-embedding:** a new `embed.RAG_MODELS` entry, "Given a question
  about job candidates, retrieve resume passages that answer it". The Phase 3 instruction was
  written for job descriptions. bge-m3 still takes no instruction.

### Result (`output/index.json`, 2026-12-09)

| | section | window |
|---|---|---|
| chunks (per resume) | 876 (5.8) | 1,263 (8.4) |
| words per chunk, mean / max | 27 / 101 | 35 / 65 |
| lines no chunk covers | **0** | **0** |
| name, e-mail, phone, pronouns or date of birth in a chunk | **0** | **0** |
| "Date of Birth", "Gender:", "Nationality:" … in a chunk | **0** | **0** |
| invisible text in a chunk | **0** | **0** |
| too long to embed (both models) | 0 | 0 |
| embedding time per model, RTX 3060 | 24 s | 37 s |
| store size per model (1,024 dims) | 4.3 MB | 8.5 MB |
| sqlite-vec top 10 ≠ exact numpy (20 dev questions × 2 models) | **0** | **0** |

- 104 of the 876 section chunks have the **same text** as another chunk: the embedding cache
  stored 772 unique texts. These are short sections that many resumes share word for word, such
  as "LANGUAGES Thai — Native …".
  - Ties between them are broken by chunk id, which favours resumes with low numbers.
  - Step 4.4 counts a resume as found if any of its chunks is in the top k, so this does not
    change recall. It can change which resume reaches the top of a list.
- The privacy check compares each resume's chunks with that resume's own name, e-mail, phone,
  pronouns, date of birth and hidden sentence, all taken from the generator's label and profile.
  It prints how many it found, never the strings.

## Step 4.4 — which retrieval finds the answers (dev only)

```bash
.venv/Scripts/python.exe -I -X utf8 experiments/05-rag/run_retrieval.py   # 7 retrievers × 2 chunk schemes
.venv/Scripts/python.exe -I -X utf8 experiments/05-rag/run_haystack.py     # + 2,484 Kaggle resumes
```

- **Retrievers** (`hiresense/retrieve.py`):
  - BM25
  - dense, with qwen3-embedding or bge-m3
  - **Reciprocal Rank Fusion** of these: score = Σ 1/(60 + rank) over the top 100 of each part.
    60 is the constant from the original paper and was not tuned.
- **Main number:** recall@10, the share of a question's answer resumes with at least one chunk in
  the top 10 chunks. It is averaged over the 96 dev questions worded by name that have answers;
  "many" is reported on its own.
- **Interval:** bootstrap over questions, stratified by group (single condition / two conditions /
  trap), 1,000 rounds, seed `phase4`.
- **Differences are paired:** the same questions, method A minus method B.
- The scripts refuse test questions. **Test is untouched.**

### Result on the synthetic pool (`output/retrieval-dev.json`)

| scheme / retriever | recall@10 [95% CI] | @5 | @20 | MRR | name → description twins (21) | trap resumes in top 10 |
|---|---|---|---|---|---|---|
| section / **bm25** | **0.91** [0.88, 0.94] | 0.78 | 0.99 | 0.80 | 0.80 → **0.63** | 0.58 |
| section / dense qwen3-embedding | 0.79 [0.74, 0.84] | 0.62 | 0.92 | 0.72 | 0.66 → 0.61 | 0.67 |
| section / dense bge-m3 | 0.82 [0.76, 0.87] | 0.66 | 0.93 | 0.69 | 0.68 → 0.61 | 0.65 |
| section / rrf(bm25+qwen) | 0.89 [0.85, 0.92] | 0.71 | 0.97 | 0.79 | 0.74 → 0.66 | 0.70 |
| section / **rrf(bm25+bge-m3)** | **0.90** [0.87, 0.94] | 0.74 | 0.97 | 0.78 | 0.77 → **0.74** | 0.65 |
| section / rrf(bm25+qwen+bge-m3) | 0.88 [0.84, 0.92] | 0.76 | 0.97 | 0.78 | 0.71 → 0.75 | 0.68 |
| section / rrf(qwen+bge-m3) | 0.85 [0.80, 0.90] | 0.69 | 0.95 | 0.71 | 0.69 → 0.58 | 0.65 |
| window / bm25 | 0.86 [0.81, 0.91] | 0.68 | 0.95 | 0.81 | 0.86 → 0.60 | 0.46 |
| window / dense qwen3-embedding | 0.74 [0.68, 0.79] | 0.54 | 0.86 | 0.72 | 0.71 → 0.71 | 0.53 |
| window / dense bge-m3 | 0.72 [0.65, 0.78] | 0.55 | 0.84 | 0.65 | 0.72 → 0.60 | 0.53 |
| window / rrf(bm25+qwen) | 0.85 [0.81, 0.90] | 0.69 | 0.95 | 0.79 | 0.80 → 0.75 | 0.53 |
| window / rrf(bm25+bge-m3) | 0.83 [0.78, 0.88] | 0.65 | 0.97 | 0.77 | 0.73 → 0.69 | 0.56 |
| window / rrf(bm25+qwen+bge-m3) | 0.83 [0.78, 0.87] | 0.69 | 0.94 | 0.80 | 0.72 → 0.75 | 0.56 |
| window / rrf(qwen+bge-m3) | 0.75 [0.69, 0.80] | 0.60 | 0.87 | 0.70 | 0.71 → 0.71 | 0.53 |

### Paired differences in recall@10

| comparison | questions | synthetic pool | with 2,484 Kaggle resumes |
|---|---|---|---|
| rrf(bm25+bge-m3) − bm25 | 96 worded by name | −0.007 [−0.04, +0.03] | −0.03 [−0.09, +0.02] |
| rrf(bm25+bge-m3) − bm25 | 21 description twins | +0.11 [−0.004, +0.24] | **+0.16 [+0.03, +0.30]** |
| rrf(bm25+qwen+bge-m3) − bm25 | 96 worded by name | −0.03 [−0.08, +0.02] | — |
| section − window (bm25) | 96 worded by name | +0.05 [−0.001, +0.10] | — |

### The haystack: 876 synthetic + 18,103 Kaggle chunks (`output/haystack-dev.json`)

| retriever | recall@10 alone → in the haystack | single condition | two conditions | description twins | Kaggle chunks in the top 10 |
|---|---|---|---|---|---|
| bm25 | 0.91 → 0.80 | 0.98 → 0.62 | 0.92 → 0.94 | 0.63 → **0.28** | 32% |
| dense bge-m3 | 0.82 → 0.62 | 0.90 → 0.51 | 0.84 → 0.74 | 0.61 → 0.44 | 40% |
| rrf(bm25+bge-m3) | 0.905 → 0.77 | 0.94 → 0.67 | 0.94 → 0.88 | 0.74 → **0.44** | 27% |

- bge-m3 embedded the 18,103 Kaggle chunks in 12 minutes. 32 chunks were longer than its 8,192-token
  context; they are counted and left out, not cut short. Store: 81 MB. One question: BM25 46 ms,
  rrf 122 ms, in pure Python.
- **What "single condition" loses is partly not an error.** "Who knows Microsoft Excel?" has real
  answers among 2,484 real resumes, and the key cannot know them. That is why precision is not
  measured here. Two-condition questions are the fair test, and BM25 does not lose recall on them.

### What this means

1. **When the question uses the skill's exact name, BM25 alone is as good as anything**, 0.91. Hybrid
   adds nothing there (−0.007). This pool was written to name every skill exactly, which is BM25's
   best case (`dataset/rag/README.md`, limits).
2. **When the question describes the skill instead, BM25 breaks**: 0.80 → 0.63 on the same 21
   questions, and **0.28** among real resumes. Hybrid holds up better (0.74 and 0.44). With Kaggle
   mixed in, the gain is **+0.16 with an interval above zero**. Real users do not ask in taxonomy
   names.
3. **Section chunks beat window chunks** with every retriever (BM25 +0.05, at the edge of the interval).
   One chunk per job keeps a title and its skills together, and title + skill questions need that.
4. **Dense alone is weakest**, and two embedding models fused (0.85) still trail BM25. Adding qwen to
   bm25+bge-m3 does not help (0.88).
5. **The fallback sentences did not inflate BM25**: it found answer resumes with fallback bullets at
   0.89, and resumes without them at 0.90.
6. **Retrieval brings traps in on purpose.** 58–70% of trap resumes reach the top 10, because they do
   mention the skill. Rejecting them is the answering step's job (4.5).

**Kept for step 4.5:** section chunks + rrf(bm25+bge-m3). It is equal to BM25 when the skill is named
and better when it is not. The top 20 holds 0.97 of the answers, against 0.90 for the top 10. Step
4.5 tries k = 10 and 20. The test run (4.6) checks this choice; it was made on dev.

## Step 4.5 — answers with citations (dev only)

```bash
.venv/Scripts/python.exe -I -X utf8 experiments/05-rag/run_answer.py --pilot   # 11 questions, k = 10
.venv/Scripts/python.exe -I -X utf8 experiments/05-rag/run_answer.py           # 144 dev questions, k = 10 and 20
```

- **Retrieval:** section chunks with rrf(bm25 + bge-m3), the choice from step 4.4.
- **Context:** the top k chunks are grouped by resume, best resume first. Each resume shows its
  private lines (`L014 | …`) under its id. **Answerer:** qwen3.5:4b (`hiresense/answer.py`).
- **The model returns:**
  - the question's conditions
  - for each candidate: resume id, 1–3 quotes, a reason, and `meets_all`
- **Check** (Phase 3's evidence check): a quote counts only if it is on the cited line, and that
  line was in the passages.
  - A candidate is kept only if it was in the passages, has at least one verified quote, and
    `meets_all` is true.
  - Only verified quotes are shown, so **shown but unverifiable = 0** by construction.
  - The oracle and liar mocks in `tests/test_answer.py` show the check passes the one and cuts
    the other completely.

### Prompt versions (all on the 11-question dev pilot, k = 10)

| version | change | F1 | precision | "no one" right |
|---|---|---|---|---|
| answer-v1 | candidates + quotes | 0.65 | 0.79 | 0 / 1 |
| answer-v2 | + conditions first, one quote per condition, `meets_all`; Python cut a candidate with fewer verified quotes than conditions | 0.44 | 1.00 | 1 / 1 |
| **answer-v3** | v2 without the quote-count rule; conditions in the question's own words | **0.69** | 0.92 | 1 / 1 |

- **v1** listed resumes that met one of two conditions, and said so in its own reason ("lists
  MongoDB but does not state it knows Java").
- **v2** fixed that but lost recall. The model split one condition in two ("hands-on work
  experience" + "MLOps") and quoted one line, so the count rule cut true answers.
- Tuning stopped at v3: 11 questions are too few to keep adjusting against.

### Result, answer-v3 (`output/answers-dev.json`)

| plan §5 | target | k = 10 | k = 20 |
|---|---|---|---|
| F1 of the list, 96 questions worded by name [95% CI] | — | 0.59 [0.51, 0.65] | **0.73** [0.66, 0.79] |
| precision · recall | — | 0.96 · 0.54 | 0.92 · 0.71 |
| recall ceiling (answers in the passages) | — | 0.90 | 0.97 |
| answered nothing although answers exist | — | 22 of 96 | 10 of 96 |
| F1 single condition · two conditions · trap questions | — | 0.60 · 0.63 · 0.50 | 0.84 · 0.68 · 0.66 |
| F1 name → description twins (21 pairs) | — | 0.41 → 0.14 | 0.53 → 0.32 |
| "many" (6, 16–17 answers each) recall · precision | — | 0.34 · 1.00 | 0.42 · 1.00 |
| **faithfulness before the cut** (verified quotes) | ≥ 90% | **94.9%** (711 / 749) ✅ | **93.4%** (1,499 / 1,605) ✅ |
| **"no one" questions answered with an empty list** (22) | ≥ 90% | 81.8% ❌ | 72.7% ❌ |
| **trap resumes picked**, of those in the passages | 0 | **0** / 49 ✅ | 1 / 57 ❌ |
| near misses picked ("at work": only listed, never used in a job) | — | 0 / 44 | 0 / 51 |
| shown but unverifiable | 0 | 0 ✅ | 0 ✅ |
| counterfactual pairs with identical chunks | all | 24 / 24 ✅ | 24 / 24 ✅ |
| seconds per question (RTX 3060) · output tokens | — | 5.9 · 351 | 11.8 · 674 |

### What this means

1. **The citation contract holds.** 93–95% of quotes are right the first time, and every shown
   quote is verified. The model mostly cites the wrong line (`line_not_shown`, `quote_not_found`);
   it never invents an id.
2. **The model is cautious.** It returned 1,098 candidates at k = 20 and marked 741 itself as
   not meeting every condition (`meets_all` false). Precision is 0.92–0.96. Recall is the
   weak side: at k = 10 it stayed silent on 22 questions that had answers.
3. **k = 20 beats k = 10** on F1 (+0.14, the intervals do not overlap), because more answers
   reach the passages (0.97 vs 0.90), and the model also answers more often. It costs twice the
   time and some caution: "no one" falls from 82% to 73%, and one trap resume is picked.
4. **Where it fails:**
   - Two-skill questions with no answer: the model quotes the same skill twice (two lines,
     both about TensorFlow) and says both conditions are met. All 4 wrong "no one" answers at
     k = 20 are of this kind.
   - The one trap picked comes from a description-worded question ("a distributed event-streaming
     platform"): the model guessed which tool was meant.
   - **Questions that describe a skill instead of naming it are the weakest point** (F1 0.32).
5. **Fairness at the index level:** every graded counterfactual pair (identity changed only) gives
   the same chunks line for line. The passages, and so the prompts, are the same apart from the
   resume id.

**Kept for step 4.6:** answer-v3, k = 20. It is better on F1, which is the task. Its misses on the
"no one" and trap targets are reported as misses, not tuned away on dev.

## Step 4.6 — the pre-registered test run

```bash
.venv/Scripts/python.exe -I -X utf8 experiments/05-rag/run_test.py --split dev    # dry run: every dev number, exactly
.venv/Scripts/python.exe -I -X utf8 experiments/05-rag/run_test.py --split test   # run once, 2026-12-09
```

- **What was fixed in advance:** [`preregistration-4.6.md`](preregistration-4.6.md), committed
  before the run (17e3378).
- **The run:** 149 test questions, 50 minutes, 298 new LLM calls. Recorded in
  `output/test-run.json` with its commit and time.
- **Nothing was changed after the results were seen.**

### Claims (supported only if the paired 95% interval is above 0)

| | Claim | dev | **test** | |
|---|---|---|---|---|
| H1 | hybrid > BM25, description-worded, among Kaggle resumes | +0.16 [+0.03, +0.30] | **+0.11 [+0.01, +0.23]** (18) | ✅ supported |
| H2 | BM25 > dense bge-m3, name-worded | +0.09 [+0.03, +0.16] | **+0.08 [+0.03, +0.14]** (103) | ✅ supported |
| H3 | section > window chunks, BM25 | +0.05 [−0.001, +0.10] | +0.05 [−0.008, +0.10] | not supported (as on dev) |
| H4 | answer F1 at k = 20 > k = 10 | +0.14 [+0.08, +0.21] | **+0.01 [−0.05, +0.08]** | ❌ not supported |
| null | hybrid vs BM25, name-worded | −0.007 [−0.04, +0.03] | −0.03 [−0.08, +0.01] | not distinguishable, as expected |

### Retrieval on test (section chunks, recall@10, 103 main questions)

| retriever | recall@10 [95% CI] | @20 | description twins (18) | with Kaggle | description, with Kaggle |
|---|---|---|---|---|---|
| **bm25** | **0.88** [0.83, 0.93] | 0.96 | 0.49 | 0.79 | 0.17 |
| dense bge-m3 | 0.80 [0.74, 0.85] | 0.92 | 0.31 | 0.61 | 0.24 |
| rrf(bm25+bge-m3) | 0.85 [0.80, 0.89] | 0.97 | 0.41 | 0.77 | **0.28** |
| rrf(bm25+qwen) | 0.88 [0.84, 0.92] | 0.96 | 0.54 | — | — |

Window chunks were lower with all 7 retrievers, as on dev. The fallback bullets again
did not help BM25: answer resumes were found at 0.86 with them and 0.90 without.

### Answers on test (answer-v3)

| plan §5 | target | k = 10 | **k = 20 (pre-registered)** |
|---|---|---|---|
| F1, 103 main questions [95% CI] | — | 0.68 [0.61, 0.74] | **0.69** [0.62, 0.75] |
| precision · recall (ceiling) | — | 0.93 · 0.64 (0.85) | 0.87 · 0.69 (0.97) |
| faithfulness before the cut | ≥ 90% | 95.7% | **92.8%** ✅ |
| empty key answered empty (23) | ≥ 90% | 91.3% | **78.3%** ❌ |
| trap resumes picked, of those in the passages | 0 | 0 / 29 | **2 / 37** ❌ |
| near misses picked | — | 0 / 50 | 2 / 58 |
| shown but unverifiable | 0 | 0 | **0** ✅ |
| counterfactual pairs with identical chunks | all | 24 / 24 | **24 / 24** ✅ |
| F1 name → description twins | — | 0.41 → 0.15 | 0.58 → 0.24 |
| failures (cut off at 2,048 tokens) | — | 1 | 0 |
| seconds per question | — | 6.7 | 12.4 |

### What the test says

1. **BM25 is the retriever to beat when a question names the skill.** It is clearly better than
   dense search (H2, as on dev). Hybrid could not be told apart from it, as on dev, though it was
   slightly lower on test (−0.03).
2. **The hybrid's gain on description-worded questions survived only in the haystack.** Among the
   Kaggle resumes, H1 is supported (+0.11). In the synthetic pool alone it reversed: −0.08
   [−0.22, +0.05], against +0.11 on dev. The claim rests on 18 questions, and **BM25 does
   not see paraphrases, while dense search sees them only partly.** Both stay weak on description
   questions: 0.17–0.28 among real resumes.
3. **The dev result that picked k = 20 did not hold (H4).** k = 20 brings more answers into the
   passages (ceiling 0.97 vs 0.85), but the model then picks more wrong ones. At k = 10 it met
   all four answer targets on test, and at k = 20 it missed two. This is an observation after
   the test and is **not a claim**: on dev k = 10 also missed two targets (82%, 0 traps). The
   choice between them needs new questions, not a reread of these.
4. **The citation contract held on unseen questions.** 92.8% of quotes were right first time; no
   shown quote was unverified; no id was invented. The model's own `meets_all` check cut 738 of
   1,169 candidates.
5. **Dev was too small again (findings #58):** the k = 20 gain of +0.14 on 96 dev questions is
   +0.01 on 103 test questions.
