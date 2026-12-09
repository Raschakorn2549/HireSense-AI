# Experiment 05 — asking questions about the resume pool (Phase 4, RAG)

Plan: [`docs/phase-4-plan.md`](../../docs/phase-4-plan.md). The corpus and questions are synthetic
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
