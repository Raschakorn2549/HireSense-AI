# Pre-registration — step 4.6, RAG test questions

> Written 2026-12-09, **before the test questions were run.** Only the number of test questions was
> looked at:
> - 149 in all, 130 worded by name and 19 by description
> - 103 in the main set
> - 23 with an empty key
> - 18 description twins with answers
>
> No test question has been retrieved or answered. This file and `run_test.py` are committed
> before the run. The script refuses to touch test otherwise.

## What runs

Everything was chosen on dev (steps 4.4–4.5). Nothing is tuned on test.

| Part | Settings |
|---|---|
| Corpus | 150 synthetic resumes, private view (identity removed, redacted, renumbered) |
| Chunks | **section** (one per section, one per job) · window (6 lines, stride 3) for H3 only |
| Retrievers | BM25 (k1 1.2, b 0.75, statistics from the chunks) · dense qwen3-embedding 0.6b · dense bge-m3 · RRF of these (constant 60, top 100 of each part, not tuned). All 7 retrievers × 2 schemes are reported. |
| Haystack | + 18,103 Kaggle section chunks · BM25, bge-m3, rrf(bm25+bge-m3) |
| Answers | **qwen3.5:4b-q4_K_M · answer-v3 · temperature 0 · section chunks, rrf(bm25+bge-m3), k = 20** (main) and k = 10 (for H4) |

## What is measured

- **Retrieval:** recall@10 of answer resumes (a resume counts if any of its chunks is in the top 10
  chunks). Also @5, @20, MRR and nDCG@10.
- **Answers:**
  - F1 / precision / recall of the kept list against the key
  - abstention, traps, near misses
  - faithfulness before the cut
  - shown but unverifiable
- **Main set:** questions worded by name with a non-empty key, "many" excluded.
  - "many" questions and description twins are reported on their own.
  - Small kinds (any skill, title, certification: 2–3 questions each) are reported pooled in
    their group, not one by one.
- **Intervals:** 95% bootstrap over questions, 1,000 rounds, seed `phase4`. Main-set intervals are
  stratified by group (single condition / two conditions / trap). Differences are paired by
  question.

## What is claimed: the rule decided now

A claim is **supported** only if the 95% interval of the paired difference lies entirely above 0.

| | Claim | On dev (difference [95% CI]) |
|---|---|---|
| H1 | rrf(bm25+bge-m3) > BM25, recall@10, **description-worded** questions, among the Kaggle resumes | +0.16 [+0.03, +0.30], supported on dev |
| H2 | BM25 > dense bge-m3, recall@10, name-worded main set, section chunks | +0.09 [+0.03, +0.16], supported on dev |
| H3 | section > window chunks, BM25 recall@10, name-worded main set | +0.05 [−0.001, +0.10], not supported on dev |
| H4 | answer F1 at k = 20 > at k = 10, main set | +0.14 [+0.08, +0.21], supported on dev |
| (null) | rrf(bm25+bge-m3) vs BM25 on the name-worded main set: **expected not distinguishable** | −0.007 [−0.04, +0.03] |

"Which retrieval is best" is answered with these claims. Where a claim is not supported, the
methods are reported as **not distinguishable**, not as a winner and a loser. The test has 18
description twins (dev 21), so H1's interval will be wide.

## Targets (plan §5, answer-v3 at k = 20): pass or miss, no interval

| Target | On dev |
|---|---|
| faithfulness before the cut ≥ 90% | 93.4% ✅ |
| questions with an empty key answered empty ≥ 90% | 72.7% ❌ |
| trap resumes picked = 0 | 1 of 57 in the passages ❌ |
| shown but unverifiable = 0 | 0 ✅ |
| every graded counterfactual pair gives identical chunks | 24 / 24 ✅ |

The two targets missed on dev are expected to be missed on test too. They are reported as misses,
with the failure kinds counted (findings #64).

## Rules for the run

- It runs once: `run_test.py --split test`. `output/test-run.json` records the commit and the time.
- **Nothing is changed after the results are seen.** A rerun needs `--rerun-reason`; the reason is
  written into the file and into the plan's decision log as a post-test change.
- The dry run of the same script on dev reproduced every number in `retrieval-dev.json`,
  `haystack-dev.json` and `answers-dev.json` exactly, with 288 of 288 answers from the cache
  (`output/test-dryrun-dev.json`).
- Test answers are new LLM calls; they are cached like dev's. Kaggle text stays in cache/.
