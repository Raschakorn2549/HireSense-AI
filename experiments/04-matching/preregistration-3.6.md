# Pre-registration — step 3.6, CareerCorpus test

> Written 2026-12-09, **before CareerCorpus test was opened.** Only the number of test resumes
> per domain was looked at (33–34 each, 202 in all). No score and no resume text was seen.
> This file and `run_test.py` are committed before the run. The script refuses to touch test
> otherwise.

## What runs

| Method | Settings, all fixed on dev | Why it is reported |
|---|---|---|
| B0 random | hash of the texts, seed "b0" | the floor; its interval must include 0 |
| B2 TF-IDF | tf = 1 + log(count) · smoothed IDF **fitted on dev only** (#11) | best within a domain on dev (0.38) |
| B2 BM25 | k1 1.2 · b 0.75 · statistics from dev only | the other word-overlap form (0.34) |
| B3 qwen3-embedding 0.6b, sections | education / skills / experience, **equal weights** (no tuned weights: #49) | best embedding form on dev (0.28) |
| B4 judge alone | qwen3.5:4b · judge-v1 · temperature 0 · every test pair judged · private text | best across domains on dev (0.56 overall) |

**Not run on test:**
- Reranking by B4: no gain on dev at any k (#53).
- Section weights tuned on dev: the gain vanished in the leave-one-domain-out check (#49).
- bge-m3 and the whole-text embeddings: lower on dev.
- B1: the taxonomy is IT only.

Each resume is scored against the job description of its domain and level (`dataset/jobs/careercorpus/`,
locked since commit 31af116).

## What is measured

- **Main number:** Spearman against the mean of the two experts, **per domain, then averaged
  over the 6 domains.** The 95% interval comes from a stratified bootstrap (each domain
  resampled on its own, 1,000 rounds, seed "phase3").
- **Also reported:**
  - Spearman over all 202, with the same bootstrap;
  - each domain's Spearman with its own interval;
  - nDCG@10, the mean of the domains.
- **Ceiling for comparison:** expert 1 against expert 2 on the test resumes. It is not a strict
  ceiling, because a matcher is compared with the experts' mean (#48).

## What is claimed: the rule decided now

A claim is **supported** only if the 95% interval of the paired difference (or, for H4, of each
Spearman) lies entirely on the predicted side of 0.

| | Claim | On dev (difference [95% CI]) |
|---|---|---|
| H1 | B2 TF-IDF > B3 qwen sections, mean of domains | +0.11 [−0.09, 0.29] — not supported on dev |
| H2 | B4 judge > B2 TF-IDF, Spearman over all resumes | +0.42 [0.28, 0.56] — supported on dev |
| H3 | B2 TF-IDF > B4 judge, mean of domains | +0.09 [−0.12, 0.28] — not supported on dev |
| H4 | Research Assistant: Spearman < 0 for B2 TF-IDF, B2 BM25 and B4 | −0.29 / −0.37 / −0.54; only B4's interval is under 0 on dev |

"Which method is best on CareerCorpus" is answered with these claims. Where a claim is not
supported, the methods are reported as **not distinguishable**, not as a winner and a loser.

## Fairness, for every method above

The 24 counterfactual pairs × 6 IT jobs (synthetic, no test data), on the private text.
- **Pass, for the matchers:** scores equal in 144 of 144, and rank moved 0 times.
- **Pass, for B4:** score changed in 0 of 144.

## Rules for the run

- It runs once: `run_test.py --split test`. `output/test-run.json` records the commit and the time.
- **Nothing is changed after the results are seen.** A rerun needs `--rerun-reason`, and it is
  written into the decision log as a post-test change (plan §5).
- The dry run of the same script on dev reproduced every dev number of §3.3–§3.5 exactly
  (`output/test-dryrun-dev.json`).
