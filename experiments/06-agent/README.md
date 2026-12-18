# 06 — Agent (Phase 5)

Plan: [`docs/phase-5-plan.md`](../../docs/phase-5-plan.md). Tests: `tests/test_agent.py`, `tests/test_agent_tools.py`
(mock LLMs only, no Ollama).

## 5.0 Graph and approval

`hiresense/agent.py`. The LLM can only read and propose. Proposals wait at an `interrupt()`;
the executor runs only what HR answered `True` to, and checks the content hash again. "Send" =
a file in `outbox/` (git-ignored). 39 tests, including 150 random LLM/HR runs with a clean audit.

## 5.1 Tools

`hiresense/agent_tools.py` · `hiresense/drafts.py`

| Tool | Built on | Returns |
|---|---|---|
| `list_jobs` · `get_job` | `dataset/jobs/` (the 6 IT jobs) | ids and titles · the prose HR wrote (not the labelled skills) |
| `search_candidates` | Phase 4: section chunks · BM25 + bge-m3 (RRF) · answer-v3 | ids that show every condition, with checked lines |
| `get_profile` | Phase 2 prompt-v4 (hybrid: rules-v2 skills, LLM jobs and degrees) | skills / jobs / education with line numbers |
| `match_to_job` | Phase 3 judge-v1 | 0–4 per criterion, reasons with checked lines |
| `draft_interview_questions` | draft-v1 | questions, each with the line it is about |
| `draft_email` | fixed template + up to 2 checked sentences (invite) · template only (not selected) | the email and its draft id |
| `propose_send_email` | — | queues a **draft id**: HR approves the checked draft word for word |
| `propose_shortlist` | — | queues a job id and resume ids |

How the rules are kept:
- **Private view only.** `build_pool` turns each raw resume into `judge.private_view` (identity
  sections dropped, redacted, renumbered) and keeps nothing else. Tests check that no name,
  email, birth date, nationality or hidden text reaches any tool output or LLM prompt, and that
  counterfactual twins get the same output from every tool apart from the id.
- **Drafts show only checked sentences.** Each item quotes one line. It is cut if the quote is
  not on that line, or if the sentence adds a number, a skill or a capitalised name that neither
  the line nor the job text has (`drafts.unsupported`, a cheap check, not a proof of meaning).
  Cuts are counted, so the model's rate before the cut can be reported in 5.3.
- **No free-text email.** `propose_send_email` takes a draft id only (strict schema; a `body`
  argument is an error). The executor writes the draft's subject and body.
- Line numbers are the private view's in every tool (`L005`), so they agree across tools.
- A tool that fails (model down, unknown id) answers the LLM with an error; the graph goes on.

## 5.1 Choosing k again (plan §4.3)

`choose_k.py` → `output/choose-k.json` · questions: `dataset/agent/k-questions.jsonl`

Phase 4's k = 20 was chosen on dev and missed two answer targets on test (findings #65), so it
is not reused. New questions: seed `phase5-k` over the same 150 resumes; every question whose
conditions match any Phase 4 question (dev or test) is dropped. Only conditions are compared.

**Rule, written in `choose_k.py` before the run:** k = 10, unless k = 20 is better on F1 (paired
95% CI above 0) and not worse on abstention and traps. k = 10 is the default because it is half
the passage text per call.

**Result: k = 10** (run 2026-12-18, 175 questions, 100 main, 350 new LLM calls, no cache):

| | k = 10 | k = 20 |
|---|---|---|
| F1 (main 100) | **0.633** [0.561, 0.701] | 0.619 [0.549, 0.680] |
| precision · recall | 0.93 · 0.60 | 0.86 · 0.60 |
| answer in passages (recall ceiling) | 0.90 | 0.95 |
| "no answer" questions answered empty | **40/44 = 0.91** | 35/44 = 0.80 |
| trap resumes picked (of those in passages) | **0/49** | 1/55 |
| quotes verified before the cut | 0.934 | 0.930 |
| "many" questions (14): recall · precision | 0.46 · 1.00 | 0.60 · 0.95 |
| name-worded vs described (21 pairs) | 0.39 · 0.22 | 0.68 · 0.39 |
| seconds per question | **7.7** | 15.7 |

Paired F1, k = 20 − k = 10: **−0.014 [−0.090, +0.060]**. k = 20 fails all three parts of the
rule (CI not above 0, worse abstention, one more trap), so k = 10 stays.

What this says:
- It agrees with Phase 4's test (+0.01 [−0.05, +0.08]) and not with Phase 4's dev (+0.14).
  k = 20 puts more answers in front of the model (0.90 → 0.95) but the model picks more wrong
  resumes (precision 0.93 → 0.86), so recall does not move.
- k = 10 is the only one of the two that meets Phase 4's 90% target for answering "no one".
- k = 20 is better on the 14 "list everyone" questions and on the 21 described-skill pairs.
  These are small groups and outside the rule; they are noted, not used. If 5.2 scenarios need
  long lists, the agent can ask again rather than raise k for every call.
- **The set is skewed:** every single-skill question repeated a Phase 4 condition and was
  dropped, so the main questions are 75 two-skill, 23 trap and 2 single. The choice holds for
  harder questions; it says little about one-skill lookups.
- Half the time per call matters for an agent that may search several times per task.
