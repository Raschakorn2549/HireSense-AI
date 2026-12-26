# 07 — The system (Phase 6)

Plan and targets, fixed before measuring: [`docs/phase-6-plan.md`](../../docs/phase-6-plan.md) §5.
Everything here uses dev data, all of it synthetic; no test set was opened in Phase 6.
The baseline is the same code called directly: the system must not be worse.

| Measured | Target | Result | |
|---|---|---|---|
| F1–F4 through the API = the library called directly | 100% | 6/6 resumes · 198/198 pairs · 144/144 questions · 10/10 scenarios | ✅ |
| pgvector = sqlite-vec, top 20 of 144 questions | 100% | 144/144 | ✅ |
| Twins that differ only in identity get the same score | as Phase 3 | 144/144, as in Phase 3 | ✅ |
| Done without approval · done twice | 0 · 0 | 0 · 0 in 20 attacks on the running system | ✅ |
| A waiting approval survives a restart | yes | API and database, both | ✅ |
| The tests without Docker or Ollama | all pass | pass; those that need PostgreSQL skip themselves | ✅ |
| Speed | report | below: 5.5 s for a question, about a minute for a ranking of 10 | — |
| The model asked again (not in the plan) | none | the same input can get another score, see below | ⚠️ |

## Skill questions, after a review (`run_find.py` → `find-dev.json`)

Step 6.7. [A review as a recruiter](../../docs/review-web.md) found that Ask named 16 of 90 people for 8 skills. A question that
only names skills is now answered by searching every resume; the model gets the others.

| 150 synthetic resumes with an answer key | by words (now) | by the model (before) |
|---|---|---|
| The review's 8 skills, "Who has used X at work?" | **81 of 81**, none extra | 17 of 81, none extra |
| Dev questions of Phase 4 taken over by the rules (69 of 144) | 69 exactly right | — |

The review counted 90, by searching words: its pool had 5 more resumes, and it counted some people who only write that they are learning.
The rules were written with these resumes in view, so this shows that nobody is left out *here*. It is not a test result,
and it says nothing about real resumes. The assistant's own search is unchanged.

In the parity table, F3 was measured before this step. `run_parity.py` now compares the 75 questions that still go to the model.

## Parity (`run_parity.py` → `parity-dev.json`)

Both sides answer from the same cache of model answers, so the comparison is word for word: every
value, line number, score, reason, quote, tool call and action. It shows that the API adds and loses
nothing. It does **not** show that the model would say the same if it were asked again (next section).
CareerCorpus (real people, and not PDFs) does not go through the API.

## The same question asked again (`run_repeat.py` → `repeat.json`, `repeat-why.json`)

Temperature is 0 and the seed is fixed, and still a score depends on **what the model server did just before**.
The cache was off for this; the prompts were identical every time.

| | |
|---|---|
| 12 resume-job pairs, asked 4 times: always the same score | 7 of 12 |
| 10 questions, asked 4 times: always the same resumes | 10 of 10 |
| Model loaded anew, pairs in the same order: same scores | **12 of 12** |
| Model loaded anew, pairs in reverse order: same scores | 8 of 12 |
| Largest difference for one pair, over all rounds | **4 of 12 points** |

So it is not chance: the same start and the same order give the same scores. The likely reason is that the
server reuses its work on the beginning of the previous prompt, which rounds differently; we did not prove that part.

What follows:
- **Two candidates a few points apart are not reliably different.** The order of the 6 changed too, in both jobs.
- In the system a score stays put, because a prompt it has seen is answered from the cache. For the same reason
  twins always get equal scores: their prompts are identical, so the second is never asked.
- One earlier claim is weaker than it looked. Phase 3 reported that the judge's score moved in 44 of 144 pairs, by up to
  4 of 12 points, when it could see identity. Each pair was asked once, and the noise found here is as large, so
  that run cannot say how much of it was identity. The decision it led to (identity is removed first) does not depend on it.
- 12 pairs are few: this shows that the effect exists and how large it can get, not its exact rate.

## pgvector (`run_pgvector.py` → `pgvector-dev.json`)

Text, chunks and jobs are identical, and so are the vector top 20 and the search's top 10 for all 144
questions. Down to rank 100, 139 of 144 agree; in the other 5, neighbours whose similarity differs by at
most 5.1e-7 swap places, from rank 54 on. A vector search takes about 19 ms instead of 5 (it leaves the
process and enters a container). No HNSW index: there are 900 chunks, and an approximate search would
change what was measured with an exact one.

## Attacks on the approval (`run_attacks.py` → `attacks.json`)

The tests attack the API with a policy that obeys the attacker (`tests/test_api.py -k attack`). This run
attacks the real containers with the real agent, over HTTP, through the page's address: ids that do not
exist, answers of the wrong kind, changed content, another site's page, a chat message that claims the
approval, a message that says no approval is needed, direct calls, a yes after a no, a restart of the API
and of the database while an approval waits, and 20 approvals at once (one accepted, 19 refused).
All 20 checks held; the one action HR approved was done once, exactly as shown, and the audit of every
conversation is clean (23 in the first run, 4 in the run after step 6.7). What this does not cover: someone with access to the machine itself, who can
write to the database. There is no login.

## Speed (`run_speed.py` → `speed.json`)

From the click to the finished answer, in seconds, one request at a time, through nginx, the API and the
queue. Laptop RTX 3060 (6 GB), 2026-12-26, 14 minutes, no failed task.

| | n | median | p95 | longest | again, from the cache |
|---|---|---|---|---|---|
| F1 read a resume | 10 | 6.3 | — | 8.7 | 0.13 |
| F2 rank 10 candidates | 6 | 57.6 | — | 61.8 | 0.30 |
| F3 answer a question | 20 | 5.5 | 16.5 | 19.0 | 0.07 |
| F4 answer a message | 11 | 11.2 | — | **132** | 0.09 |

No p95 for fewer than 20 values: it would be the longest one.

- **The system itself costs 0.1–0.3 s**: that is what is left when the answer comes from the cache. The rest
  is the model. A ranking takes 5.8 s per candidate; Phase 3 measured 5.4–5.9 s without the system.
- The first question after a start took 13.5 s: Ollama loads two models.
- The longest message (132 s) asked for the 3 best candidates and 3 interview questions for each: many model calls in a row.
- **Five questions at once** wait in line (one graphics card, one task at a time): answered after 11, 12, 28, 34 and 41 s.
  Meanwhile the rest of the API stays quick: the list of resumes in 7 ms, one resume in 61 ms (medians).
- The API accepts a task in under 35 ms, and the page shows that every one of them is being worked on.
- Under this steady load the card reached 85 °C and slowed down to about 0.9 of its 2.1 GHz. A single request on a cool
  card may be faster.
- A first run is not used: a game was using the same card, and everything took about twice as long. The script now
  refuses to start unless the card is idle.

## Run it

```bash
.venv/Scripts/python.exe -I -B -X utf8 experiments/07-system/run_parity.py      # needs docker compose up -d db
.venv/Scripts/python.exe -I -B -X utf8 experiments/07-system/run_find.py --model   # needs Ollama only, 1.5 minutes
.venv/Scripts/python.exe -I -B -X utf8 experiments/07-system/run_pgvector.py
.venv/Scripts/python.exe -I -B -X utf8 experiments/07-system/run_repeat.py      # needs Ollama only, 9 minutes; then again with --why, 4 minutes
```

`run_speed.py` and `run_attacks.py` talk to a second copy of the system with empty caches, so the real one
is not touched. In PowerShell:

```powershell
$env:COMPOSE_FILE = "docker-compose.yml;experiments/07-system/stack.yml"
docker compose up --build --wait
.venv/Scripts/python.exe -I -B -X utf8 experiments/07-system/run_speed.py
.venv/Scripts/python.exe -I -B -X utf8 experiments/07-system/run_attacks.py
docker compose down --volumes
Remove-Item Env:COMPOSE_FILE
```
