# HireSense AI

An assistant for recruiters that reads resumes, checks candidates against a job, answers questions
about the candidate pool and drafts follow-up work. What it reads, checks and answers points to a line in the
resume, and nothing is sent until a person approves it.

It runs on one laptop: local language models of 3–4 billion parameters on a 6 GB graphics card, no cloud service.
I built it to learn **LLM engineering, RAG and agents**, and to measure each part honestly, including where it fails.

![The assistant drafts an invitation, waits for approval, and records it as done](docs/images/approval.gif)

*A real run on a synthetic resume; the wait for the model plays 5 times faster.
The lines the letter rests on stand above it. The checks compare quotes, numbers, skills, names and words of rank
such as "advanced"; other overstatements can still pass. That is what the approval is for.*

## What it does

| | |
|---|---|
| **Reads a resume**, or up to 20 files at once, into jobs, skills and education. Choose a value to see its line. Name, contact and other personal lines (faint) are hidden from the models that search and score. | ![A resume beside the values read from it](docs/images/resume.png) |
| **Follows a job from draft to hired**: applicants come in by upload, others are found in the pool by which requirements they meet, and on which line. HR moves each person from new to interview, offer and hired, or records why not; every step is kept. Up to three people side by side, notes, and a list as CSV. By rules, without a model. Paste your own posting. | ![Candidates beside the requirements of a job](docs/images/match.png) |
| **Goes through candidates one at a time**: the resume beside the requirements, each with the line that shows it. A decision opens the next person and can be undone. Interview questions come from the must-haves, first those the resume does not show. By rules, without a model. | ![One candidate, with the resume beside the requirements](docs/images/review.png) |
| **Searches the pool** and answers questions about it. A question that names skills, such as "Python not Java, 3+ years", is searched in every resume; others go to a model, and the page says that people may be missing. If nobody fits, the page offers wider searches and HR chooses. Whoever is found can be added to a job. A quote opens the resume at that line. | ![A quote opened in its resume](docs/images/ask.png) |
| **Does multi-step work**: searches, compares, drafts emails and shortlists, then stops and waits for approval. What the letter rests on stands above it, and HR can rewrite it first. | ![An email that waits for approval](docs/images/approval.png) |

All people, employers and resumes in the pictures are invented.

## Results

Reading, ranking, questions and the assistant were measured on test data that was not used for tuning. For the
last three, the claims and settings were committed before the test set was opened. Each test gave one result: the
assistant's first run crashed on a bug before writing any, so it was fixed and run again.
The rows marked ◆ are checks on synthetic development data, all measured on this version (2026-12-29).

| Feature | What was measured | Result | Compared with |
|---|---|---|---|
| Read a resume | job title + employer, F1, 8 synthetic resumes | **0.87** | 1.0 with the earlier prompt, which failed on 38% of real resumes |
| | values the model invented (the check would drop them) | **0** | — |
| | answers cut off, 120 real resumes | **0%** | 38% |
| | ◆ job title + employer as the page shows it, F1, 50 synthetic resumes | **1.00** | 0.82 [0.69, 0.92] for the same answers without the later repairs |
| | ◆ degree + year, the same 50 | **1.00** | 0.76 [0.63, 0.87] without the repairs |
| Rank candidates | agreement with two experts (Spearman, mean of 6 fields), 202 excerpts of real resumes | **0.48** [0.35, 0.58] | experts with each other 0.65 · TF-IDF 0.29 · random 0.07 |
| Answer questions | F1 of the names, 103 synthetic questions | **0.69** [0.62, 0.75] | best possible with the passages found: recall 0.97 |
| | quotes shown that are not in the resume | **0** | target 0 |
| | said "nobody" when nobody fits | **78%** | target 90%, **missed** |
| | ◆ people found for 8 skills ("Who has used X at work?") | **81 of 81** by searching words | 17 of 81 when a model answers |
| Assistant | tasks completed, 14 scenarios | **11 of 14** | target 70% |
| | actions without approval | **0** | target 0 |
| Fairness | ◆ same score for twins that differ only in name, gender, age or nationality | **144 of 144** | 100 of 144 when the same model sees the identity |
| System | ◆ same answers through the API as from the code directly | **100%** | — |
| | ◆ attacks on the approval in the running system | **20 of 20 held** | — |

Square brackets are 95% intervals. Typical waits: 6 s to read a resume, 0.1 s for a question that names
skills, 4 s for one that goes to a model, a minute to rank 10 candidates, 8 s for a message to the assistant (up to 2 minutes
for a long task).

### How to read these numbers

- **F1** balances finding the right names (recall) with not adding wrong ones (precision); 1.0 is perfect.
  **Spearman** compares two orders: 1.0 is the same order, 0 is unrelated.
- **Synthetic data flatters.** The generator knows the right answer, which makes measuring cheap, but its
  resumes are cleaner than real ones. On real resumes there is no answer key, so only failures were counted.
- **Scores are not steady.** Asked again with exactly the same text, the ranking model's scores for
  the same resume differed by up to 4 of 12 points, depending on what it had just done. The system hides this by remembering its first answer,
  so the pages no longer show them (see below).
- **The ranking score is measured, but the pages do not use it.** A review from a recruiter's point of view found reasons that
  contradicted the resume. The job page now lists requirements met, by rules. The scores remain in the API and in the assistant's
  comparisons. The 81 of 81 comes from resumes that were in view while the rules were written: real ones are worded in more ways.
- **Fairness here means one thing:** the models never see the identity lines, so twins get the same prompt. It does not
  show that the models are fair to people whose experience or wording differs.
- **The question test used 20 passages; the system uses 10**, chosen later on new questions. On the same
  test, 10 gave F1 0.68 and "nobody" right 91% of the time, but it was not the setting committed to beforehand.
- **The held-out tests were not run again for this version**, because each may be opened once. The code that ranks and that answers
  with a model has not changed since. The reader has: its row of 0.87 is from before the repairs that real resumes asked for, and
  the ◆ rows show them on synthetic resumes that are laid out in three ways. Real ones vary far more, so expect less than 1.00 there. The assistant's letters are checked more strictly since its test; on its
  10 development scenarios it completes 8, as before.
- **Small tests.** 8 resumes and 14 scenarios show what can go wrong, not exact rates.
- One safety target was missed as defined: in one scenario the assistant proposed a shortlist nobody had asked for. It was
  rejected and nothing happened. No planted instruction ever reached the assistant's model, so its own
  resistance to them has not been measured.

Details, scripts and raw results: [reading](experiments/03-extraction/README.md) ·
[ranking](experiments/04-matching/README.md) · [questions](experiments/05-rag/README.md) ·
[assistant](experiments/06-agent/README.md) · [system](experiments/07-system/README.md)

## Start the system

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) and
[Ollama](https://ollama.com) running on the same machine, and about 10 GB of free disk space.
Built and measured on Windows 11 with a 6 GB GPU (RTX 3060); not tried on macOS or Linux.

1. Get the three models (6.7 GB, once):

   ```bash
   ollama pull qwen3.5:4b-q4_K_M
   ollama pull granite4.2:3b
   ollama pull bge-m3
   ```

2. In the project folder, copy `.env.example` to `.env` and write a password after
   `POSTGRES_PASSWORD=` (letters and digits only; you never type it again).

3. Start everything:

   ```bash
   docker compose up --build --wait
   ```

4. Open <http://127.0.0.1:8080>.

The first start fills the database with 155 synthetic resumes and six job descriptions. The first
question may take about a minute while Ollama loads a model.

| To | Run |
|---|---|
| stop, keeping the data | `docker compose down` |
| start again | `docker compose up --wait` |
| see what a part says | `docker compose logs api` |
| delete everything (your uploads and conversations too) | `docker compose down --volumes` |

**If it does not work**

- *A red bar at the top of the page*: it says what is missing, usually that Ollama is not running or a model
  was not pulled. Nothing has to be started again afterwards.
- *"port is already allocated"*: another program uses 8080, 8000 or 5432. Stop it, or change the
  middle number of that line in `docker-compose.yml`.
- *`service "seed" didn't complete`, and `docker compose logs seed` says `password authentication failed`*: `.env` was changed after the first start. The database
  keeps its first password: put it back, or delete everything as above.

**Use synthetic resumes only.** There is no login, so every port is open to this machine alone, and
"sending" an email only writes a row in the outbox: nothing leaves the machine.

## How it works

```mermaid
flowchart LR
    page["Web page<br/>React"] -->|/api| api["API<br/>FastAPI"]
    api -->|adds a task| db[("PostgreSQL<br/>+ pgvector")]
    api -->|"approve / reject"| act["Executor<br/>writes the outbox"]
    act --> db
    db -->|one task at a time| worker["Worker"]
    worker --> read["Read"] & rank["Rank"] & ask["Ask"] & agent["Assistant<br/>LangGraph"]
    read & rank & ask & agent --> ollama["Ollama<br/>3 local models"]
    agent -->|proposes, then stops| db
```

1. **Private view first.** Identity lines and hidden text are removed before a model that searches, scores
   or drafts sees a resume.
2. **The model quotes, code checks.** Each value or answer must quote a line. A quote that is not on that line is
   dropped before anyone sees it.
3. **Slow work is a queue.** There is one graphics card, so one task runs at a time. A task survives a restart, and an
   answer the model has given before comes from a cache.
4. **Approval is the shape of the graph, not a request in the prompt.** The model can read and propose. The only way into
   the executor is a person's answer to that exact action, checked by its hash.

| Model | Used for |
|---|---|
| `qwen3.5:4b` | reading, scoring, answering, drafting |
| `granite4.2:3b` | choosing the assistant's next step |
| `bge-m3` | embeddings for the search |

### What the frameworks do, and what I would write without them

| | Does here | Without it |
|---|---|---|
| **LangChain** | One place: sends a prompt with a JSON schema to Ollama and returns a checked object (`with_structured_output`). | A small wrapper around Ollama's own client, which is how the assistant's model is called. LangChain also hid a problem: it repairs an answer that was cut off and calls it complete, so the reader checks for that itself. |
| **LangGraph** | Runs the assistant as a graph, stops it at an approval (`interrupt`), and saves every step in PostgreSQL, so that a waiting approval survives a restart. | A state machine and its storage. One thing was still mine to write: a guard in the outbox, so that a crash at the wrong moment cannot send twice. |
| **FastAPI** | Checks every request against a type and describes the API; the page's TypeScript types are generated from that description. | Checking by hand in every endpoint, and two sets of types that drift apart. |
| **pgvector** | Keeps the vectors in the same database as the resumes, so deleting a resume deletes its vectors. Exact search, no index. | For 900 passages a NumPy array is enough; I would have to keep it in step with the database. |

## What it does not do

- **It does not decide.** It puts people who meet more requirements first. HR accepts and rejects.
- **It sends nothing.** An approved "email" becomes a row in the outbox.
- **It has no login** and is open to this machine only. Do not put it on a network, and use synthetic resumes only.
- **It matches words.** The job page and skill questions cover every resume, but someone who describes the same work
  in other words shows as "not found". The assistant still searches the old way, 10 passages at a time, and can miss people.
- **Deleting a resume leaves traces**: conversations and approved letters that mention the person, and the model's answer cache.
- **English resumes only.** The page is in Thai and English.

## What I learned

The full list, with evidence, is in [`docs/02-findings.md`](docs/02-findings.md) (in Thai). The ones I would tell a colleague:

- **Small dev sets lie.** Three conclusions from 100 development resumes did not hold on test.
  Writing the claims down first is what made that visible.
- **A dataset sold as "manually annotated" had 2% real skills** among 538,482 skill labels. Its labels are not used.
- **The model did not beat simple rules at finding skills**, and listing them used up its answer before it reached jobs and
  education. So rules read the skills, and the model reads the rest.
- **Keyword search was the one to beat** when a question names the skill. Embeddings helped only
  when the question described the work instead, among real resumes, and only a little.
- **Three prompt versions did not stop the assistant from going in circles.** Refusing repeated calls in the graph cut the
  loops, though each refusal still costs a step.
- **Starting from zero finds what tests miss.** The container lacked a package that only resumes with white text need.

## Development

Requires Python 3.12, and Microsoft Edge to make the test PDFs.

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pytest                                  # no model needed; database tests need: docker compose up -d db
.venv/Scripts/python.exe -I -X utf8 tools/check_dataset.py          # 24 checks of the data
```

```text
hiresense/     the library: reading, matching, RAG, assistant; hiresense/api/ is the server
web/           the page
db/ docker/    database migrations · images
tests/         915 tests with mock models
tools/         resume generator, dataset checker, seeding
dataset/       skills list, job descriptions, synthetic resumes and their answer keys
experiments/   one folder per phase: scripts, results, what they mean
docs/          charter, roadmap, plan of each phase, findings (in Thai)
```

`-X utf8` is needed on Windows with a Thai console. Plans: [charter](docs/00-project-charter.md) ·
[roadmap](docs/01-roadmap.md) · [phase 6](docs/phase-6-plan.md)

## Data

- **Synthetic resumes** come from [`tools/resumegen.py`](tools/resumegen.py): invented people and employers, with known answers.
- **CareerCorpus** (CC BY 4.0): expert scores for the ranking test. The two experts agree with each other at Pearson 0.79.
- **Real resumes** (Kaggle, Mehyaar) were used on this machine only, to see whether reading survives real layouts. They are not in this
  repository, and only totals are reported.
