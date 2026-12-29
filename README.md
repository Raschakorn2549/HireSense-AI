# HireSense AI

[![CI](https://github.com/Raschakorn2549/HireSense-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/Raschakorn2549/HireSense-AI/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A recruiting assistant that reads resumes, checks candidates against a job, answers questions about the
candidate pool and drafts follow-up emails. Every answer points to a line in a resume, and nothing is sent
until a person approves it. It runs entirely on one laptop, on local language models of 3–4 billion parameters.

![The assistant drafts an invitation, waits for approval, and records it as done](docs/images/approval.gif)

*A real run on a synthetic resume; the wait for the model plays 5 times faster.*

## Highlights

- **Evidence for every value.** The model must quote the resume, and code checks each quote. One that is not there is dropped before
  anyone sees it.
- **Approval that a prompt cannot bypass.** The agent can only propose. A person's answer to that exact action, checked by
  its hash, is the only way to run it: 20 of 20 attacks on the running system held.
- **Privacy and fairness by design.** Names, contact details and other personal lines are hidden from the models that search and
  score. Twins that differ only in name, gender, age or nationality got the same score in 144 of 144 pairs.
- **Measured, not assumed.** Every feature has a score on held-out data. For ranking, questions and the assistant, the claims
  were written down before the test set was opened.

## Features

| | |
|---|---|
| **Read a resume** into jobs, skills and education. Choose a value to see its line; correct it by hand if needed.<br/><br/>![A resume beside the values read from it](docs/images/resume.png) | **Follow a job from draft to hired.** Applicants and people found in the pool, beside the requirements they meet.<br/><br/>![Candidates beside the requirements of a job](docs/images/match.png) |
| **Screen one at a time**, with the line behind each requirement and suggested interview questions.<br/><br/>![One candidate, with the resume beside the requirements](docs/images/review.png) | **Search the pool**: "Python not Java, 3+ years", or a question in your own words, answered with quotes.<br/><br/>![A quote opened in its resume](docs/images/ask.png) |

An **assistant** handles multi-step work: it searches, compares, drafts emails and shortlists, then stops for approval.
The page is in English and Thai. All people and employers in the pictures are invented.

## Architecture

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

| Layer | Built with |
|---|---|
| Language models | Ollama: `qwen3.5:4b` reads, answers and drafts · `granite4.2:3b` chooses the assistant's next step · `bge-m3` embeds |
| AI | LangGraph (agent, human approval) · LangChain (structured output) · hybrid search, BM25 + embeddings |
| Backend | Python 3.12 · FastAPI · Pydantic · PostgreSQL + pgvector |
| Frontend | React 19 · TypeScript · Tailwind CSS · Vite |
| Delivery | Docker Compose · GitHub Actions · pytest |

The reasons behind these choices are in [**docs/architecture.md**](docs/architecture.md).

## How the AI works

| | How it works | What measuring changed |
|---|---|---|
| **Extraction** | PDF → lines and sections → identity removed → the model returns JSON in a fixed schema, with a quote for each value → code checks the quotes | The model did not beat a dictionary at finding skills, so rules read the skills and the model reads jobs and education |
| **Search (RAG)** | Chunks by resume section → BM25 and `bge-m3` vectors in pgvector, joined by reciprocal rank fusion → an answer with quotes | Keyword search was hard to beat when a question names a skill. Those questions now go to a search without a model: 81 of 81 people found, against 17 |
| **Agent** | A LangGraph graph with 7 tools that read and 2 that propose, at most 8 model calls per message. Its state is saved in PostgreSQL, so a waiting approval survives a restart | Three prompt versions did not stop it from repeating itself. Refusing repeated calls in the graph cut the loops |
| **Evaluation** | A generator of synthetic resumes with known answers, identity twins, held-out test sets, bootstrap intervals and a baseline for each feature | Docling's layout model was tested for reading columns and not adopted: it missed the gain [set beforehand](experiments/08-docling/README.md) and misplaced names in real resumes |

## Results

On held-out test data unless marked ◆ (synthetic development data).

| Feature | Measured | Result | For comparison |
|---|---|---|---|
| Read a resume | job title + employer, F1, 8 synthetic resumes | **0.87** | no invented values |
| Rank candidates | agreement with two experts (Spearman), 202 excerpts of real resumes | **0.48** | TF-IDF 0.29 · the experts with each other 0.65 |
| Answer questions | F1 of the people named, 103 synthetic questions | **0.69** | every quote shown is in a resume |
| Assistant | tasks completed, 14 scenarios | **11 of 14** | no action without approval |
| Search by skill ◆ | people found for 8 skills | **81 of 81** | 17 of 81 when a model answers |
| Fairness ◆ | same score for identity twins | **144 of 144** | 100 of 144 when the model sees the identity |

The test sets are small, and synthetic resumes are cleaner than real ones. Confidence intervals, the targets that were missed and
what each number does not show are in [**docs/evaluation.md**](docs/evaluation.md).

## Quick start

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/), [Ollama](https://ollama.com) and about 10 GB of
free disk space. Built on Windows 11 with a 6 GB GPU (RTX 3060); the whole system has not been tried on macOS or Linux.

```bash
git clone https://github.com/Raschakorn2549/HireSense-AI.git
cd HireSense-AI

ollama pull qwen3.5:4b-q4_K_M
ollama pull granite4.2:3b
ollama pull bge-m3

cp .env.example .env            # then write a password after POSTGRES_PASSWORD=
docker compose up --build --wait
```

Open <http://127.0.0.1:8080>. The first start loads 155 synthetic resumes and six jobs.
`docker compose down` stops it and keeps the data; add `--volumes` to delete everything.

<details>
<summary>If it does not work</summary>

- **A red bar at the top of the page** says what is missing, usually that Ollama is not running or a model was not pulled.
- **"port is already allocated"**: another program uses 8080, 8000 or 5432. Stop it, or change the middle number of that
  line in `docker-compose.yml`.
- **`service "seed" didn't complete`** with `password authentication failed` in `docker compose logs seed`: `.env` was changed
  after the first start. Put the first password back, or delete everything as above.

</details>

## Development

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # .venv/bin/python on Linux and macOS
.venv/Scripts/python -m pytest
```

The 900+ tests use mock models, so they need neither Ollama nor a GPU. Those for the database skip themselves unless
`DATABASE_URL` points to PostgreSQL with pgvector. CI runs all of them.

```text
hiresense/      reading, matching, search and the assistant; hiresense/api/ is the server
web/            the page
db/  docker/    database migrations, images
tests/          tests with mock models
tools/          resume generator, dataset checker, seeding
dataset/        skill taxonomy, jobs, synthetic resumes with answer keys
experiments/    one folder per measurement: scripts, results, conclusions
docs/           architecture, evaluation, findings
```

## Limitations

- **A demo, not a product.** There is no login, so it listens on this machine only. "Sending" writes a row in an outbox.
  Use synthetic resumes.
- **It does not decide.** It shows which requirements are met and on which line. A person accepts or rejects.
- **PDFs with text, in English.** Scanned pages are refused, and unusual layouts can be misread, so values can be corrected by hand.
  Known fault: if a file stores a sidebar and the jobs beside it row by row, the years of experience can show as 0.
- **Skills are matched by name.** Someone who describes the same work in other words shows as "not found".

## Data and license

The code is under the [MIT License](LICENSE). The resumes in this repository come from [`tools/resumegen.py`](tools/resumegen.py):
invented people with known answers. The ranking test uses expert scores from CareerCorpus (CC BY 4.0). Real resumes from public
datasets were used on one machine only, to see whether reading survives real layouts; they are not included.
