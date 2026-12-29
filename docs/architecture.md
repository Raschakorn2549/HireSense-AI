# Architecture

The [diagram in the README](../README.md#architecture) shows the parts. This page explains the decisions behind them.

## Design decisions

1. **Private view first.** Identity lines and hidden text are removed before a model that searches, scores or drafts sees
   a resume. Fairness then does not depend on how a model behaves: twins that differ only in identity give the same prompt.
2. **The model quotes, code checks.** Each value or answer must quote a line. A quote that is not on that line is dropped before
   anyone sees it.
3. **Rules where rules are better.** On this data the model did not beat a dictionary at finding skills, and listing them used up its answer
   before it reached jobs and education. So rules read the skills, and the model reads the rest. The requirements check and the
   search by skill are rules too: they cover every resume and take about 0.1 s.
4. **Slow work is a queue.** There is one graphics card, so one task runs at a time. Tasks are kept in PostgreSQL and survive a
   restart. An answer the model has given before comes from a cache.
5. **Approval is the shape of the graph, not a request in the prompt.** The model can read and propose. The only way into the
   executor is a person's answer to that exact action, checked by its hash. A guard in the outbox keeps a crash at the wrong
   moment from sending twice.

## How a resume is read

```mermaid
flowchart LR
    pdf["PDF"] --> text["Lines and sections<br/>PDFium + rules"]
    text --> hide["Hide identity lines<br/>and invisible text"]
    hide --> llm["Jobs and education<br/>qwen3.5:4b"]
    hide --> tax["Skills<br/>taxonomy of 118"]
    llm --> check["Check every quote,<br/>repair known mistakes"]
    check & tax --> out["Profile, with a line<br/>for each value"]
```

A PDF stores where letters stand, not what is a column or a heading, so most mistakes on real resumes start in the first step.

## Models

| Model | Used for |
|---|---|
| `qwen3.5:4b` | reading, scoring, answering, drafting |
| `granite4.2:3b` | choosing the assistant's next step |
| `bge-m3` | embeddings for the search |

All three run in [Ollama](https://ollama.com) on a 6 GB graphics card.

## What the frameworks do, and what replacing them would take

| | Does here | Without it |
|---|---|---|
| **LangChain** | One place: sends a prompt with a JSON schema to Ollama and returns a checked object (`with_structured_output`). | A small wrapper around Ollama's own client, which is how the assistant's model is called. LangChain also hid a problem: it repairs an answer that was cut off and calls it complete, so the reader checks for that itself. |
| **LangGraph** | Runs the assistant as a graph, stops it at an approval (`interrupt`), and saves every step in PostgreSQL, so that a waiting approval survives a restart. | A state machine and its storage. |
| **FastAPI** | Checks every request against a type and describes the API; the page's TypeScript types are generated from that description. | Checking by hand in every endpoint, and two sets of types that drift apart. |
| **pgvector** | Keeps the vectors in the same database as the resumes, so deleting a resume deletes its vectors. Exact search, no index. | For 900 passages a NumPy array is enough, but it would have to be kept in step with the database. |

## Known limits

- **Two columns stored row by row are mixed.** The jobs can then land under another heading, and the years of experience, which come from
  the dates in that section, show as 0. [Experiment 08](../experiments/08-docling/README.md) compares two ways to fix this.
- **No login.** Every port is bound to `127.0.0.1`. Do not put it on a network.
- **Deleting a resume leaves traces**: conversations and approved letters that mention the person, and the model's answer cache.
- **The assistant searches 10 passages at a time** and can miss people. The job page and the search by skill cover every resume.
- **The checks on a letter compare** quotes, numbers, skills, names and words of rank such as "advanced". Other overstatements can
  still pass, which is what the approval is for.
