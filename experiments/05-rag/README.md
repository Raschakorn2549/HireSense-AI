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
