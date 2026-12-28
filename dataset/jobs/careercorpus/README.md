# Job descriptions for CareerCorpus (Phase 3)

CareerCorpus scores each resume for a domain and level, but it ships no job description
([phase-3-plan.md](https://github.com/Raschakorn2549/HireSense-AI/blob/35618f0/docs/phase-3-plan.md) §2, in Thai). Every text matcher needs one, so these were written for it.

- **One description per domain.** The file names are the domain ids in `hiresense/careercorpus.py`.
  Each file ends with a `## Levels` section of three lines (`- entry:`, `- mid:`, `- senior:`).
  `careercorpus.job_text(domain, level)` gives a matcher the body plus the resume's own level line.
- **Written on 2026-12-08 before any score or resume text was seen.** They come from general
  knowledge of each job. While writing them, only these were looked at: the column names,
  the domain and level counts, and the score range (0.01–0.99).
- **Locked.** These files were committed before any commit with a Spearman number. Do not edit
  them to raise a score (§5 of the same plan). A fix to a real mistake, such as a typo or a
  wrong level line, goes in the plan's decision log with its date and the reason.

Assumptions a reader should know:
- **Apparel** is written as an *Apparel Merchandiser*. The domain covers designers, buyers,
  production and store staff as well, so one role cannot fit them all.
- **Banking** is a *Relationship Banker* in retail and small-business banking.
- **Finance** is a *Financial Analyst* (FP&A).
- **Research Assistant** has level lines for mid and senior, but every resume in this domain
  is entry level.
