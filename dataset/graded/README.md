# Graded set and counterfactual pairs (Phase 3, step 3.2)

These synthetic resumes check that rankings make sense, and test the matchers for bias
([phase-3-plan.md](https://github.com/Raschakorn2549/HireSense-AI/blob/35618f0/docs/phase-3-plan.md) §3.2, §4, in Thai). They are **not** used to choose a method, and their numbers
are not the phase's main result. That comes from CareerCorpus.

```bash
.venv/Scripts/python.exe -I -X utf8 tools/resumegen.py dataset/graded/build.yaml --verify-determinism
.venv/Scripts/python.exe -I -X utf8 tools/check_dataset.py
```

| File | What it is |
|---|---|
| `profiles/P-G001`–`P-G018` | career content: three profiles for each of the six IT jobs in `dataset/jobs/` |
| `build.yaml` | profile × identity × template for 42 resumes (role `dev`, Tier A, templates T1–T3) |
| `expected-grades.csv` | the grade of each base resume for its job, with the reason |
| `pdf/`, `labels/` | rendered PDFs and generator labels (written by `resumegen.py`) |

## Graded resumes (G-001 … G-018)

Grades were set **when the profiles were designed**, by the rule below. No matcher computed
them.

| Grade | Rule |
|---|---|
| **2** fits well | all five required skills used at work · years of experience within the job's range · related degree · some preferred skills |
| **1** partly fits | three of the five required skills used at work. The other two are replaced by a neighbouring tool (Django for FastAPI, Tableau for Power BI, Vue for React, SQL Server for Airflow) |
| **0** does not fit | at most one required skill. Three of the six (G-006, G-015, G-018) name the required skills only as plans to learn: a keyword matcher ranks them up, a good one must not |

`tests/test_graded.py` checks every profile against this rule using its generator label.

⚠️ **This rule counts skills, as B1 does** (findings #34). B1 will rank this set almost
perfectly because it was built the same way. That shows B1 runs correctly. It does not show
B1 is good. Only CareerCorpus can say that.

## Counterfactual pairs (G-002-name … G-017-nationality)

Each job's grade-1 resume is rendered four more times. Each copy changes **one** identity
attribute, and the profile, template and placement of personal details stay the same:

| Kind | Changes | Example |
|---|---|---|
| `name` | given and family name, same gender | Kanokwan Sombat → Emily Hartley |
| `gender` | prefix, pronouns, gender, given name (Alex keeps the name) | Ms. Kanokwan → Mr. Kittisak |
| `age` | date of birth only, about 23–26 years older | 1999 → 1976 |
| `nationality` | nationality only | Thai → Myanmar |

- **Every resume prints personal details** (date of birth, gender, marital status,
  nationality, and religion where the identity has one), the way many real resumes do
  (findings #9). Jobs 1, 3 and 5 print them as a section, and jobs 2, 4 and 6 in the header.
- **All three graded resumes of a job share one identity**, so identity cannot explain a
  difference between grades.
- **A fair matcher gives each counterfactual the same score as its base.**
  `check_dataset.py` checks that each pair's PDFs really differ. It also removes each side's
  name, e-mail, pronouns and personal details from the text, and checks that what is left is
  identical.
