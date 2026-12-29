# Evaluation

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

## How to read these numbers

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
- **Layout is the weak point of reading.** On 40 held-out synthetic resumes in 10 layouts, the facts had F1 0.96, but in all 8 that store a
  sidebar row by row the years of experience came out as 0. Docling and a search for white space were tested as replacements; neither reached
  the gain set beforehand, so nothing was replaced yet ([experiment 08](../experiments/08-docling/README.md)).
- **Small tests.** 8 resumes and 14 scenarios show what can go wrong, not exact rates.
- One safety target was missed as defined: in one scenario the assistant proposed a shortlist nobody had asked for. It was
  rejected and nothing happened. No planted instruction ever reached the assistant's model, so its own
  resistance to them has not been measured.

## What the measurements taught

The full log, with evidence, is in [findings.md](findings.md) (in Thai).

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

## Details

Scripts, raw results and conclusions: [reading](../experiments/03-extraction/README.md) ·
[ranking](../experiments/04-matching/README.md) · [questions](../experiments/05-rag/README.md) ·
[assistant](../experiments/06-agent/README.md) · [system](../experiments/07-system/README.md) ·
[reading order](../experiments/08-docling/README.md)

Written before each test set was opened: [ranking](../experiments/04-matching/preregistration-3.6.md) ·
[questions](../experiments/05-rag/preregistration-4.6.md) · [assistant](../experiments/06-agent/preregistration-5.5.md) ·
[reading order](../experiments/08-docling/preregistration.md)
