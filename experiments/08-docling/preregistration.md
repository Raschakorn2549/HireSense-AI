# Experiment 08 — decision rule, written before the held-out resumes were scored

Written 2026-12-29, after looking at the 20 development resumes and before running `run_compare.py test` or `old`.

**Question.** Should the reading order of a page come from (1) the rules in `hiresense/pdf_text.py` as they are, (2) Docling's layout
model, or (3) an XY-cut on the white space?

**Fixed.** The three methods as they stand in this folder; 40 held-out resumes, 4 of each of 10 layouts; everything after the
reading order (sections, model, prompt, repairs, scorer) is the same.

**Main number.** F1 over all facts: job title + employer, job dates, degree + year, subject + school.

**A method replaces the present rules only if all of these hold:**

1. main number at least 0.05 higher on the 40, and the 95% interval of the paired difference is above 0;
2. F1 of the skills not lower by more than 0.02;
3. personal data shown to the models in no more resumes than now;
4. on the 50 older synthetic resumes, main number not lower by more than 0.02;
5. at most 5 s more per resume (median).

If both pass, the one with the higher main number is chosen; within 0.02 of each other, the one with fewer dependencies.
If neither passes, nothing changes.

**Also reported, not part of the rule:** blocks of text in the right section; resumes whose years of work are more than half a year off.

**Known in advance.** I made the layouts and wrote the XY-cut after seeing 2 of each, so this favours (1) and (3) over Docling. The
layouts have clean gutters and one font. A win here says that a method handles these ways of storing text, not that it reads any real resume.
