# 08 — Reading order: own rules, Docling or white space

The text of a PDF has no order of its own: a resume with a sidebar can be stored row by row, across both columns. This experiment
asks whether the rules in `hiresense/pdf_text.py` should give way to [Docling](https://github.com/docling-project/docling)'s layout
model, or to an XY-cut, which looks for the empty strips on the page and needs no model.

**Result: nothing is replaced.** By the [rule written before scoring](preregistration.md), a method had to gain 0.05. Docling gained
0.024 and made older resumes worse. The XY-cut gained 0.038 with no loss anywhere, but it missed the mark too.
The experiment did find a fault in the present reader: see *Years of work*.

## Held-out resumes (`run_compare.py test`, scored once)

40 synthetic resumes, 4 of each of 10 layouts. F1; the difference to the present rules with its 95% interval (paired bootstrap).

| | own rules | Docling | XY-cut |
|---|---|---|---|
| **all facts** (the main number) | 0.962 | 0.986 | 1.000 |
| difference | | +0.024 (−0.004 to 0.055) | +0.038 (0.009 to 0.077) |
| job title + employer | 1.000 | 0.983 | 1.000 |
| job dates | 1.000 | 1.000 | 1.000 |
| degree + year | 0.928 | 0.958 | 1.000 |
| subject + school | 0.907 | 1.000 | 1.000 |
| skills | 0.979 | 0.978 | 0.981 |
| resumes with a wrong fact | 5 | 3 | 0 |
| resumes with personal data shown to the model | 0 | 0 | 0 |
| *not in the rule:* blocks of text in the right section | 82% | 84% | 96% |
| *not in the rule:* resumes with wrong years of work | 8 | 1 | 0 |

## The rule

| | Docling | XY-cut |
|---|---|---|
| 1. all facts at least 0.05 higher, interval above 0 | ✗ 0.024, interval includes 0 | ✗ 0.038 (interval above 0) |
| 2. skills not lower by more than 0.02 | ✓ | ✓ |
| 3. no more personal data shown | ✓ | ✓ |
| 4. 50 older resumes not lower by more than 0.02 | ✓ 0.996 against 1.000 | ✓ 1.000 against 1.000 |
| 5. at most 5 s more per resume | ✓ 1.2 s on the CPU | ✓ none (14 ms against 15 ms to read a file) |

## Years of work

The years of work come from the dates under the experience heading, without the model. In all 8 held-out resumes with a sidebar
stored row by row (B3, B4), the present rules put the jobs under another heading, and the count was **0 years instead of 1.8 to 11.2**. The model
still found the jobs, so the main number hardly moved. The XY-cut got all 8 right, Docling 7. On the 50 older resumes Docling lost the years of 5
that are read correctly today.

This was a secondary measure, added before the held-out set was opened but not part of the rule. It is a reason for another test, not for a switch.

## Seven real resumes

Read on this computer only; neither the files nor their text are kept here. There is no answer key, so this only compares with the present reading.

- XY-cut: six the same line by line; in the seventh, only the attached transcript, which is hidden from the models anyway, comes out differently.
- Docling: in 4 of 7 a part of the candidate's name reached the text for the models. Its order puts the first heading ("SUMMARY") before the
  name, so the name counts as summary. A gentler way of joining gave the same 4.
- Docling with the join used here also cuts some words in two at the edges of its blocks. That is a fault of the join, not of Docling.

## Method

- `make_layouts.py` makes 60 PDFs and their keys: 48 from career profiles that no scorer of the reader had used, 12 invented students.
  20 are for development, 40 were held out.
- All methods get the same characters from PDFium, so the check for hidden text works for all. Everything after the order is the same.
- Docling's layout model only, without OCR or tables (`run_docling.py`, its own environment). Its raw order scored 0.904 on the development set, below the own rules (0.943),
  because it reads dates at the right edge as a column. The join puts them back on their rows; that is the version tested.
- Regression: the 50 resumes "not looked at before" of [experiment 07](../07-system/README.md), and 203 older sample PDFs, where
  the XY-cut keeps every letter in the same section and order, except pronoun notes such as "(she/her)", which move next to the name.

## Limits

- The layouts were made by the author of the XY-cut, who had seen two of each. That favours it: 1.000 is not to be expected on real resumes.
- Clean gutters, one font, one PDF writer, English. No scans, no tables, no Thai.
- Docling was tested only as a source of reading order, not with its own text, OCR or table models.
- The 40 are used up. Another decision needs new layouts.
- The profile `P-R003` holds a stray sentence of the model that wrote it. It is the same for all methods.

## Run it

```
.venv/Scripts/python.exe experiments/08-docling/make_layouts.py
<docling env>/python experiments/08-docling/run_docling.py experiments/08-docling/pdf experiments/08-docling/output/docling.json
.venv/Scripts/python.exe -I -B -X utf8 experiments/08-docling/run_compare.py dev      # test, old; needs Ollama
```
