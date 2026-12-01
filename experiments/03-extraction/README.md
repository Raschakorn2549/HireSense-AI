# Experiment 03 — reading resumes (Phase 2)

Plan: [`docs/phase-2-plan.md`](../../docs/phase-2-plan.md). This folder collects the measurements
for each step. Only aggregate numbers are kept here; Kaggle resumes are real people and stay in
the git-ignored `dataset/raw/`.

## Step 2.1 — PDF to numbered lines (`hiresense/pdf_text.py`)

```bash
.venv/Scripts/python.exe -I -X utf8 -m pytest                                   # 97 tests, synthetic resumes
.venv/Scripts/python.exe -I -X utf8 experiments/03-extraction/kaggle_robustness.py   # -> output/kaggle-robustness.json
```

### Synthetic resumes (14, templates T1–T5)

| Check | Result |
|---|---|
| Labelled skills found on a single line | 102 / 102 (none split by a line wrap) |
| Name, e-mail, phone, pronouns outside header/personal sections | 0 (T2 prints pronouns after Experience — caught by a pattern rule) |
| Hidden-text payload kept out of the lines and reported | E-004 (white) ✓ · experiment 01 page: white, transparent, tiny ✓ |
| Words changed by space restoration (Edge writes real spaces) | 0 |

### Kaggle (2,484 real PDFs)

| | Before space restoration | After |
|---|---|---|
| Glued words per 1,000 (100-file sample; pdfplumber = 1.5) | 42.6 | **1.8** |
| Words found vs pdfplumber (same sample) | −25% | −1% |
| Resumes with summary + skills + experience + education | 53.4% | **86.4%** |
| Experience section found | 83.3% | 99.0% |

Unchanged by the fix: 0 files failed to open · 1 file has no text layer (likely a scan; OCR is out
of scope) · ~0.07 s per file · white-on-light text in 3 files (20 characters in total).

### What we learned

1. **PDFium drops spaces that are only gaps.** These PDFs position words without a space
   character. A gap test on the loose (advance-width) box, relative to the line's typical letter
   gap, restores them. A fixed threshold on font size failed twice: PDFium's reported size is
   unscaled (19 for ~10 pt text), and tight glyph boxes made "EXPERIENCE" into "EXPERI ENCE".
2. **PDFium tells all three hidden-text techniques apart**: transparent has fill alpha 0
   (pdfplumber reports it as black — docs/02-findings.md #4), tiny has size 1, white has
   RGB 255. White is only hidden on a light background, so the page is rendered and the pixels
   around the character are sampled — template T2 prints the name in white on a dark band.
3. Tests that pass on the first run were checked by breaking the code on purpose: removing the
   pronoun rule fails 3 identity tests; a zero space threshold fails all 14 spacing tests.
