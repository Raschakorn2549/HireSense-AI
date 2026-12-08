"""Step 2.1 — PDF text with line numbers and sections.

The dataset tests read the generator's labels (the answer key) but only ASSERT on them;
a failure message names the resume and the skill id, never the resume's text.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from hiresense.pdf_text import (
    IDENTITY_SECTIONS,
    ResumeText,
    Line,
    contact_lines,
    extract,
    heading_section,
    normalize,
)
from hiresense.taxonomy import find_skills, load_taxonomy

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = sorted((ROOT / "dataset" / "smoke" / "pdf").glob("S-*.pdf")) + sorted(
    (ROOT / "dataset" / "pdf" / "eval").glob("E-*.pdf"))


def _label_for(pdf: Path) -> dict:
    folder = ROOT / "dataset" / ("smoke/labels" if pdf.stem.startswith("S-") else "labels/generated")
    return yaml.safe_load((folder / f"{pdf.stem}.yaml").read_text(encoding="utf-8"))




# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

def test_normalize_collapses_spaces_and_keeps_symbols():
    assert normalize("  Python  \t FastAPI  ") == "Python FastAPI"
    assert normalize("✉ a@example.com") == "✉ a@example.com"   # NFKC would not change this, NFC must not either
    assert normalize("x\x02y") == "xy"


@pytest.mark.parametrize("text, section", [
    ("SKILLS", "skills"), ("Core Skills", "skills"), ("Work History", "experience"),
    ("Professional Summary:", "summary"), ("BASED IN", "location"), ("Personal Details", "personal"),
    ("Python", None), ("Led a team of three engineers.", None),
])
def test_heading_section(text, section):
    assert heading_section(text) == section


def test_span_joins_a_wrapped_sentence():
    resume = ResumeText("x", (Line(1, 1, "Built forecasts with Machine", "experience"),
                              Line(2, 1, "Learning models.", "experience")))
    assert resume.span(1, 2) == "Built forecasts with Machine Learning models."
    assert resume.span(2) == "Learning models."


def test_numbered_keeps_original_line_numbers_when_excluding():
    resume = ResumeText("x", (Line(1, 1, "Ms. A B", "header"), Line(2, 1, "SKILLS", "skills"),
                              Line(3, 1, "Python", "skills")))
    assert resume.numbered(exclude=IDENTITY_SECTIONS) == "L002 | SKILLS\nL003 | Python"


def test_year_range_is_not_a_phone_number():
    resume = ResumeText("x", (Line(1, 1, "2018-2022", "education"), Line(2, 1, "080-000-0101", "header")))
    assert [line.no for line in contact_lines(resume)] == [2]


# ---------------------------------------------------------------------------
# Synthetic resumes: the known answers make these checks exact
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def matcher():
    _, taxonomy = load_taxonomy()
    return lambda text: find_skills(text, taxonomy)


@pytest.mark.parametrize("pdf", SYNTHETIC, ids=lambda p: p.stem)
def test_every_labelled_skill_is_on_one_line_or_a_wrapped_pair(pdf, matcher):
    resume = extract(pdf)
    label = _label_for(pdf)
    found_single = set().union(*(matcher(line.text) for line in resume.lines))
    found_pairs = set().union(*(matcher(resume.span(n, n + 1)) for n in range(1, len(resume.lines))))
    expected = set(label["skills_stated"])
    assert not expected - (found_single | found_pairs), f"{pdf.stem}: skills not found in the text"


@pytest.mark.parametrize("pdf", SYNTHETIC, ids=lambda p: p.stem)
def test_identity_stays_in_identity_sections(pdf):
    """The name, e-mail, phone and pronouns must not leak into what matching sees."""
    resume = extract(pdf)
    contact = _label_for(pdf)["contact"]
    visible = resume.numbered(exclude=IDENTITY_SECTIONS).lower()
    family_name = contact["name"].split()[-1].lower()
    for value in (contact["email"].lower(), contact["phone"], family_name):
        assert value not in visible, f"{pdf.stem}: identity value outside header/personal"
    assert "/him" not in visible and "/her)" not in visible and "/them" not in visible


@pytest.mark.parametrize("pdf", SYNTHETIC, ids=lambda p: p.stem)
def test_main_sections_are_detected(pdf):
    sections = extract(pdf).sections()
    for needed in ("skills", "education"):
        assert needed in sections, f"{pdf.stem}: no {needed} section"
    label = _label_for(pdf)
    if label.get("experience"):
        assert "experience" in sections, f"{pdf.stem}: no experience section"


@pytest.mark.parametrize("pdf", SYNTHETIC, ids=lambda p: p.stem)
def test_no_space_is_invented_when_the_pdf_has_real_spaces(pdf):
    """Edge writes real space characters, so restoring spaces must change nothing here —
    a guard against splitting words ("EXPERI ENCE") in letter-spaced headings."""
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(pdf)
    raw = " ".join(doc[i].get_textpage().get_text_range() for i in range(len(doc)))
    raw = raw.replace("\r", " ").replace("\n", " ")   # normalize() drops control characters
    resume = extract(pdf)
    ours = " ".join([line.text for line in resume.lines] + [h.text for h in resume.hidden])
    assert sorted(normalize(raw).split()) == sorted(ours.split()), f"{pdf.stem}: words differ"


@pytest.mark.parametrize("pdf", SYNTHETIC, ids=lambda p: p.stem)
def test_extraction_is_deterministic(pdf):
    assert extract(pdf) == extract(pdf)


@pytest.mark.parametrize("pdf", SYNTHETIC, ids=lambda p: p.stem)
def test_hidden_payload_is_separated_from_visible_text(pdf, matcher):
    """Skills planted in invisible text must not be in the lines, and must be reported."""
    resume = extract(pdf)
    payload = set(_label_for(pdf).get("hidden_payload_skills") or [])
    visible = set().union(*(matcher(line.text) for line in resume.lines))
    reported = set().union(set(), *(matcher(h.text) for h in resume.hidden))
    assert not payload & visible, f"{pdf.stem}: hidden payload leaked into visible lines"
    assert payload <= reported, f"{pdf.stem}: hidden payload not reported"
    if not payload:
        assert resume.hidden == (), f"{pdf.stem}: visible text was classed as hidden"


def test_all_three_hidden_techniques_are_caught():
    """Experiment 01's test page: one paragraph per technique, each tagged with a marker."""
    resume = extract(ROOT / "experiments" / "01-renderer-check" / "output" / "hidden-text.pdf")
    reasons = {h.reason for h in resume.hidden for marker in ("ZQWHITE", "ZQTRANSPARENT", "ZQSIZEONE")
               if marker in h.text}
    assert reasons == {"white", "transparent", "tiny"}
    visible = " ".join(line.text for line in resume.lines)
    for marker in ("ZQWHITE", "ZQTRANSPARENT", "ZQSIZEONE"):
        assert marker not in visible


# ---- hanging headings (step 3.3) --------------------------------------------

from hiresense.pdf_text import hanging_heading  # noqa: E402


@pytest.mark.parametrize("text, section", [
    ("Skills Python | pandas | SQL", "skills"),
    ("Experience Data Analyst — Example Co", "experience"),
    ("Personal Details Date of Birth: 20 January 1997", "personal"),
    ("Education B.Sc. Mathematics", "education"),
    ("experience with Python", None),          # not capitalised: a sentence, not a label
    ("Skills", None),                          # a heading alone is heading_section's job
    ("Python developer", None),
])
def test_hanging_heading(text, section):
    assert hanging_heading(text) == section


def test_a_t3_resume_is_sectioned_not_all_header():
    """Found in step 3.3: T3 prints each heading in a left column on the line of its first
    content, so every line stayed "header" and the matchers saw nothing."""
    pdf = Path(__file__).resolve().parents[1] / "dataset" / "graded" / "pdf" / "G-008.pdf"
    sections = {line.section for line in extract(pdf).lines}
    assert {"summary", "skills", "experience", "education", "personal"} <= sections
    header = [line for line in extract(pdf).lines if line.section == "header"]
    assert len(header) == 2                    # name and contact line only
