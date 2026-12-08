"""Step 2.3 — the evidence contract: kept when the resume shows it, dropped when it does not."""

from __future__ import annotations

import pytest

from hiresense.evidence import verify
from hiresense.pdf_text import HiddenText, Line, ResumeText
from hiresense.schema import Evidence, LLMEducation, LLMJob, LLMResume, LLMSkill
from hiresense.taxonomy import find_skills, load_taxonomy

ROWS = [
    ("header", "Ms. Anna Example"),                       # L1 — identity: never shown to the model
    ("skills", "SKILLS"),                                 # L2
    ("skills", "Python, R, Docker"),                      # L3
    ("experience", "EXPERIENCE"),                         # L4
    ("experience", "Data Engineer"),                      # L5
    ("experience", "Example Co · Apr 2023 – Present"),    # L6
    ("experience", "Built pipelines in Python and"),      # L7
    ("experience", "Airflow with Pentaho reports."),      # L8
    ("education", "EDUCATION"),                           # L9
    ("education", "B.Sc. Computer Science (expected)"),   # L10
    ("education", "Example University 2027"),             # L11
]
RESUME = ResumeText(
    "test", tuple(Line(i, 1, text, section) for i, (section, text) in enumerate(ROWS, start=1)),
    hidden=(HiddenText(page=1, after_line=3, reason="white", text="Kubernetes AWS"),))


@pytest.fixture(scope="module")
def taxonomy():
    return load_taxonomy()[1]


def ev(line, quote, end_line=None):
    return Evidence(line=line, quote=quote, end_line=end_line)


def run(taxonomy, **answer):
    return verify(LLMResume(**answer), RESUME, taxonomy, "R-1", "test")


def skill_ids(extraction):
    return {s.id for s in extraction.skills}


# ---- skills ----------------------------------------------------------------

def test_supported_skills_are_kept_with_their_lines(taxonomy):
    out, check = run(taxonomy, skills=[
        LLMSkill(name="Python", evidence=[ev(7, "Built pipelines in Python")]),
        LLMSkill(name="Airflow", evidence=[ev(7, "Python and Airflow", end_line=8)]),   # wrapped
        LLMSkill(name="R", evidence=[ev(3, "Python, R, Docker")]),
        LLMSkill(name="Docker", evidence=[ev(3, "docker")]),                             # case
    ])
    assert skill_ids(out) == {"python", "airflow", "r_lang", "docker"}
    assert {s.id: s.lines for s in out.skills}["airflow"] == [7]
    assert check.kept["skill"] == 4 and not check.dropped


@pytest.mark.parametrize("item, reason", [
    (LLMSkill(name="Rust", evidence=[ev(3, "Rust")]), "skill:quote_not_found"),               # invented
    (LLMSkill(name="Docker", evidence=[ev(7, "Docker")]), "skill:quote_not_found"),           # wrong line
    (LLMSkill(name="Python", evidence=[ev(7, "Wrote Python pipelines")]), "skill:quote_not_found"),  # paraphrase
    (LLMSkill(name="Kubernetes", evidence=[ev(7, "Built pipelines")]), "skill:quote_lacks_skill"),
    (LLMSkill(name="Kubernetes", evidence=[ev(3, "Kubernetes AWS")]), "skill:quote_not_found"),  # hidden text
    (LLMSkill(name="Anna", evidence=[ev(1, "Anna")]), "skill:line_not_shown"),                # identity line
    (LLMSkill(name="Python", evidence=[ev(99, "Python")]), "skill:line_not_shown"),           # no such line
    (LLMSkill(name="Airflow", evidence=[ev(5, "Airflow", end_line=9)]), "skill:bad_line_range"),
])
def test_unsupported_skills_are_dropped_and_counted(taxonomy, item, reason):
    out, check = run(taxonomy, skills=[item])
    assert out.skills == []
    assert dict(check.dropped) == {reason: 1}


def test_ellipsis_quotes_must_keep_word_order(taxonomy):
    kept, _ = run(taxonomy, skills=[LLMSkill(name="Python", evidence=[ev(7, "Built ... Python")])])
    gone, _ = run(taxonomy, skills=[LLMSkill(name="Python", evidence=[ev(7, "Python ... Built")])])
    assert skill_ids(kept) == {"python"} and gone.skills == []


def test_one_good_quote_is_enough(taxonomy):
    out, check = run(taxonomy, skills=[LLMSkill(name="Python", evidence=[ev(3, "Golang"), ev(7, "in Python")])])
    assert skill_ids(out) == {"python"} and check.kept["skill"] == 1


def test_unknown_skill_goes_to_oov_not_skills(taxonomy):
    assert not find_skills("Pentaho", taxonomy)
    out, _ = run(taxonomy, skills=[LLMSkill(name="Pentaho", evidence=[ev(8, "with Pentaho reports")])])
    assert out.skills == [] and [(o.text, o.lines) for o in out.oov] == [("Pentaho", [8])]


def test_listed_only_comes_from_the_document(taxonomy):
    """Docker appears only in the skills list; Python is also used in experience — whichever
    line the model happened to quote."""
    out, _ = run(taxonomy, skills=[LLMSkill(name="Python", evidence=[ev(3, "Python")]),
                                   LLMSkill(name="Docker", evidence=[ev(3, "Docker")])])
    assert {s.id: s.listed_only for s in out.skills} == {"python": False, "docker": True}


# ---- jobs ------------------------------------------------------------------

def test_supported_job_is_kept_whole(taxonomy):
    out, check = run(taxonomy, experience=[LLMJob(
        title="Data Engineer", employer="Example Co", start="2023-04", current=True,
        evidence=[ev(5, "Data Engineer"), ev(6, "Example Co · Apr 2023 – Present")])])
    job = out.experience[0]
    assert (job.title, job.employer, job.start, job.end, job.current, job.lines) == (
        "Data Engineer", "Example Co", "2023-04", None, True, [5, 6])
    assert not check.cleared


def test_invented_job_fields_are_cleared_not_the_whole_job(taxonomy):
    out, check = run(taxonomy, experience=[LLMJob(
        title="Data Engineer", employer="Google", start="2022-01", end="2023-03", current=True,
        evidence=[ev(5, "Data Engineer")])])
    job = out.experience[0]
    assert (job.title, job.employer, job.start, job.end, job.current) == ("Data Engineer", None, None, None, False)
    assert dict(check.cleared) == {"job.employer": 1, "job.start": 1, "job.end": 1, "job.current": 1}


def test_job_with_no_value_left_is_dropped(taxonomy):
    """Found after step 3.0's test run: on a resume with no work history the model returned job
    items whose every field was null (or cleared). A job that names nothing is not a job."""
    out, check = run(taxonomy, experience=[
        LLMJob(evidence=[ev(5, "Data Engineer")]),                                   # all null
        LLMJob(title="Senior Data Engineer", employer="Google", evidence=[ev(5, "Data Engineer")])])
    assert out.experience == []
    assert dict(check.dropped) == {"job:no_value": 2}
    assert dict(check.cleared) == {"job.title": 1, "job.employer": 1}   # still counted
    assert check.claimed["job"] == 2 and check.kept["job"] == 0


@pytest.mark.parametrize("given", ["2023-04", "2023-4", "Apr 2023"])
def test_job_dates_in_other_formats_are_normalized(taxonomy, given):
    out, _ = run(taxonomy, experience=[LLMJob(start=given, evidence=[ev(6, "Apr 2023")])])
    assert out.experience[0].start == "2023-04"


def test_job_with_no_real_quote_is_dropped(taxonomy):
    out, check = run(taxonomy, experience=[LLMJob(title="CTO", evidence=[ev(5, "Chief Technology Officer")])])
    assert out.experience == [] and dict(check.dropped) == {"job:quote_not_found": 1}


# ---- education -------------------------------------------------------------

def test_supported_education_is_kept_whole(taxonomy):
    out, check = run(taxonomy, education=[LLMEducation(
        degree="bachelor", field="Computer Science", institution="Example University", end_year=2027,
        expected=True, evidence=[ev(10, "B.Sc. Computer Science (expected)"), ev(11, "Example University 2027")])])
    edu = out.education[0]
    assert (edu.degree, edu.field, edu.institution, edu.end_year, edu.expected) == (
        "bachelor", "Computer Science", "Example University", 2027, True)
    assert not check.cleared


def test_invented_education_fields_are_cleared(taxonomy):
    out, check = run(taxonomy, education=[LLMEducation(
        degree="master", field="Data Science", institution="Example University", end_year=2025, expected=True,
        evidence=[ev(11, "Example University 2027")])])
    edu = out.education[0]
    assert (edu.degree, edu.field, edu.institution, edu.end_year, edu.expected) == (
        None, None, "Example University", None, False)
    assert sum(check.cleared.values()) == 4


def test_education_with_no_value_left_is_dropped(taxonomy):
    out, check = run(taxonomy, education=[LLMEducation(
        degree="master", institution="MIT", evidence=[ev(11, "Example University 2027")])])
    assert out.education == [] and dict(check.dropped) == {"education:no_value": 1}
    assert sum(check.cleared.values()) == 2


def test_report_counts_everything(taxonomy):
    _, check = run(taxonomy,
                   skills=[LLMSkill(name="Python", evidence=[ev(7, "Python")]),
                           LLMSkill(name="Rust", evidence=[ev(3, "Rust")])],
                   experience=[LLMJob(title="Data Engineer", evidence=[ev(5, "Data Engineer")])])
    assert check.as_dict() == {"claimed": {"skill": 2, "job": 1}, "kept": {"skill": 1, "job": 1},
                               "dropped": {"skill:quote_not_found": 1}, "fields_cleared": {},
                               "misquoted_vs_invented": {"invented": 1}}


# ---- misquoted vs invented -------------------------------------------------

def test_true_value_quoted_from_the_wrong_line_is_misquoted_not_invented(taxonomy):
    """granite4.2:3b on S-001: the employer was right, one line below the quote."""
    _, check = run(taxonomy, experience=[LLMJob(title="Data Engineer", employer="Example Co",
                                                evidence=[ev(5, "Data Engineer")])])
    assert dict(check.cleared) == {"job.employer": 1}
    assert dict(check.origin) == {"misquoted": 1}


def test_value_that_is_nowhere_in_the_resume_is_invented(taxonomy):
    _, check = run(taxonomy, experience=[LLMJob(title="Data Engineer", employer="Google",
                                                evidence=[ev(5, "Data Engineer")])])
    assert dict(check.origin) == {"invented": 1}


def test_a_section_heading_does_not_count_as_found(taxonomy):
    """granite4.2:3b on S-001 answered field = "education" — that is the heading, not a field."""
    _, check = run(taxonomy, education=[LLMEducation(field="education", evidence=[ev(11, "Example University 2027")])])
    assert dict(check.origin) == {"invented": 1}


def test_real_skill_quoted_from_the_wrong_line_is_misquoted(taxonomy):
    _, check = run(taxonomy, skills=[LLMSkill(name="Docker", evidence=[ev(7, "Built pipelines")])])
    assert dict(check.origin) == {"misquoted": 1}
