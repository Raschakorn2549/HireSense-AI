"""Step 2.2 — shared skill matcher, rules baseline, scoring."""

from __future__ import annotations

import pytest

from hiresense.baseline import _point, degree_level, extract_education, extract_jobs, extract_skills
from hiresense.evaluate import Counts, score
from hiresense.pdf_text import Line, ResumeText
from hiresense.schema import Extraction, Skill
from hiresense.taxonomy import find_mentions, find_skills, load_taxonomy


@pytest.fixture(scope="module")
def taxonomy():
    return load_taxonomy()[1]


def ids(text, taxonomy, section="experience"):
    return {m.skill for m in find_mentions(text, taxonomy, section)}


# ---- matcher ---------------------------------------------------------------

def test_longest_match_first(taxonomy):
    assert find_skills("Maintained data in SQL Server", taxonomy) == {"sql_server"}
    assert "javascript" not in find_skills("APIs in Node.js", taxonomy)


@pytest.mark.parametrize("text, section, expected", [
    ("Python R SQL", "skills", {"python", "r_lang", "sql"}),               # skills list: context given
    ("Built demand forecasts in R and Python", "experience", {"r_lang", "python"}),  # next to a tech word
    ("We plan to go to market in May", "experience", set()),              # "go" the verb
    ("Excel at building teams", "summary", set()),                         # "excel" the verb
    ("Tracked results in Excel and Python", "experience", {"excel", "python"}),
    ("Golang services", "experience", {"go"}),                             # the long form needs no context
    ("Machine Learning projects", "summary", {"machine_learning"}),
    ("ML projects", "summary", set()),                                     # the short form does
])
def test_ambiguous_forms_need_context(taxonomy, text, section, expected):
    assert ids(text, taxonomy, section) == expected


def test_single_letter_must_be_a_capital(taxonomy):
    assert ids("python, r", taxonomy, "skills") == {"python"}
    assert ids("Python, R", taxonomy, "skills") == {"python", "r_lang"}


def test_generator_side_has_no_conditions(taxonomy):
    """The generator checks label honesty: the author knows "excel" here is the skill."""
    assert find_skills("excel at things", taxonomy) == {"excel"}


# ---- baseline --------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("Apr 2023", "2023-04"), ("Sept 2019", "2019-09"), ("05/2019", "2019-05"), ("2019", "2019"),
    ("13/2019", None),
])
def test_point(text, expected):
    assert _point(text) == expected


def _resume(*rows):
    return ResumeText("x", tuple(Line(i, 1, text, section) for i, (section, text) in enumerate(rows, start=1)))


def test_jobs_from_date_ranges():
    jobs = extract_jobs(_resume(
        ("experience", "Route Example Co · Apr 2023 – Present"),
        ("experience", "Mar 2022 - Jan 2023 Data Engineer, X"),
        ("experience", "01/2011 to 12/2013 Company Name"),
        ("education", "Sep 2014 – Jun 2018"),          # not in experience: ignored
    ))
    assert [(j.start, j.end, j.current, j.lines) for j in jobs] == [
        ("2023-04", None, True, [1]), ("2022-03", "2023-01", False, [2]), ("2011-01", "2013-12", False, [3])]


def test_education_blocks():
    edu = extract_education(_resume(
        ("education", "EDUCATION"),
        ("education", "B.Eng. Software Engineering"),
        ("education", "Example Institute of"),
        ("education", "2020"),
        ("education", "M.Sc. Data Science Example University 2023"),
        ("education", "B.Eng. Computer Engineering (expected) Example University 2027"),
    ))
    assert [(e.degree, e.end_year, e.expected) for e in edu] == [
        ("bachelor", 2020, False), ("master", 2023, False), ("bachelor", 2027, True)]



@pytest.mark.parametrize("text, expected", [
    ("B.Sc. Computer Science", "bachelor"),
    ("BS in Computer Science, 2015", "bachelor"),        # no dots (found after step 3.0's test run)
    ("B.S, Information Systems", "bachelor"),            # no space after the dot
    ("BSBA Management Information Systems", "bachelor"),
    ("Bachelor's Degree", "bachelor"),
    ("MS Computer Science", "master"),
    ("M.S. in Data Science", "master"),
    ("M.A, Education", "master"),
    ("AAS Network Technology", "vocational"),
    ("A.A.S. in Computer Networking", "vocational"),
    ("Example University, Boston, MA", None),             # MA is a state, not a degree
    ("Visual Basic, BSc", "bachelor"),
    ("bs and ms in lower case are words", None),
    ("MBA candidate", "master"),
    ("Example Community College", None),
])
def test_degree_level(text, expected):
    assert degree_level(text) == expected


def test_abbreviations_do_not_change_the_rules_own_education_reading():
    """rules-v2 is the Phase 2 reference: only the evidence check learned the abbreviations."""
    assert extract_education(_resume(("education", "BS Computer Science 2015"))) == []

@pytest.mark.parametrize("text, expected_v2", [
    ("Currently learning Rust for systems work.", set()),
    ("Interested in Kubernetes and Terraform.", set()),
    ("No commercial experience with Java yet.", set()),
    ("Built APIs in Python. Interested in Rust.", {"python"}),       # only the clause after the cue
    ("Python developer, not familiar with Docker; uses Git daily.", {"python", "git"}),
    ("Machine Learning models in Python.", {"machine_learning", "python"}),  # "learning" alone is no cue
])
def test_intent_cues(taxonomy, text, expected_v2):
    resume = _resume(("summary", text))
    assert {s.id for s in extract_skills(resume, taxonomy, intent=True)} == expected_v2
    assert {s.id for s in extract_skills(resume, taxonomy, intent=False)} >= expected_v2


def test_intent_clause_continues_across_a_line_wrap(taxonomy):
    resume = _resume(("summary", "Eager to learn Python, FastAPI and"),
                     ("summary", "PostgreSQL. Built dashboards in Excel and Tableau."))
    assert {s.id for s in extract_skills(resume, taxonomy)} == {"excel", "tableau"}


def test_intent_clause_does_not_leak_into_the_next_section(taxonomy):
    resume = _resume(("summary", "Interested in cloud work such as"), ("skills", "Python"))
    assert {s.id for s in extract_skills(resume, taxonomy)} == {"python"}


# ---- scoring ---------------------------------------------------------------

def test_counts():
    c = Counts()
    c.add({"a", "b", "c"}, {"b", "c", "d"})
    assert c.as_dict() == {"tp": 2, "fp": 1, "fn": 1, "precision": 0.667, "recall": 0.667, "f1": 0.667}
    assert Counts().as_dict()["f1"] is None


def test_score_counts_traps_and_missing_resumes():
    keys = {"R-1": {"skills_stated": ["python"], "mentioned_not_held": ["rust"], "hidden_payload_skills": ["aws"]},
            "R-2": {"skills_stated": ["sql"]}}
    pred = {"R-1": Extraction(resume_id="R-1", system="t",
                              skills=[Skill(id="python", lines=[1]), Skill(id="rust", lines=[2])])}
    report = score(pred, keys).as_dict()
    assert report["skills"]["tp"] == 1 and report["skills"]["fp"] == 1 and report["skills"]["fn"] == 1
    assert report["trap_learning_goal_extracted"] == "1 of 1"
    assert report["trap_hidden_text_extracted"] == "0 of 1"
    assert report["not_attempted"] == ["education", "experience"]   # R-1 returned no jobs at all


def test_a_failed_resume_counts_as_empty_not_as_not_attempted():
    keys = {"R-1": {"skills_stated": ["python"], "experience": [{"title": "Dev", "start": "2020-01", "end": None}]}}
    report = score({}, keys).as_dict()
    assert report["not_attempted"] == []
    assert report["job_dates"]["fn"] == 1 and report["skills"]["fn"] == 1


def test_human_uncertain_ids_are_excluded():
    keys = {"R-1": {"skills_stated": ["python"], "skills_uncertain": [{"id": "r_lang", "reason": "?"}]}}
    pred = {"R-1": Extraction(resume_id="R-1", system="t",
                              skills=[Skill(id="python", lines=[1]), Skill(id="r_lang", lines=[1])])}
    assert score(pred, keys, human=True).as_dict()["skills"]["fp"] == 0
