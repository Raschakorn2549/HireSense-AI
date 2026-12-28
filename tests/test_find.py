"""Step 6.7 — looking for skills in every resume, and checking requirements. No model, no database."""

from __future__ import annotations

from datetime import date

import pytest
import yaml

from hiresense.agent_tools import load_jobs
from hiresense.find import Term, ask, best, look, nearby, phrase, search, uses, word_uses
from hiresense.judge import private_view
from hiresense.pdf_text import Line, ResumeText, extract
from hiresense.questions import RAG, load_corpus, read_jsonl
from hiresense.scenarios import pdf_path
from hiresense.screen import (card, check, key, order, posting_title, read_name, read_posting, requirements, term, unread_dates,
                              years)
from hiresense.taxonomy import load_taxonomy

T = load_taxonomy()[1]
TODAY = date(2026, 12, 26)


def resume(*rows: tuple[str, str]) -> ResumeText:
    return ResumeText("x", tuple(Line(n, 1, text, section) for n, (section, text) in enumerate(rows, 1)))


@pytest.fixture(scope="module")
def corpus():
    facts = {f.rid: f for f in load_corpus()}
    return facts, {rid: card(extract(pdf_path(rid)), T) for rid in facts}


# ---- questions ------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, terms, work", [
    ("Who has used Docker at work?", ["Docker"], True), ("Who knows both Java and MongoDB?", ["Java", "MongoDB"], False),
    ("python", ["Python"], False), ("Who has used dbt?", ["dbt"], False), ("Who has used COBOL at work?", ["COBOL"], True),
    ("Who has used jira?", ["jira"], False), ("ใครเคยใช้ React กับ TypeScript ทำงานจริง", ["React", "TypeScript"], True),
    ("ใครใช้ Qlik Sense เป็นบ้าง", ["Qlik Sense"], False), ("Who has used k8s in a job?", ["Kubernetes"], True)])
def test_questions_that_only_name_skills(text, terms, work):
    q = ask(text, T)
    assert q.complete and [t.name for t in q.terms] == terms and q.at_work == work


@pytest.mark.parametrize("text", [
    "Who has built Power BI dashboards?", "Who has built Power BI dashboards but not in Tableau?", "ใครอายุ 25 ปี",
    "Who is under 35 years old?", "Who has worked 3 years as a Nurse?", "Not only Docker but Python", "Python and SQL or R, not Java",
    "Python not Python", "Who can not go abroad?", "Who has worked as a Nurse?", "Who has a Master's degree?", "Who is the best candidate?", "Who can go abroad?",
    "Who has worked as a Data Analyst and knows Excel?", "Who has used Docker and Kubernetes or AWS?", "who?",
    "ใครพูดภาษาญี่ปุ่นได้"])
def test_questions_that_ask_for_more_go_to_the_model(text):
    assert not ask(text, T).complete


# ---- reading a resume ---------------------------------------------------------------------------------

def place(skill: str, *rows) -> str | None:
    return best(uses(resume(*rows), T).get(skill, ()))


def test_where_a_skill_is_written():
    assert place("docker", ("experience", "Shipped services with Docker")) == "work"
    assert place("docker", ("skills", "Docker, Git")) == "other"
    assert place("docker", ("summary", "Keen to pick up Docker in my next role."), ("skills", "Git")) == "learning"
    assert place("docker", ("summary", "Keen to pick up Docker."), ("experience", "Ran Docker in production")) == "work"
    assert place("docker", ("experience", "Shipped services")) is None


def test_a_name_split_by_a_line_break_is_found_on_its_first_line():
    found = uses(resume(("experience", "Built reports in Power"), ("experience", "BI for managers")), T)
    assert [u.line for u in found["power_bi"]] == [1]


def test_learning_ends_with_its_sentence_and_never_swallows_the_rest():
    assert place("git", ("summary", "Currently learning Docker. Uses Git daily.")) == "other"
    assert place("docker", ("summary", "Interested in learning"), ("summary", "Docker.")) == "learning"
    rows = [("experience", "Interested in learning Docker"), ("experience", "Led a team"), ("experience", "Reviewed code in Git")]
    assert place("git", *rows) == "work"


def test_words_that_only_look_like_a_skill():
    assert place("excel", ("experience", "I excel at sales")) is None
    assert place("excel", ("experience", "Built budgets in Excel")) == "work"
    assert place("go", ("experience", "Wrote services using Go,")) == "work"
    assert place("r_lang", ("experience", "Worked in R&D")) is None


def test_a_word_the_taxonomy_does_not_know():
    r = resume(("experience", "Planned work in Jira."), ("skills", "Jirafe"))
    assert [(u.line, u.place) for u in word_uses(r, "jira")] == [(1, "work")]


# ---- the review's finding: nobody may be left out -----------------------------------------------------------

def test_every_skill_question_finds_everyone(corpus):
    """Against the answer key: "who has used X at work?" for every skill in the pool."""
    facts, cards = corpus
    private, skills = {r: c.private for r, c in cards.items()}, {r: c.skills for r, c in cards.items()}
    right = missed = 0
    for sid in sorted({s for f in facts.values() for s in f.stated}):
        q = ask(f"Who has used {T[sid]['canonical']} at work?", T)
        assert q.complete and q.terms == (Term(T[sid]["canonical"], sid),), sid
        hits = {h.rid: h.place for h in search(q, private, skills)}
        assert {r for r, p in hits.items() if p != "learning"} == {r for r, f in facts.items() if sid in f.stated}, sid
        key = {r for r, f in facts.items() if sid in f.at_work}
        right += len(got := {r for r, p in hits.items() if p == "work"} & key)
        missed += len(key - got)
    assert right / (right + missed) > 0.99


def test_dev_questions_it_takes_are_answered_as_the_key_says(corpus):
    _, cards = corpus
    private, skills = {r: c.private for r, c in cards.items()}, {r: c.skills for r, c in cards.items()}
    taken = 0
    for question in read_jsonl():
        q = ask(question.text, T) if question.split == "dev" else None
        if q and q.complete:
            taken += 1
            good = {"work"} if q.at_work else {"work", "other"}
            assert {h.rid for h in search(q, private, skills) if h.place in good} == set(question.answers), question.text
    assert taken >= 60


def test_all_or_any(corpus):
    r = {"R-001": resume(("experience", "Used Docker")), "R-002": resume(("experience", "Used Docker"), ("skills", "Kubernetes"))}
    skills = {k: uses(v, T) for k, v in r.items()}
    both, either = ask("Who has used Docker and Kubernetes?", T), ask("Who has used Docker or Kubernetes?", T)
    assert [(h.rid, h.place, h.lines) for h in search(both, r, skills)] == [("R-002", "other", (1, 2))]
    assert [h.rid for h in search(either, r, skills)] == ["R-001", "R-002"]


# ---- what must not be there, and years of work -------------------------------------------------------------------

@pytest.mark.parametrize("text, terms, without, low, high", [
    ("Python not Java", ["Python"], ["Java"], None, None), ("Python but not Java or PHP", ["Python"], ["Java", "PHP"], None, None),
    ("not Java but Python", ["Python"], ["Java"], None, None), ("Who has not used Docker?", [], ["Docker"], None, None),
    ("ใครใช้ Python แต่ไม่ใช้ Java", ["Python"], ["Java"], None, None), ("Python ไม่เอา Java", ["Python"], ["Java"], None, None),
    ("ใครไม่เคยใช้ Docker", [], ["Docker"], None, None), ("ใครใช้ Docker ได้หรือไม่", ["Docker"], [], None, None),
    ("Who isn't familiar with Docker?", [], ["Docker"], None, None), ("COBOL not Qlik Sense", ["COBOL"], ["Qlik Sense"], None, None),
    ("SQL 3+ years", ["SQL"], [], 3, None), ("Python without Java, 3+ years", ["Python"], ["Java"], 3, None),
    ("Who has 5 years of Python?", ["Python"], [], 5, None), ("Who has 2-5 years of experience?", [], [], 2, 5),
    ("less than 2 years of experience, Excel", ["Microsoft Excel"], [], None, 2), ("Python 3 ปีขึ้นไป", ["Python"], [], 3, None),
    ("ใครมีประสบการณ์อย่างน้อย 3 ปี และใช้ SQL", ["SQL"], [], 3, None), ("SQL ไม่เกิน 2 ปี", ["SQL"], [], None, 2),
    ("SQL ประสบการณ์ไม่น้อยกว่า 3 ปี", ["SQL"], [], 3, None)])
def test_what_is_left_out_and_years(text, terms, without, low, high):
    q = ask(text, T)
    assert q.complete and ([t.name for t in q.terms], [t.name for t in q.without], q.min_years, q.max_years) == (terms, without, low, high)
    assert ask(phrase(q), T) == q                               # what a button asks is what it says


def test_who_is_left_out_is_told(corpus):
    r = {"R-001": resume(("experience", "Used Docker")), "R-002": resume(("experience", "Used Docker"), ("skills", "Java")),
         "R-003": resume(("experience", "Used Docker"), ("summary", "Keen to learn Java.")), "R-004": resume(("skills", "Java"))}
    skills = {k: uses(v, T) for k, v in r.items()}
    found = look(ask("Docker not Java", T), r, skills)
    assert [h.rid for h in found.hits] == ["R-001", "R-003"]    # who wants to learn it does not have it
    assert [(h.rid, h.lines) for h in found.left_out] == [("R-002", (2,))]
    assert [h.rid for h in search(ask("Docker, but not used Java at work", T), r, skills)] == ["R-001", "R-002", "R-003"]
    timed = look(ask("Docker, 2 to 3 years", T), r, skills, {"R-001": 2.0, "R-002": None, "R-003": 3.1, "R-004": 2.5})
    assert ([h.rid for h in timed.hits], [h.rid for h in timed.unsure]) == (["R-001"], ["R-002"])


def test_wider_questions_say_how_many_they_find(corpus):
    _, cards = corpus
    private, skills = {r: c.private for r, c in cards.items()}, {r: c.skills for r, c in cards.items()}
    worked = {r: years(c.spans, TODAY) for r, c in cards.items()}
    seen = set()
    for text in ("Who has used Kubernetes and TensorFlow and React at work?", "Docker, 40+ years", "Who has used COBOL?", "Docker and COBOL",
                 "Python not Python3 or SQL or Git or Docker or Excel or Java or Statistics", "Who has used Tally at work?"):
        q = ask(text, T)
        for n in nearby(q, private, skills, worked, T):
            seen.add(n.change)
            again = ask(n.question, T)
            hits = look(again, private, skills, worked).hits
            assert again == n.asks != q and n.people > 0
            assert n.people == sum(h.place == "work" or h.place in ("other", None) and not again.at_work for h in hits)
    assert {"any", "fewer", "years"} <= seen
    r = {"R-001": resume(("experience", "Reports in Looker"))}
    near = nearby(ask("Who has used Tableau?", T), r, {k: uses(v, T) for k, v in r.items()}, {}, T)
    assert [(n.change, n.question, n.people) for n in near] == [("related", "Who has used Looker?", 1)]


# ---- who it is ------------------------------------------------------------------------------------------------

def test_names_titles_jobs_and_degrees_against_the_key(corpus):
    _, cards = corpus
    unnamed = 0
    for rid, c in cards.items():
        key = yaml.safe_load((RAG / "labels" / f"{rid}.yaml").read_text(encoding="utf-8"))
        name = key["contact"]["name"].split(" ", 1)[1]
        assert c.name in (name, None), rid                      # never a wrong name
        unnamed += c.name is None
        assert c.title == (key["experience"][0]["title"] if key["experience"] else None), rid
        assert len(c.spans) == len(key["experience"]) and [d for d, _ in c.degrees] == [d["degree"] for d in key["education"]]
        text = " ".join(x.text for x in c.private.lines).lower()
        assert name.lower() not in text                         # what is searched has no name in it
    assert unnamed <= 2                                         # two letter-spaced headers


def test_no_name_is_better_than_a_wrong_one():
    assert read_name(resume(("header", "somchai@example.com"), ("header", "080 111 2222"))) is None
    assert read_name(resume(("header", "MR. SOMCHAI DEE-JAI (he/him)"))) == "Somchai Dee-Jai"


def test_years_count_overlaps_once_and_unknown_is_not_zero():
    c = card(resume(("experience", "Analyst Jan 2020 – Dec 2021"), ("experience", "Tutor Jan 2021 – Dec 2022")), T)
    assert years(c.spans, TODAY) == 3.0 and years((), TODAY) is None


def test_a_job_that_the_profile_left_out_is_reported():
    c = card(resume(("experience", "Senior Engineer Jan 2022 – Present"), ("experience", "Acme"),
                    ("experience", "Engineer Jan 2019 – Dec 2021")), T)
    assert [s.title for s in unread_dates(c.spans, [3])] == ["Senior Engineer"]
    assert unread_dates(c.spans, [1, 2, 3]) == []


# ---- requirements -----------------------------------------------------------------------------------------------

def test_the_reviews_wrong_reasons(corpus):
    """docs/review-web.md §3.2: what the judge said about these was not what the resume says."""
    need = {j: requirements(x.spec, T) for j, x in load_jobs().items()}
    r155 = {c.name: c.state for c in check(card(extract(pdf_path("R-155")), T), need["job-006"], TODAY)}
    assert {r155[n] for n in ("Apache Airflow", "ETL", "Data Modeling")} <= {"met", "listed"}
    r041 = {c.name: c.state for c in check(corpus[1]["R-041"], need["job-002"], TODAY)}
    assert r041["SQL"] == "missing" and r041["Power BI"] == "learning"
    r055 = next(c for c in check(corpus[1]["R-055"], need["job-006"], TODAY) if c.kind == "years")
    assert r055.state == "met" and float(r055.value) > 3
    r063 = next(c for c in check(corpus[1]["R-063"], need["job-002"], TODAY) if c.kind == "degree")
    assert (r063.state, r063.value) == ("met", "bachelor")


def test_every_line_a_check_cites_shows_the_skill(corpus):
    need = requirements(load_jobs()["job-006"].spec, T)
    for rid in ("R-124", "R-074", "R-069", "R-055"):
        raw = {x.no: x.text for x in extract(pdf_path(rid)).lines}
        for c in check(corpus[1][rid], need, TODAY):
            if c.kind == "skill" and c.lines:
                sid = term(c.name, T).skill
                for n in c.lines:                               # or it goes on in the next line
                    assert sid in uses(resume(("skills", raw[n] + " " + raw.get(n + 1, ""))), T)


def test_corrections_replace_what_was_read():
    from types import SimpleNamespace as N
    c = card(resume(("experience", "Work Jan 2025 – Dec 2025"), ("education", "Some college")), T)
    need = requirements({"experience": {"min_years": 3}, "education": {"min_degree": "bachelor"}}, T)
    assert [x.state for x in check(c, need, TODAY)] == ["missing", "unknown"]
    job = N(start="2020-01", end="2023-12", current=False, lines=[1])
    assert [x.state for x in check(c, need, TODAY, [job], [("master", [2])])] == ["met", "met"]


def test_more_requirements_met_comes_first():
    need = requirements({"required_skills": ["docker", "git"]}, T)
    both, one, listed = (card(resume(*rows), T) for rows in (
        [("experience", "Docker and Git")], [("experience", "Docker")], [("skills", "Docker, Git")]))
    assert order(check(both, need, TODAY)) < order(check(listed, need, TODAY)) < order(check(one, need, TODAY))


@pytest.mark.parametrize("job_id", [f"job-00{n}" for n in range(1, 7)])
def test_a_posting_is_read_nearly_as_it_was_labelled(job_id):
    job = load_jobs()[job_id]
    got, key = read_posting(job.text, T), requirements(job.spec, T)
    assert set(got.required) <= set(key.required) and len(key.required) - len(got.required) <= 1
    assert set(got.preferred) <= set(key.preferred) and len(key.preferred) - len(got.preferred) <= 1
    assert (got.min_years, got.max_years, got.min_degree) == (key.min_years, key.max_years, key.min_degree)


@pytest.mark.parametrize("line, want", [
    ("Experience with Power BI or Tableau", ["Power BI or Tableau"]),
    ("AWS, GCP or Azure", ["AWS or Google Cloud Platform or Microsoft Azure"]),
    ("At least one of AWS, GCP, and Azure", ["AWS or Google Cloud Platform or Microsoft Azure"]),
    ("BI tools (Tableau, Power BI, or similar)", ["Tableau or Power BI"]),
    ("ใช้ Power BI หรือ Tableau ได้", ["Power BI or Tableau"]),
    ("SQL, Python and Excel", ["SQL", "Python", "Microsoft Excel"]),
    ("Python, SQL, and Power BI or Tableau", ["Python", "SQL", "Power BI or Tableau"]),
    ("Python or R, SQL", ["Python or R", "SQL"]), ("SQL (PostgreSQL or MySQL)", ["SQL", "PostgreSQL or MySQL"]),
    ("Kafka\n  or Docker", ["Apache Kafka or Docker"])])
def test_one_of_several_is_one_requirement(line, want):
    assert [t.name for t in read_posting(f"Requirements:\n- {line}", T).required] == want


@pytest.mark.parametrize("line, skills, fields", [
    ("Bachelor's degree in Statistics, Computer Science or a related field", [], ("Statistics", "Computer Science", "related field")),
    ("Degree in Statistics and strong Python skills", ["Python"], ("Statistics",)),
    ("Bachelor's degree and 3 years of experience in Statistics with SQL", ["Statistics", "SQL"], ()),
    ("Good Statistics", ["Statistics"], ())])
def test_a_field_of_study_is_not_a_skill(line, skills, fields):
    got = read_posting(f"Requirements:\n- {line}", T)
    assert ([t.name for t in got.required], got.fields) == (skills, fields)


@pytest.mark.parametrize("text, title", [
    ("Data Analyst (Bangkok)\nRequirements:\n- SQL", "Data Analyst"), ("# Senior Baker\n\nBread.", "Senior Baker"),
    ("ตำแหน่ง: นักวิเคราะห์ข้อมูล\nคุณสมบัติ", "นักวิเคราะห์ข้อมูล"), ("**Position:** Web Developer (Remote)", "Web Developer"),
    ("We are looking for an analyst.", None), ("Requirements\n- SQL", None), ("Our team needs a developer", None)])
def test_the_title_of_a_posting(text, title):
    assert posting_title(text) == title


def test_either_skill_meets_the_requirement():
    need = requirements({"required_skills": ["power_bi or tableau", "git"]}, T)
    assert [key(t) for t in need.required] == ["power_bi or tableau", "git"] == [key(term(t.name, T)) for t in need.required]
    for text, state, named in (("Reports in Tableau", "met", "Tableau"), ("Reports in Tableau and Power BI", "met", "Power BI, Tableau"),
                               ("Reports in Looker", "missing", "")):
        got = check(card(resume(("experience", text)), T), need, TODAY)[0]
        assert (got.state, got.value, got.name) == (state, named, "Power BI or Tableau")


def test_a_thai_posting():
    got = read_posting("รับสมัคร Data Analyst\nคุณสมบัติ\n- ปริญญาตรีขึ้นไป\n- ประสบการณ์ 2 ปีขึ้นไป\n- ใช้ SQL และ Power BI ได้", T)
    assert [t.name for t in got.required] == ["SQL", "Power BI"] and (got.min_years, got.min_degree) == (2.0, "bachelor")


def test_degrees_inside_other_words():
    for text, level in (("B.Sc. Multimedia Design", "bachelor"), ("Bachelor's degree in Digital Media", "bachelor"),
                        ("M.Ed. Teaching", "master"), ("B.B.A. Business", "bachelor"), ("BS in Biology", "bachelor")):
        assert [d for d, _ in card(resume(("education", text)), T).degrees] == [level]


def test_the_private_view_is_what_is_searched():
    r = resume(("header", "Docker Smith"), ("personal", "Religion: Buddhist"), ("experience", "Used Git"))
    c = card(r, T)
    assert "docker" not in c.skills and word_uses(c.private, "Buddhist") == ()
    assert c.original == private_view(r).original
