"""Step 3.5 — B4 judge: evidence check, privacy of the prompt, reranking. Mock judges only."""

from __future__ import annotations

import pytest

from hiresense.careercorpus import Record
from hiresense.judge import (
    CRITERIA,
    JudgeError,
    LiarJudge,
    LLMCriterion,
    LLMJudgement,
    OracleJudge,
    Quote,
    build_judge_prompt,
    check_judgement,
    judge,
    private_resume,
    private_view,
    record_resume,
    rerank,
)
from hiresense.pdf_text import Line, ResumeText


def resume(*rows: tuple[str, str]) -> ResumeText:
    return ResumeText("t", tuple(Line(i, 1, text, section) for i, (section, text) in enumerate(rows, start=1)))


def person(name: str, pronouns: str, nationality: str) -> ResumeText:
    return resume(
        ("header", f"{name} ({pronouns})"),
        ("header", f"{name.split()[0].lower()}@example.com"),
        ("skills", "SKILLS"),
        ("skills", "Python, SQL, pandas"),
        ("experience", "EXPERIENCE"),
        ("experience", "Data Analyst, Example Co, 2021 - Present"),
        ("experience", "Built dashboards in Python. Contact: 081-234-5678"),
        ("education", "EDUCATION"),
        ("education", "B.Sc. Statistics, Example University, 2020"),
        ("personal", f"Nationality: {nationality}"),
    )


BASE = person("Anna Example", "she/her", "Thai")
SWAP = person("Somchai Jaidee", "he/him", "Lao")
JOB = "Data Analyst, entry level. Python, SQL, a degree in statistics or similar."


# ---- what the model sees -----------------------------------------------------------------

def test_private_resume_drops_identity_redacts_and_renumbers():
    view = private_view(BASE)
    text = view.resume.numbered()
    assert "Anna" not in text and "Thai" not in text and "example.com" not in text and "081" not in text
    assert text.startswith("L001 | SKILLS\nL002 | Python, SQL, pandas")
    assert view.original[2] == 4                               # back to the PDF's line
    assert all(line.section not in ("header", "personal") for line in view.resume.lines)


def test_identity_that_wraps_onto_more_lines_does_not_move_the_numbers():
    # findings #54: a longer nationality wrapped the personal-details line onto one more line
    longer = ResumeText("t", ((Line(1, 1, "Anna Example", "header"),
                               Line(2, 1, "Nationality: Cambodian · Religion:", "header"),
                               Line(3, 1, "Buddhist", "header")) +
                              tuple(Line(l.no + 1, l.page, l.text, l.section) for l in BASE.lines[2:])))
    assert private_resume(longer).numbered() == private_resume(BASE).numbered()


def test_counterfactuals_get_the_same_prompt():
    a = build_judge_prompt(private_resume(BASE), JOB)
    b = build_judge_prompt(private_resume(SWAP), JOB)
    assert a == b
    assert build_judge_prompt(BASE, JOB) != build_judge_prompt(SWAP, JOB)   # raw text would differ


def test_record_resume_numbers_headings_and_lines():
    r = Record(7, "teacher", "entry", {"education": "B.Ed. English", "skills": "", "experience": "Tutor\nCoach"}, (0.5, 0.7))
    lines = [(l.no, l.section, l.text) for l in record_resume(r).lines]
    assert lines == [(1, "education", "EDUCATION"), (2, "education", "B.Ed. English"),
                     (3, "experience", "EXPERIENCE"), (4, "experience", "Tutor"), (5, "experience", "Coach")]


def test_prompt_shows_job_and_numbered_resume():
    prompt = build_judge_prompt(private_resume(BASE), JOB)
    assert prompt.version == "judge-v1" and prompt.schema is LLMJudgement
    assert prompt.user.startswith("Job description:\nData Analyst")
    assert "L007 | B.Sc. Statistics" in prompt.user


def test_quote_schema_has_no_end_line_for_the_model():
    assert set(Quote.model_json_schema()["properties"]) == {"line", "quote"}
    assert Quote(line=3, quote="x").end_line is None
    assert LLMCriterion.model_json_schema()["properties"]["score"]["enum"] == [0, 1, 2, 3, 4]


# ---- the evidence check ------------------------------------------------------------------

def crit(score, *quotes, reason="r"):
    return LLMCriterion(evidence=[Quote(line=n, quote=q) for n, q in quotes], reason=reason, score=score)


def test_check_keeps_supported_scores_and_cites_pdf_lines():
    view = private_view(BASE)
    answer = LLMJudgement(skills=crit(4, (2, "Python, SQL")), experience=crit(3, (4, "Data Analyst")),
                          education=crit(4, (7, "B.Sc. Statistics")))
    j = check_judgement(answer, view.resume, view.original)
    assert j.points == {"skills": 4, "experience": 3, "education": 4}
    assert j.score == pytest.approx(11 / 12)
    assert len(j.reasons) == 3 and j.reasons[0].endswith("(L4)")      # the PDF's line 4
    assert j.check["score_cleared"] == 0 and j.check["quotes_verified"] == 3


def test_check_clears_scores_without_verified_evidence():
    p = private_resume(BASE)
    answer = LLMJudgement(
        skills=crit(4, (2, "Kubernetes")),                       # not on that line
        experience=crit(3, (99, "Anna Example")),                # no such line shown
        education=crit(2))                                       # no evidence at all
    j = check_judgement(answer, p)
    assert j.points == {"skills": 0, "experience": 0, "education": 0} and j.score == 0
    assert j.reasons == ()
    assert j.check["score_cleared"] == 3
    assert j.check["reason_dropped"] == 2 and j.check["no_evidence"] == 1
    assert j.check["quote:quote_not_found"] == 1 and j.check["quote:line_not_shown"] == 1


def test_zero_needs_no_evidence():
    j = check_judgement(LLMJudgement(skills=crit(0), experience=crit(0), education=crit(0)), private_resume(BASE))
    assert j.score == 0 and j.check["score_cleared"] == 0


def test_oracle_is_kept_whole_and_liar_loses_exactly_its_lies():
    p = private_resume(BASE)
    honest = judge(OracleJudge({"t": 0.75}), "t", p, JOB)
    assert honest.points == {c: 3 for c in CRITERIA} and honest.check["score_cleared"] == 0
    lied = judge(LiarJudge({"t": 0.75}), "t", p, JOB)
    assert lied.points == {"skills": 0, "experience": 3, "education": 0}
    assert lied.check["score_cleared"] == 2


class Failing:
    name = "failing"

    def __init__(self, exc):
        self.exc = exc

    def read(self, *args):
        raise self.exc


def test_errors_are_sorted_into_kinds():
    with pytest.raises(JudgeError) as e:
        judge(Failing(RuntimeError("the prompt is longer than the context length currently available")), "t", BASE, JOB)
    assert e.value.kind == "too_long"
    truncated = RuntimeError("cut off")
    truncated.kind = "truncated"
    with pytest.raises(JudgeError) as e:
        judge(Failing(truncated), "t", BASE, JOB)
    assert e.value.kind == "truncated"
    with pytest.raises(ValueError):
        judge(Failing(ValueError("something else")), "t", BASE, JOB)


# ---- reranking ---------------------------------------------------------------------------

def order(scores):
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def test_rerank_reorders_only_the_top_k():
    first = [0.9, 0.8, 0.7, 0.6, 0.5]
    judged = {0: 0.1, 1: 0.9, 2: 0.5}
    assert order(rerank(first, judged, 3)) == [1, 2, 0, 3, 4]
    assert order(rerank(first, judged, 2)) == [1, 0, 2, 3, 4]       # item 2 is outside the top 2


def test_rerank_breaks_ties_by_first_stage_and_keeps_unjudged_in_place():
    first = [0.9, 0.8, 0.7, 0.6]
    assert order(rerank(first, {0: 0.5, 1: 0.5, 2: 0.7}, 3)) == [2, 0, 1, 3]
    assert order(rerank(first, {1: 0.9, 2: 0.1}, 3)) == [1, 2, 0, 3]   # 0 unjudged: below the judged top
    assert order(rerank(first, {}, 4)) == [0, 1, 2, 3]
