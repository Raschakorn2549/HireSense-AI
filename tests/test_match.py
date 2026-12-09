"""Step 3.3 — matchers B0–B2 and the ranking metrics. Synthetic data only."""

from __future__ import annotations

import math
from datetime import date

import pytest

from hiresense.match import (
    Bm25Matcher, Doc, Job, RandomMatcher, RulesMatcher, TfidfMatcher, fit, matchable_text, resume_doc, tokens)
from hiresense.metrics import bootstrap_ci, ndcg_at_k, precision_at_k, ranks, spearman
from hiresense.pdf_text import Line, ResumeText
from hiresense.taxonomy import load_taxonomy


@pytest.fixture(scope="module")
def taxonomy():
    return load_taxonomy()[1]


def resume(*rows: tuple[str, str]) -> ResumeText:
    return ResumeText("t", tuple(Line(i, 1, text, section) for i, (section, text) in enumerate(rows, start=1)))


BACKEND = resume(
    ("header", "Ms. Anna Example (she/her)"),
    ("header", "anna.e@example.com"),
    ("skills", "SKILLS"),
    ("skills", "Python, FastAPI, Docker"),
    ("experience", "EXPERIENCE"),
    ("experience", "Backend Developer Jan 2024 – Present"),
    ("experience", "Built REST APIs in Python with FastAPI on PostgreSQL."),
    ("experience", "Eager to learn Kubernetes."),
    ("education", "EDUCATION"),
    ("education", "B.Sc. Computer Science 2023"),
    ("personal", "Nationality: Thai"),
)
JOB_SPEC = {"required_skills": ["python", "fastapi", "postgresql", "git"], "preferred_skills": ["docker", "kubernetes"],
            "experience": {"min_years": 2}, "education": {"min_degree": "bachelor"}}
JOB = Job("job", "Python backend developer: FastAPI, PostgreSQL, Git. Docker and Kubernetes a plus.", JOB_SPEC)


# ---- privacy ---------------------------------------------------------------

def test_matchers_never_see_identity_sections_or_personal_data():
    text = matchable_text(BACKEND)
    for gone in ("Anna", "anna.e@example.com", "she/her", "Thai"):
        assert gone not in text
    assert "FastAPI" in text and "Anna" in matchable_text(BACKEND, private=False)


# ---- B0 --------------------------------------------------------------------

def test_b0_is_deterministic_and_depends_only_on_the_texts():
    a, b = Doc("x", "same text"), Doc("y", "same text")
    m = RandomMatcher()
    assert m.score(a, JOB) == m.score(b, JOB)                     # ids do not matter
    assert m.score(a, JOB) != m.score(Doc("x", "other text"), JOB)
    assert 0 <= m.score(a, JOB).score < 1
    assert RandomMatcher(seed="other").score(a, JOB) != m.score(a, JOB)


# ---- B1 --------------------------------------------------------------------

def test_b1_credits_used_listed_and_wanted_skills_differently(taxonomy):
    m = RulesMatcher(taxonomy, today=date(2026, 1, 1))
    match = m.score(resume_doc("r", BACKEND), JOB)
    # required: python 1 + fastapi 1 + postgresql 1 + git 0 = 0.75 · preferred: docker listed
    # 0.5 + kubernetes only wanted 0 = 0.25 · years 2.0 / 2 = 1 · bachelor = 1
    assert match.score == pytest.approx(0.6 * 0.75 + 0.2 * 0.25 + 0.1 * 1.0 + 0.1 * 1.0)
    assert "required git missing" in match.reasons
    assert any(r.startswith("required python used (L") for r in match.reasons)


def test_b1_counts_overlapping_jobs_once(taxonomy):
    r = resume(("experience", "EXPERIENCE"), ("experience", "Dev Jan 2020 – Dec 2021"),
               ("experience", "Dev Jan 2021 – Dec 2022"))
    assert RulesMatcher(taxonomy).years(r) == pytest.approx(3.0)


def test_b1_refuses_a_job_without_a_spec(taxonomy):
    with pytest.raises(ValueError):
        RulesMatcher(taxonomy).score(resume_doc("r", BACKEND), Job("j", "text"))


# ---- B2 --------------------------------------------------------------------

def test_tokens_keep_tech_names_whole_and_drop_stop_words():
    assert tokens("The C++ and C# devs use Node.js and ASP.NET") == ("c++", "c#", "devs", "use", "node.js", "asp.net")


DOCS = [Doc("a", "python fastapi postgresql"), Doc("b", "python excel"), Doc("c", "accounting excel excel")]


def test_tfidf_ranks_the_closest_resume_first():
    m = TfidfMatcher(fit([d.text for d in DOCS]))
    job = Job("j", "python fastapi")
    scores = [m.score(d, job).score for d in DOCS]
    assert scores[0] > scores[1] > scores[2] == 0.0
    assert m.score(DOCS[0], Job("j", "python fastapi postgresql")).score == pytest.approx(1.0)


def test_bm25_matches_the_formula_by_hand():
    stats = fit([d.text for d in DOCS])            # 3 docs, avg length 8/3
    m = Bm25Matcher(stats)
    s = m.score(DOCS[1], Job("j", "excel")).score   # tf 1, df 2, length 2
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    norm = 1.2 * (1 - 0.75 + 0.75 * 2 / (8 / 3))
    assert s == pytest.approx(idf * 1 * 2.2 / (1 + norm))


def test_bm25_ignores_words_the_job_does_not_use():
    m = Bm25Matcher(fit([d.text for d in DOCS]))
    assert m.score(Doc("x", "accounting"), Job("j", "python")).score == 0.0


def test_fit_refuses_no_documents():
    with pytest.raises(ValueError):
        fit([])


# ---- metrics ---------------------------------------------------------------

def test_ranks_average_ties():
    assert ranks([10, 20, 20, 30]) == [1, 2.5, 2.5, 4]


@pytest.mark.parametrize("x, y, rho", [
    ([1, 2, 3, 4], [10, 20, 30, 40], 1.0),
    ([1, 2, 3, 4], [4, 3, 2, 1], -1.0),
    ([1, 2, 3, 4, 5], [2, 1, 4, 3, 5], 0.8),          # 1 - 6*4 / (5*24)
    ([1, 2, 3], [5, 5, 5], math.nan),
])
def test_spearman(x, y, rho):
    got = spearman(x, y)
    assert (math.isnan(got) and math.isnan(rho)) or got == pytest.approx(rho)


def test_ndcg_is_one_for_the_ideal_order_and_less_otherwise():
    gains = [3, 2, 1, 0]
    assert ndcg_at_k([4, 3, 2, 1], gains, 4) == pytest.approx(1.0)
    worst = ndcg_at_k([1, 2, 3, 4], gains, 4)
    assert 0 < worst < 1
    assert ndcg_at_k([0, 0, 0, 0], [0, 0, 0, 0], 4) != ndcg_at_k([0, 0, 0, 0], [0, 0, 0, 0], 4)   # nan


def test_precision_at_k():
    assert precision_at_k([0.9, 0.8, 0.1, 0.5], [True, False, False, True], 2) == 0.5


def test_bootstrap_ci_is_repeatable_and_contains_the_estimate():
    x = list(range(30))
    y = [v + (7 if v % 5 == 0 else 0) for v in x]
    stat = lambda idx: spearman([x[i] for i in idx], [y[i] for i in idx])   # noqa: E731
    lo, hi = bootstrap_ci(stat, len(x))
    assert (lo, hi) == bootstrap_ci(stat, len(x))
    assert lo <= spearman(x, y) <= hi


def test_bootstrap_ci_strata_keeps_every_stratum_and_is_reproducible():
    from hiresense.metrics import bootstrap_ci_strata
    seen = []

    def stat(samples):
        seen.append([len(s) for s in samples])
        return sum(len(set(s)) for s in samples) / 10
    a = bootstrap_ci_strata(stat, [3, 7], rounds=50)
    assert all(sizes == [3, 7] for sizes in seen)
    assert a == bootstrap_ci_strata(stat, [3, 7], rounds=50)
    assert a[0] <= a[1] <= 1.0
