"""Step 4.5 — the answer check keeps only what the passages show, on hand-made resumes."""

from __future__ import annotations

import math

from hiresense.answer import (Candidate, LiarAnswerer, LLMAnswer, OracleAnswerer, answer, build_answer_prompt,
                              build_context, check_answer, score_answer)
from hiresense.chunk import Chunk
from hiresense.judge import Quote
from hiresense.pdf_text import Line, ResumeText


def resume(rid, texts):
    return ResumeText(rid, tuple(Line(i, 1, t, "experience") for i, t in enumerate(texts, 1)))


RESUMES = {
    "R-001": resume("R-001", ["Data Analyst, Fictional Co", "Built dashboards in Tableau", "SKILLS SQL, Python"]),
    "R-002": resume("R-002", ["Currently learning Tableau.", "Clerk, Other Co", "Filed reports"]),
    "R-003": resume("R-003", ["Chef, Kitchen Co", "Cooked"]),
}


def chunk(rid, first, last, n):
    return Chunk(f"{rid}#s{n:02d}", rid, "section", "experience", first, last, "")


CHUNKS = [chunk("R-002", 1, 1, 1), chunk("R-001", 1, 2, 1), chunk("R-002", 2, 3, 2)]


def test_context_groups_by_resume_in_best_first_order():
    ctx = build_context(CHUNKS, RESUMES)
    assert ctx.order == ("R-002", "R-001")
    assert ctx.lines == {"R-002": (1, 2, 3), "R-001": (1, 2)}
    assert "L003 | SKILLS" not in ctx.text            # R-001's line 3 was not retrieved
    assert "Resume R-002\n  L001 | Currently learning Tableau." in ctx.text
    assert build_answer_prompt("Who uses Tableau?", ctx).user.startswith("Question: Who uses Tableau?")


def test_check_keeps_only_verified_candidates():
    ctx = build_context(CHUNKS, RESUMES)
    raw = LLMAnswer(conditions=["uses Tableau"], candidates=[
        Candidate(resume="R-001", evidence=[Quote(line=2, quote="dashboards in Tableau"),
                                            Quote(line=3, quote="SKILLS SQL")], reason="ok", meets_all=True),  # L3 not shown
        Candidate(resume="R-003", evidence=[Quote(line=1, quote="Chef")], reason="not shown", meets_all=True),
        Candidate(resume="R-002", evidence=[Quote(line=1, quote="Expert in Tableau")], reason="made up", meets_all=True),
        Candidate(resume="R-001", evidence=[Quote(line=1, quote="Data Analyst")], reason="again", meets_all=True),
    ])
    a = check_answer(raw, ctx, RESUMES)
    assert a.resumes == ("R-001",)
    assert a.quotes["R-001"] == ((2, "dashboards in Tableau"),)    # the unshown line is not displayed
    c = a.check
    assert (c["candidates"], c["quotes"], c["quotes_verified"]) == (4, 5, 1)
    assert c["quote:line_not_shown"] == 1 and c["quote:quote_not_found"] == 1
    assert c["candidate:not_in_passages"] == 1 and c["candidate:no_verified_quote"] == 1
    assert c["candidate:repeated"] == 1


def test_oracle_passes_and_liar_is_cut_completely():
    oracle = OracleAnswerer({"q": ["R-001", "R-003"]}, RESUMES)
    a, ctx = answer(oracle, "q", "Who uses Tableau?", CHUNKS, RESUMES)
    assert a.resumes == ("R-001",)                     # R-003 is a true answer but was not retrieved
    a, _ = answer(LiarAnswerer(), "q", "Who uses Tableau?", CHUNKS, RESUMES)
    assert a.resumes == () and a.check["quotes_verified"] == 0 and a.check["candidates"] == 3


def test_scores():
    s = score_answer(["R-001", "R-002"], ["R-001", "R-004"], traps=["R-002"], near_miss=[], context_ids=["R-001"])
    assert (s.precision, s.recall, s.f1) == (0.5, 0.5, 0.5)
    assert s.traps_picked == 1 and s.in_context == 1 and not s.abstained
    empty = score_answer([], [], [], [], [])
    assert empty.abstained and math.isnan(empty.precision) and math.isnan(empty.recall) and math.isnan(empty.f1)
    wrong = score_answer(["R-009"], ["R-001"], [], [], [])
    assert wrong.f1 == 0.0
    silent = score_answer([], ["R-001"], [], [], [])
    assert silent.f1 == 0.0 and math.isnan(silent.precision) and silent.recall == 0.0


def test_model_saying_not_all_conditions_is_cut():
    ctx = build_context(CHUNKS, RESUMES)
    two = ["analyst job", "uses Tableau"]
    both = Candidate(resume="R-001", evidence=[Quote(line=1, quote="Data Analyst"),
                                               Quote(line=2, quote="Tableau")], reason="both", meets_all=True)
    half = Candidate(resume="R-002", evidence=[Quote(line=2, quote="Clerk")], reason="one of two", meets_all=True)
    said_no = Candidate(resume="R-001", evidence=[Quote(line=1, quote="Data Analyst"), Quote(line=2, quote="Tableau")],
                        reason="model doubts it", meets_all=False)
    a = check_answer(LLMAnswer(conditions=two, candidates=[half, both]), ctx, RESUMES)
    assert a.resumes == ("R-002", "R-001")        # answer-v3: one line may show both; the model decides
    a = check_answer(LLMAnswer(conditions=two, candidates=[said_no]), ctx, RESUMES)
    assert a.resumes == () and a.check["candidate:model_says_not_all"] == 1
