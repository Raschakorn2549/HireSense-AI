"""Step 4.2 — question generation: answers follow the key, traps are real traps, splits never share a skill."""

from __future__ import annotations

from collections import Counter

import pytest

from hiresense.questions import (QUOTAS, Facts, answers_for, assign_splits, checked_descriptions, generate,
                                 load_corpus, read_jsonl, RAG)
from hiresense.taxonomy import find_skills, load_taxonomy

_, TAX = load_taxonomy()


def facts(rid, at_work=(), listed=(), learning=(), hidden=(), titles=("Data Engineer",),
          degrees=(("bachelor", "Statistics"),), certs=()):
    return Facts(rid, frozenset(at_work), frozenset(set(at_work) | set(listed)), frozenset(learning),
                 frozenset(hidden), frozenset(titles), frozenset(degrees), frozenset(certs))


TOY = [
    facts("R-1", at_work=["docker", "python"], titles=["Data Engineer"]),
    facts("R-2", at_work=["python"], listed=["docker"], titles=["Data Engineer"]),
    facts("R-3", at_work=["sql"], learning=["docker"], titles=["Data Engineer"]),
    facts("R-4", at_work=["sql"], hidden=["kafka"], titles=["Data Engineer"]),
]


def by_conditions(questions):
    return {str(sorted(q.conditions.items())): q for q in questions if q.wording == "name"}


def test_toy_answers_traps_and_near_misses():
    qs = generate(TOY, TAX)
    for q in qs:
        assert answers_for(q.conditions, TOY) == q.answers
        assert not set(q.traps) & set(q.answers) and not set(q.near_miss) & set(q.answers)
    work = [q for q in qs if q.conditions == {"skill": "docker", "at_work": True}]
    if work:                                       # docker may land in either split; it is generated once
        assert work[0].answers == ["R-1"] and work[0].near_miss == ["R-2"] and work[0].traps == ["R-3"]
    kafka = [q for q in qs if q.conditions.get("skill") == "kafka" and "title" not in q.conditions]
    assert kafka and kafka[0].kind == "trap_hidden" and kafka[0].answers == [] and kafka[0].traps == ["R-4"]


def test_no_question_twice():
    qs = generate(TOY, TAX)
    keys = Counter((str(sorted(q.conditions.items())), q.wording) for q in qs)
    assert max(keys.values()) == 1


def test_split_assignment_is_half_and_seeded():
    s = assign_splits([f"k{i}" for i in range(10)], "x")
    assert Counter(s.values()) == {"dev": 5, "test": 5} and s == assign_splits([f"k{i}" for i in range(9, -1, -1)], "x")


def test_descriptions_never_name_a_skill():
    d = checked_descriptions(TAX)
    assert len(d) >= 25 and all(not find_skills(text, TAX) for text in d.values())


@pytest.mark.skipif(not (RAG / "questions.jsonl").exists(), reason="corpus questions not generated")
def test_committed_questions_match_the_corpus():
    corpus = load_corpus()
    stored = read_jsonl()
    assert [q.__dict__ for q in generate(corpus, TAX)] == [q.__dict__ for q in stored]
    for q in stored:
        assert answers_for(q.conditions, corpus) == q.answers
    skills = {split: {s for q in stored if q.split == split
                      for s in [q.conditions.get("skill"), *q.conditions.get("skills", [])] if s}
              for split in ("dev", "test")}
    assert not skills["dev"] & skills["test"]
    kinds = {(q.kind, q.split) for q in stored}
    assert all((k, sp) in kinds for k in QUOTAS for sp in ("dev", "test"))
    for q in stored:
        if q.kind.startswith("trap"):
            assert q.traps
        if q.kind == "none":
            assert q.answers == []
        if q.kind not in {"many", "none"} and not q.kind.startswith("trap"):
            assert 1 <= len(q.answers) <= 5
