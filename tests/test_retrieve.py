"""Step 4.4 — fusion and the retrieval measures, on hand-made rankings."""

from __future__ import annotations

import math

import pytest

from hiresense.questions import Question
from hiresense.retrieve import Rrf, mean, resume_order, score


class Fixed:
    def __init__(self, name, ids):
        self.name, self.ids = name, ids

    def search(self, question, k):
        return self.ids[:k]


def q(answers, traps=()):
    return Question("q1", "dev", "two_skills", "name", "?", {}, list(answers), list(traps))


def test_rrf_rewards_agreement_and_is_deterministic():
    a = Fixed("a", ["X#1", "Y#1", "Z#1"])
    b = Fixed("b", ["Y#1", "W#1", "X#1"])
    fused = Rrf([a, b]).search("?", 4)
    assert fused[0] == "Y#1"                    # 1/61+1/62 beats 1/61+1/63
    assert fused[:2] == ["Y#1", "X#1"] and set(fused) == {"X#1", "Y#1", "Z#1", "W#1"}
    assert Rrf([a, b]).name == "rrf(a+b)"
    tie = Rrf([Fixed("c", ["B#1"]), Fixed("d", ["A#1"])]).search("?", 2)
    assert tie == ["A#1", "B#1"]                # equal scores: by id


def test_resume_counted_once():
    assert resume_order(["R-2#s01", "R-1#s03", "R-2#s02", "R-3#w01"]) == ["R-2", "R-1", "R-3"]


def test_recall_mrr_ndcg_traps():
    s = score(q(["R-1", "R-2"], traps=["R-9"]), ["R-9#s1", "R-1#s1", "R-1#s2", "R-5#s1", "R-2#s1"], ks=(2, 5))
    assert s.recall == {2: 0.5, 5: 1.0}
    assert s.rr == pytest.approx(1 / 2)
    assert s.traps_in == {2: 1, 5: 1} and s.found[2] == ("R-1",)
    # resumes in first-chunk order: R-9, R-1, R-5, R-2 -> hits at positions 2 and 4
    assert s.ndcg10 == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3)))


def test_no_answers_gives_nan_not_zero():
    s = score(q([]), ["R-1#s1"], ks=(10,))
    assert math.isnan(s.recall[10]) and math.isnan(s.rr)
    assert mean([1.0, math.nan, 0.0]) == 0.5 and math.isnan(mean([math.nan]))
