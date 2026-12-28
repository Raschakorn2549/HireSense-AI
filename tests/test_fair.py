"""Step 6.10 — finding a sex or an age in a posting. By rules, no model."""

from __future__ import annotations

import pytest

from hiresense.agent_tools import load_jobs
from hiresense.fair import personal, without_ages
from hiresense.screen import read_posting
from hiresense.taxonomy import load_taxonomy


@pytest.mark.parametrize("line, kinds", [
    ("- เพศชาย อายุ 22-35 ปี", ["sex", "age"]), ("เพศชาย/หญิง อายุไม่เกิน 35 ปี", ["age"]), ("รับสมัครหญิง 2 คน", ["sex"]),
    ("อายุ 25 ปีขึ้นไป", ["age"]), ("Female only, age 25-35", ["sex", "age"]), ("Under 35 years old", ["age"]),
    ("Gender: Male", ["sex"]), ("Maximum age 35", ["age"]), ("Must be 25 to 35 years old", ["age"])])
def test_a_posting_that_asks_for_a_sex_or_an_age(line, kinds):
    assert [(p.kind, p.text) for p in personal(f"Requirements\n{line}\n- SQL")] == [(k, line) for k in kinds]


@pytest.mark.parametrize("line", [
    "ไม่จำกัดเพศ อายุ 18 ปีขึ้นไป", "เพศชายต้องผ่านการเกณฑ์ทหาร", "อายุงาน 10 ปีขึ้นไป", "Male or female", "At least 18 years old",
    "We hire regardless of age, gender or religion", "10+ years of experience", "We are a 20 year old company",
    "Women are welcome to apply", "Manage 25 people aged care homes", "ประสบการณ์ 2-3 ปี"])
def test_lines_that_ask_for_neither(line):
    assert personal(line) == ()


def test_our_own_postings_ask_for_neither():
    assert not any(personal(j.text) for j in load_jobs().values())


def test_an_age_is_not_years_of_experience():
    assert without_ages("อายุ 22-35 ปี ประสบการณ์ 2 ปี").split() == ["ประสบการณ์", "2", "ปี"]
    got = read_posting("คุณสมบัติ\n- อายุ 22-35 ปี\n- ประสบการณ์ 2 ปีขึ้นไป\n- SQL", load_taxonomy()[1])
    assert (got.min_years, got.max_years) == (2.0, None)
