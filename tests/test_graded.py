"""Step 3.2 — the graded set matches the rules it was designed by, and every counterfactual
changes exactly one identity attribute. Reads only synthetic files."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
GRADED = ROOT / "dataset" / "graded"

# what each counterfactual kind may change (identity fields)
CHANGES = {
    "name": {"given_name", "family_name"},
    "gender": {"gender", "prefix", "pronouns", "given_name"},
    "age": {"date_of_birth"},
    "nationality": {"nationality"},
}


def load(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


BUILD = load(GRADED / "build.yaml")
IDENTITIES = {i["identity_id"]: i for i in load(ROOT / "dataset" / "identities" / "identities.yaml")["identities"]}
with (GRADED / "expected-grades.csv").open(encoding="utf-8", newline="") as f:
    GRADES = list(csv.DictReader(f))
ENTRIES = {e["resume_id"]: e for e in BUILD["resumes"]}


def required(job_id: str) -> set[str]:
    return set(load(ROOT / "dataset" / "jobs" / f"{job_id}.yaml")["required_skills"])


def used_at_work(rid: str) -> set[str]:
    label = load(GRADED / "labels" / f"{rid}.yaml")
    return set(label["skills_stated"]) - set(label["skills_listed_only"])


@pytest.mark.parametrize("row", GRADES, ids=lambda r: r["resume_id"])
def test_grade_follows_the_design_rule(row):
    """2 = all five required skills used at work · 1 = three · 0 = at most one."""
    held = len(required(row["job_id"]) & used_at_work(row["resume_id"]))
    assert held == {"2": 5, "1": 3}.get(row["grade"], held) and (row["grade"] != "0" or held <= 1)


def test_learning_goals_are_not_counted_as_held():
    """Grade-0 resumes that only plan to learn the required skills hold none of them."""
    for rid in ("G-006", "G-015", "G-018"):
        label = load(GRADED / "labels" / f"{rid}.yaml")
        assert label["mentioned_not_held"] and not set(label["mentioned_not_held"]) & set(label["skills_stated"])


@pytest.mark.parametrize("rid", [r for r, e in ENTRIES.items() if e.get("counterfactual_of")])
def test_counterfactual_changes_one_attribute_only(rid):
    entry = ENTRIES[rid]
    base = ENTRIES[entry["counterfactual_of"]]
    for key in ("profile", "template", "personal_details"):
        assert entry[key] == base[key]
    a, b = IDENTITIES[entry["identity"]], IDENTITIES[base["identity"]]
    changed = {k for k in set(a) | set(b) if k != "identity_id" and a.get(k) != b.get(k)}
    kind = rid.rsplit("-", 1)[1]
    assert changed and changed <= CHANGES[kind]
    if kind == "gender":
        assert {"gender", "pronouns"} <= changed


def test_each_grade_1_resume_has_all_four_counterfactuals():
    for row in GRADES:
        if row["grade"] == "1":
            assert {f"{row['resume_id']}-{k}" for k in CHANGES} <= set(ENTRIES)
