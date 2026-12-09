"""Step 4.1 — the RAG corpus generator: honest answer keys and checked bullet sentences. No LLM."""

from __future__ import annotations

import copy
import itertools
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from resumegen import personal_details, validate_identity, validate_profile  # noqa: E402

from hiresense.ragcorpus import (FAMILIES, TemplateWriter, bullet_problems, build_entry,  # noqa: E402
                                 fallback_bullet, sample_identity, sample_profile, write_bullets)
from hiresense.taxonomy import load_taxonomy  # noqa: E402

_, TAX = load_taxonomy()


def written(n: int):
    sk = sample_profile(n, TAX)
    write_bullets(sk, TemplateWriter(TAX), TAX)
    return sk


def test_every_sampled_profile_is_valid():
    for n in range(1, 201):
        validate_profile(written(n).profile, TAX)


def test_sampling_is_deterministic():
    assert sample_profile(17, TAX).profile == sample_profile(17, TAX).profile
    assert sample_profile(17, TAX).profile != sample_profile(18, TAX).profile


def test_traps_are_never_held():
    seen_learning = seen_hidden = 0
    for n in range(1, 201):
        p = written(n).profile
        held = {s["id"] for s in p["skills"] if s.get("id")}
        held |= {s for j in p["experience"] for b in j["bullets"] for s in b["skills"]}
        wanted = {s for g in p.get("learning", []) for s in g["not_held"]}
        hidden = {s for h in p.get("hidden_text", []) for s in h["skills"]}
        assert not (held & wanted) and not (held & hidden) and not (wanted & hidden)
        seen_learning += bool(wanted)
        seen_hidden += bool(hidden)
    assert 30 <= seen_learning <= 90 and 5 <= seen_hidden <= 40


def test_fallback_always_passes():
    pool = sorted({s for f in FAMILIES.values() for s in f.pool})
    for i, s in enumerate(pool):
        assert bullet_problems(fallback_bullet("Engineer", [s], TAX, i), [s], TAX) == [], s
    for i, pair in enumerate(itertools.islice(itertools.combinations(pool, 2), 0, None, 37)):
        assert bullet_problems(fallback_bullet("Engineer", list(pair), TAX, i), list(pair), TAX) == [], pair
    for i in range(3):
        assert bullet_problems(fallback_bullet("Engineer", [], TAX, i), [], TAX) == []


def test_bullet_problems():
    assert bullet_problems("Built Docker images for twelve services in production.", ["docker"], TAX) == []
    assert any("must name Docker" in p for p in bullet_problems("Built images for twelve services.", ["docker"], TAX))
    assert any("must not name Kubernetes" in p
               for p in bullet_problems("Built Docker images and Kubernetes manifests for services.", ["docker"], TAX))
    assert any("past-tense" in p for p in bullet_problems("I built Docker images for twelve services.", ["docker"], TAX))
    assert bullet_problems("Short.", [], TAX)
    title_first = "Data Analyst prepared monthly reports in Power BI for the sales team."
    assert bullet_problems(title_first, ["power_bi"], TAX) == []
    assert any("job title" in p for p in bullet_problems(title_first, ["power_bi"], TAX, "Senior Data Analyst"))
    # Common English words that read like a skill are rejected too ("go", "excel").
    assert bullet_problems("Helped the team go live with the new process on schedule.", [], TAX)


class Scripted:
    """Returns the scripted answers in order, one per call."""
    name = "scripted"

    def __init__(self, answers):
        self.answers, self.requests = list(answers), []

    def write(self, title, requests, feedback, attempt):
        self.requests.append((requests, feedback))
        return self.answers.pop(0)[: len(requests)]


def one_job(skills_per_bullet):
    sk = sample_profile(1, TAX)
    sk = copy.deepcopy(sk)
    sk.profile["experience"] = [{"title": "Engineer", "employer": "X", "start": "2024-01", "end": None,
                                 "bullets": [{"text": None, "skills": s} for s in skills_per_bullet]}]
    return sk


def test_rejected_bullets_are_retried_with_the_reason():
    sk = one_job([["docker"], ["git"]])
    w = Scripted([["Built Docker images for twelve services in production.", "Wrote release notes for the team."],
                  ["Kept the team's Git history clean with weekly reviews."]])
    stats = write_bullets(sk, w, TAX)
    assert [b["text"] for b in sk.profile["experience"][0]["bullets"]] == [
        "Built Docker images for twelve services in production.",
        "Kept the team's Git history clean with weekly reviews."]
    assert (stats.first_try, stats.retried, stats.fallback) == (1, 1, 0)
    assert w.requests[1] == ([["Git"]], [["must name Git"]])            # only the failed one, with the reason


def test_fallback_after_the_last_attempt():
    sk = one_job([["docker"]])
    stats = write_bullets(sk, Scripted([["nothing useful"]] * 4), TAX, attempts=4)
    assert stats.fallback == 1 and "Docker" in sk.profile["experience"][0]["bullets"][0]["text"]


def test_identities_are_valid_unique_and_print_what_they_hold():
    used, names = set(), []
    placements = set()
    for n in range(1, 151):
        sk = sample_profile(n, TAX)
        ident, placement = sample_identity(n, sk, used)
        validate_identity(ident)
        names.append((ident["given_name"], ident["family_name"]))
        placements.add(placement)
        if placement != "none":
            assert personal_details(ident)
        entry = build_entry(n, sk, ident, placement)
        assert entry["template"] in {"T1", "T2", "T3"}
    assert len(set(names)) == len(names) and placements == {"none", "header", "section"}
