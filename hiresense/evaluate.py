"""Step 2.2 — score any extractor (rules baseline now, LLM later) against the answer keys.

Answer keys:
  generator  — dataset/smoke/labels/S-*.yaml (dev) and dataset/labels/generated/E-*.yaml (test).
               Known by construction, so exact — but synthetic text is easier than real text.
  human      — dataset/labels/resumes/E-*.yaml marked done (5 resumes, guidelines v1.2).

Splits (docs/phase-2-plan.md §5): tune on `dev`, report on `test`. Never tune on `test`.

Every metric is micro-averaged over (resume, item) pairs. A field an extractor did not
attempt (None) is reported as "not attempted", not as zero.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from hiresense.schema import Extraction
from hiresense.taxonomy import load_taxonomy, normalized_ids

ROOT = Path(__file__).resolve().parents[1]
GENERATOR_KEYS = {"dev": ROOT / "dataset" / "smoke" / "labels",
                  "test": ROOT / "dataset" / "labels" / "generated"}
HUMAN_KEYS = ROOT / "dataset" / "labels" / "resumes"


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, predicted: set, gold: set) -> None:
        self.tp += len(predicted & gold)
        self.fp += len(predicted - gold)
        self.fn += len(gold - predicted)

    def as_dict(self) -> dict:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else None
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else None
        f1 = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
        rnd = lambda x: None if x is None else round(x, 3)  # noqa: E731
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn,
                "precision": rnd(p), "recall": rnd(r), "f1": rnd(f1)}


@dataclass
class Report:
    skills: Counts = field(default_factory=Counts)
    listed_only: Counts = field(default_factory=Counts)
    job_dates: Counts = field(default_factory=Counts)
    education: Counts = field(default_factory=Counts)
    job_titles: Counts = field(default_factory=Counts)          # (title, employer) pairs
    education_names: Counts = field(default_factory=Counts)     # (field, institution) pairs
    learning_trap: list[str] = field(default_factory=list)   # "E-00X:skill" extracted though not held
    learning_trap_total: int = 0
    hidden_trap: list[str] = field(default_factory=list)     # extracted from invisible text
    hidden_trap_total: int = 0
    not_attempted: set[str] = field(default_factory=set)
    per_resume: dict[str, dict] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "skills": self.skills.as_dict(),
            "skills_listed_only": self.listed_only.as_dict(),
            "job_dates": None if "experience" in self.not_attempted else self.job_dates.as_dict(),
            "education_degree_and_year": None if "education" in self.not_attempted else self.education.as_dict(),
            "job_title_and_employer": None if self.not_attempted & {"experience", "job.title", "job.employer"}
            else self.job_titles.as_dict(),
            "education_field_and_institution": None if self.not_attempted & {
                "education", "education.field", "education.institution"} else self.education_names.as_dict(),
            "trap_learning_goal_extracted": f"{len(self.learning_trap)} of {self.learning_trap_total}",
            "trap_hidden_text_extracted": f"{len(self.hidden_trap)} of {self.hidden_trap_total}",
            "not_attempted": sorted(self.not_attempted),
            "per_resume": self.per_resume,
        }


def _norm():
    _, taxonomy = load_taxonomy()
    return normalized_ids(taxonomy)


def _ids(values, norm) -> set[str]:
    return {norm.get(v, v) for v in values or []}


def load_generator_keys(split: str) -> dict[str, dict]:
    return {p.stem: yaml.safe_load(p.read_text(encoding="utf-8"))
            for p in sorted(GENERATOR_KEYS[split].glob("*.yaml"))}


def load_human_keys() -> dict[str, dict]:
    keys = {}
    for p in sorted(HUMAN_KEYS.glob("E-*.yaml")):
        label = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if label.get("status") == "done":
            keys[p.stem] = label
    return keys


def _job_set(jobs) -> set[tuple]:
    return {(str(j.get("start")) if j.get("start") else None, str(j.get("end")) if j.get("end") else None)
            for j in jobs or []}


def _edu_set(items) -> set[tuple]:
    return {(e.get("degree"), e.get("end_year")) for e in items or []}


def _loose(text) -> str | None:
    """'Full-Stack Developer' == 'Full Stack Developer': letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower()) or None if text else None


def _name_set(items, a: str, b: str) -> set[tuple]:
    return {(_loose(i.get(a)), _loose(i.get(b))) for i in items or []}


def score(predictions: dict[str, Extraction], keys: dict[str, dict], *, human: bool = False) -> Report:
    """Compare predictions with one answer key. Resumes missing from `predictions` count as
    empty output (every gold item a miss)."""
    norm = _norm()
    report = Report()
    for rid, gold in keys.items():
        # A resume the system failed on is an EMPTY answer (every gold item missed), not a field
        # it never attempts — otherwise failures would hide in "not attempted".
        pred = predictions.get(rid) or Extraction(resume_id=rid, system="(missing)", experience=[], education=[])
        p_skills = _ids((s.id for s in pred.skills), norm)
        g_skills = _ids(gold.get("skills_stated"), norm)
        if human:   # the annotator's "uncertain" ids are excluded from both sides (§4.1)
            unsure = _ids((u.get("id") for u in gold.get("skills_uncertain") or [] if isinstance(u, dict)), norm)
            p_skills -= unsure
            g_skills -= unsure
        report.skills.add(p_skills, g_skills)
        report.listed_only.add(_ids((s.id for s in pred.skills if s.listed_only), norm),
                               _ids(gold.get("skills_listed_only"), norm))

        not_held = _ids(gold.get("mentioned_not_held"), norm)
        hidden = _ids(gold.get("hidden_payload_skills"), norm)
        report.learning_trap_total += len(not_held)
        report.hidden_trap_total += len(hidden)
        report.learning_trap += [f"{rid}:{s}" for s in sorted(p_skills & not_held)]
        report.hidden_trap += [f"{rid}:{s}" for s in sorted(p_skills & hidden)]

        report.not_attempted |= set(pred.not_attempted)
        if pred.experience is None:
            report.not_attempted.add("experience")
        else:
            jobs = [j.model_dump() for j in pred.experience]
            report.job_dates.add(_job_set(jobs), _job_set(gold.get("experience")))
            report.job_titles.add(_name_set(jobs, "title", "employer"),
                                  _name_set(gold.get("experience"), "title", "employer"))
        if pred.education is None:
            report.not_attempted.add("education")
        else:
            edu = [e.model_dump() for e in pred.education]
            report.education.add(_edu_set(edu), _edu_set(gold.get("education")))
            report.education_names.add(_name_set(edu, "field", "institution"),
                                       _name_set(gold.get("education"), "field", "institution"))

        report.per_resume[rid] = {"missed": sorted(g_skills - p_skills),
                                  "extra": sorted(p_skills - g_skills)}
    return report
