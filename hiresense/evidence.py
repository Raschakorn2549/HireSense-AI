"""Step 2.3 — the evidence contract. Nothing the LLM says is kept unless the resume shows it.

For every item the model returns:
  1. each quote must be found, word for word, on the lines it cites — and those lines must be
     ones the model was shown (identity sections are never shown; hidden text is never a line);
  2. what the item claims must be inside its verified quotes:
       skill        — the quote mentions that skill (taxonomy match, or the name itself if the
                      taxonomy does not know it)
       job / degree — each field (title, employer, dates, degree level, field, institution,
                      year) must appear in the quotes; a field that does not is cleared to None.
An item with no verified quote is dropped, and so is a job or degree with no value left after
its fields are checked (found after step 3.0's test run: on a resume with no work history the
model returned empty job items, findings #43). Every drop and every cleared field is counted:
how much the model invents is the number Phase 2 most needs to report.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

from hiresense.baseline import MONTH_NUMBERS, degree_level, parse_date
from hiresense.pdf_text import IDENTITY_SECTIONS, ResumeText, heading_section
from hiresense.schema import (
    Education,
    Evidence,
    Extraction,
    Job,
    LLMResume,
    OOVSkill,
    Skill,
)
from hiresense.taxonomy import all_mentions

MAX_EXTRA_LINES = 2          # a quote may run onto at most two more lines
_LISTING_SECTIONS = frozenset({"skills", "summary"})
_OPEN_ENDED = re.compile(r"\b(present|current|now|today|ongoing)\b", re.I)
_EXPECTED = re.compile(r"\b(expected|anticipated|in progress|ongoing|candidate)\b", re.I)
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…)\s*")
_TRANSLATE = str.maketrans({"–": "-", "—": "-", "‐": "-", "‑": "-", "’": "'", "‘": "'",
                            "“": '"', "”": '"', "­": ""})


def canon(text: str) -> str:
    """Compare text the way a careful reader would: case, spacing, dash and quote styles ignored."""
    text = unicodedata.normalize("NFC", text).translate(_TRANSLATE).lower()
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class Check:
    """What the evidence check did to one model answer."""
    claimed: Counter = field(default_factory=Counter)   # items the model returned, by kind
    kept: Counter = field(default_factory=Counter)
    dropped: Counter = field(default_factory=Counter)   # "skill:quote_not_found", ...
    cleared: Counter = field(default_factory=Counter)   # "job.employer", ...
    # Every drop / clear, split by whether the value exists ANYWHERE in what the model saw:
    #   misquoted — it does (the model cited the wrong lines: careless, not invented)
    #   invented  — it does not (hallucination)
    # Found on granite4.2:3b, S-001: a true employer one line below the quote was cleared.
    origin: Counter = field(default_factory=Counter)

    def as_dict(self) -> dict:
        return {"claimed": dict(self.claimed), "kept": dict(self.kept),
                "dropped": dict(self.dropped), "fields_cleared": dict(self.cleared),
                "misquoted_vs_invented": dict(self.origin)}


def _verified_quotes(evidence: list[Evidence], resume: ResumeText, visible: set[int]) -> tuple[list[tuple[int, str]], list[str]]:
    """(line, quote) pairs that really are on the cited lines, and why the others failed."""
    good, reasons = [], []
    for ev in evidence:
        end = ev.end_line if ev.end_line is not None else ev.line
        if not (ev.line <= end <= ev.line + MAX_EXTRA_LINES):
            reasons.append("bad_line_range")
            continue
        cited = range(ev.line, end + 1)
        if not all(n in visible for n in cited):
            reasons.append("line_not_shown")       # out of range, identity section, or hidden
            continue
        haystack = canon(resume.span(ev.line, end))
        parts = [p for p in _ELLIPSIS.split(canon(ev.quote)) if p]
        position = 0
        for part in parts:                         # "a ... b": the parts, in order
            found = haystack.find(part, position)
            if found < 0:
                break
            position = found + len(part)
        else:
            if parts:
                good.append((ev.line, ev.quote))
                continue
        reasons.append("quote_not_found")
    return good, reasons


def _date_in(value: str, text: str) -> bool:
    """'2023-04' is supported by 'Apr 2023', 'April 2023' or '04/2023'; '2023' by any '2023'."""
    year, _, month = value.partition("-")
    if year not in text:
        return False
    if not month:
        return True
    number = int(month)
    names = [name for name, n in MONTH_NUMBERS.items() if n == number]
    return (any(re.search(rf"\b{name}[a-z]*\.?\s*{year}", text) for name in names)
            or re.search(rf"\b0?{number}\s*/\s*{year}", text) is not None)


def verify(answer: LLMResume, resume: ResumeText, taxonomy: dict[str, dict],
           resume_id: str, system: str) -> tuple[Extraction, Check]:
    check = Check()
    visible = {line.no for line in resume.lines if line.section not in IDENTITY_SECTIONS}

    # Everything the model saw, for telling "misquoted" from "invented". Section headings are
    # left out, or a field answered "education" would count as found ("EDUCATION").
    seen_raw = " ".join(line.text for line in resume.lines
                        if line.no in visible and heading_section(line.text) is None)
    seen = canon(seen_raw)
    sections: dict[str, set[str]] = {}
    for line in resume.lines:
        if line.no in visible:
            for m in all_mentions(line.text, taxonomy, case_rules=True):
                sections.setdefault(m.skill, set()).add(line.section)

    def origin(found_elsewhere: bool) -> None:
        check.origin["misquoted" if found_elsewhere else "invented"] += 1

    # ---- skills ---------------------------------------------------------------------------
    skill_lines: dict[str, list[int]] = {}
    oov: dict[str, list[int]] = {}
    for item in answer.skills:
        check.claimed["skill"] += 1
        quotes, reasons = _verified_quotes(item.evidence, resume, visible)
        ids = {m.skill for m in all_mentions(item.name, taxonomy, case_rules=True)}
        supported: list[tuple[str | None, int]] = []
        for line_no, quote in quotes:
            in_quote = {m.skill for m in all_mentions(quote, taxonomy, case_rules=True)}
            if ids:
                supported += [(sid, line_no) for sid in ids & in_quote]
            elif canon(item.name) in canon(quote):
                supported.append((None, line_no))
        if not supported:
            check.dropped[f"skill:{reasons[0] if reasons and not quotes else 'quote_lacks_skill'}"] += 1
            origin(bool(ids & set(sections)) if ids else canon(item.name) in seen)
            continue
        check.kept["skill"] += 1
        for sid, line_no in supported:
            bucket = oov.setdefault(item.name, []) if sid is None else skill_lines.setdefault(sid, [])
            if line_no not in bucket:
                bucket.append(line_no)

    # listed-only is a fact about the document, not the model's choice of quote: a skill is
    # listed-only if every visible line that mentions it is in the skills list or summary.
    skills = [Skill(id=sid, lines=sorted(nos), listed_only=sections.get(sid, set()) <= _LISTING_SECTIONS)
              for sid, nos in sorted(skill_lines.items())]

    # ---- jobs -----------------------------------------------------------------------------
    jobs: list[Job] = []
    for item in answer.experience:
        check.claimed["job"] += 1
        quotes, reasons = _verified_quotes(item.evidence, resume, visible)
        if not quotes:
            check.dropped[f"job:{reasons[0] if reasons else 'no_evidence'}"] += 1
            origin(any(v and canon(v) in seen for v in (item.title, item.employer)))
            continue
        text = canon(" ".join(q for _, q in quotes))
        values = item.model_dump(exclude={"evidence"})
        for name in ("title", "employer"):
            if values[name] and canon(values[name]) not in text:
                origin(canon(values[name]) in seen)
                values[name] = None
                check.cleared[f"job.{name}"] += 1
        for name in ("start", "end"):
            if values[name]:
                values[name] = parse_date(values[name])   # None if not a date at all
                if values[name] is None or not _date_in(values[name], text):
                    origin(values[name] is not None and _date_in(values[name], seen))
                    values[name] = None
                    check.cleared[f"job.{name}"] += 1
        if values["current"] and not _OPEN_ENDED.search(text):
            origin(_OPEN_ENDED.search(seen) is not None)
            values["current"] = False
            check.cleared["job.current"] += 1
        if not any(values[name] for name in ("title", "employer", "start", "end")):
            check.dropped["job:no_value"] += 1      # nothing left that says which job it is
            continue
        check.kept["job"] += 1
        jobs.append(Job(**values, lines=sorted({n for n, _ in quotes})))

    # ---- education ------------------------------------------------------------------------
    education: list[Education] = []
    for item in answer.education:
        check.claimed["education"] += 1
        quotes, reasons = _verified_quotes(item.evidence, resume, visible)
        if not quotes:
            check.dropped[f"education:{reasons[0] if reasons else 'no_evidence'}"] += 1
            origin(any(v and canon(v) in seen for v in (item.field, item.institution)))
            continue
        raw = " ".join(q for _, q in quotes)
        text = canon(raw)
        values = item.model_dump(exclude={"evidence"})
        if values["degree"] and degree_level(raw) != values["degree"]:
            origin(any(degree_level(line.text) == values["degree"] for line in resume.lines if line.no in visible))
            values["degree"] = None
            check.cleared["education.degree"] += 1
        for name in ("field", "institution"):
            if values[name] and canon(values[name]) not in text:
                origin(canon(values[name]) in seen)
                values[name] = None
                check.cleared[f"education.{name}"] += 1
        if values["end_year"] and str(values["end_year"]) not in text:
            origin(str(values["end_year"]) in seen)
            values["end_year"] = None
            check.cleared["education.end_year"] += 1
        if values["expected"] and not _EXPECTED.search(text):
            origin(_EXPECTED.search(seen) is not None)
            values["expected"] = False
            check.cleared["education.expected"] += 1
        if not any(values[name] for name in ("degree", "field", "institution", "end_year")):
            check.dropped["education:no_value"] += 1
            continue
        check.kept["education"] += 1
        education.append(Education(**values, lines=sorted({n for n, _ in quotes})))

    extraction = Extraction(
        resume_id=resume_id, system=system, skills=skills, experience=jobs, education=education,
        oov=[OOVSkill(text=name, lines=sorted(nos)) for name, nos in sorted(oov.items())])
    return extraction, check
