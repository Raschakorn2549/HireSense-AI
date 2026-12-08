"""Step 2.2 — the rules baseline. No model, no learning: the line the LLM must beat.

Skills  : taxonomy matching, longest match first, ambiguous forms only with context
          (hiresense.taxonomy.find_mentions). Identity sections and hidden text are never read.
Jobs    : date ranges ("Apr 2023 – Present", "01/2019 to 05/2019") in the experience section.
          Title and employer are NOT attempted — they depend on layout.
Education: degree level from the degree's abbreviation or name, end year from the same
          block. Field and institution are NOT attempted.

Two versions:
  rules-v1 — no idea of intent: "eager to learn Rust" yields `rust`.
  rules-v2 — drops skills that follow an intent cue ("currently learning", "interested in",
             "no experience with") up to the end of that sentence, even across a line wrap.
             The cue list comes from the decision table in docs/03-annotation-guidelines.md §4.3
             and the dev set. ⚠️ The test set's trap sentences had already been seen while
             analysing rules-v1, so v2's trap score on `test` is not a clean held-out number.
v2 is the baseline the LLM must beat: a weak baseline flatters any model.
"""

from __future__ import annotations

import re

from hiresense.pdf_text import IDENTITY_SECTIONS, ResumeText
from hiresense.schema import Education, Extraction, Job, Skill
from hiresense.taxonomy import Mention, find_mentions

SYSTEM = "rules-v2"
SYSTEMS = ("rules-v1", "rules-v2")

_INTENT_CUES = re.compile("|".join([
    r"\b(?:currently|now|still)\s+learning\b",
    r"\b(?:eager|keen|want(?:ing)?|hop(?:e|ing)|plan(?:ning)?|aim(?:ing)?|looking forward)\s+to\s+learn\b",
    r"\blearning goals?\b",
    r"\binterested in\b",
    r"\b(?:no|without|lack of|little)\b[^.;]{0,30}?\bexperience\s+(?:with|in|using)\b",
    r"\bnot\s+(?:yet\s+)?(?:used|familiar with)\b",
    r"\bnever\s+used\b",
]), re.I)
_SENTENCE_END = re.compile(r"[.;!?](?:\s|$)")

# Mentions here are self-description, not evidence of use (guidelines v2.0 §4.3).
_LISTING_SECTIONS = frozenset({"skills", "summary"})

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_POINT = rf"(?:{_MONTH}\s+\d{{4}}|\d{{1,2}}/\d{{4}}|\d{{4}})"
_OPEN = r"(?:present|current|now|today|ongoing)"
_RANGE = re.compile(rf"(?<![\w/])({_POINT})\s*(?:–|—|-|to)\s*({_POINT}|{_OPEN})(?![\w/])", re.I)

_DEGREES = [   # first match wins, so the longer names come first
    ("phd", r"ph\.?\s?d\.?|doctor of|doctorate"),
    ("master", r"master'?s?\b|m\.?\s?sc\.?|m\.?\s?eng\.?|m\.?\s?ed\.?|m\.?\s?a\.(?=\s)|mba\b|m\.?b\.?a\."),
    ("bachelor", r"bachelor'?s?\b|b\.?\s?sc\.?|b\.?\s?eng\.?|b\.?\s?ed\.?|b\.?\s?acc\.?|b\.?\s?a\.(?=\s)|b\.?\s?b\.?\s?a\.?|b\.?\s?s\.(?=\s)|b\.?\s?tech\.?|b\.?\s?com\.?"),
    ("vocational", r"vocational|associate'?s? degree|associate of|diploma in"),
    ("high_school", r"high school|secondary school|ged\b"),
]
_DEGREE_RES = [(level, re.compile(rf"(?<![a-z]){pattern}", re.I)) for level, pattern in _DEGREES]
_YEAR = re.compile(r"(?<!\d)(19[5-9]\d|20[0-4]\d)(?!\d)")
_EXPECTED = re.compile(r"\bexpected\b|\bexp\.\s|\banticipated\b", re.I)


# Capital-letter abbreviations the patterns above miss: "BS", "B.S," (no space after the dot),
# "MS", "M.S", "M.A", "BSBA", "AAS". Found on Kaggle after step 3.0's test run (findings #43):
# the evidence check cleared right degree levels because it could not read them. Upper case
# only, so "ms" and "bs" inside words never match. Bare "MA" is left out: it is also
# Massachusetts ("Boston, MA"). Used by degree_level (the evidence check) only, so rules-v2's
# own education reading is unchanged.
_ABBREVIATIONS = [
    ("master", r"M\.?S\.?|M\.A\.?"),
    ("bachelor", r"BSBA|B\.?S\.?|B\.?A\.?"),
    ("vocational", r"A\.?A\.?S\.?"),
]
_ABBREVIATION_RES = [(level, re.compile(rf"(?<![A-Za-z.]){pattern}(?![A-Za-z])"))
                     for level, pattern in _ABBREVIATIONS]


def degree_level(text: str) -> str | None:
    """The degree level a piece of text names ("B.Eng." -> bachelor, "BS in ..." -> bachelor),
    or None."""
    return (next((level for level, rx in _DEGREE_RES if rx.search(text)), None)
            or next((level for level, rx in _ABBREVIATION_RES if rx.search(text)), None))


MONTH_NUMBERS = _MONTHS


def parse_date(text: str) -> str | None:
    """'2023-4' / '2023-04' / 'Apr 2023' / '04/2023' -> '2023-04' · '2019' -> '2019' · else None."""
    if m := re.fullmatch(r"\s*(\d{4})-(\d{1,2})\s*", text):
        return f"{m.group(1)}-{int(m.group(2)):02d}" if 1 <= int(m.group(2)) <= 12 else None
    return _point(text)


def _point(text: str) -> str | None:
    """'Apr 2023' -> '2023-04' · '05/2019' -> '2019-05' · '2019' -> '2019' (year only)."""
    text = text.strip().lower()
    if m := re.fullmatch(rf"({_MONTH})\s+(\d{{4}})", text):
        return f"{m.group(2)}-{_MONTHS[m.group(1)[:3]]:02d}"
    if m := re.fullmatch(r"(\d{1,2})/(\d{4})", text):
        return f"{m.group(2)}-{int(m.group(1)):02d}" if 1 <= int(m.group(1)) <= 12 else None
    if re.fullmatch(r"\d{4}", text):
        return text
    return None


def _intent_ranges(text: str, open_from_previous: bool) -> tuple[list[tuple[int, int]], bool]:
    """Character ranges of `text` that sit inside an intent clause, and whether a clause is
    still open at the end of the line (the sentence wraps onto the next line)."""
    ranges: list[tuple[int, int]] = []
    still_open = False
    starts = ([0] if open_from_previous else []) + [m.end() for m in _INTENT_CUES.finditer(text)]
    for start in starts:
        end = _SENTENCE_END.search(text, start)
        if end is None:
            ranges.append((start, len(text)))
            still_open = True
        else:
            ranges.append((start, end.start()))
    return ranges, still_open


def _mentions(resume: ResumeText, taxonomy: dict[str, dict], intent: bool):
    """(line, mention) pairs outside identity sections; with `intent`, mentions inside an
    intent clause are left out."""
    carry, section = False, None
    for line in resume.lines:
        if line.section in IDENTITY_SECTIONS:
            continue
        if line.section != section:
            carry, section = False, line.section
        found: list[Mention] = find_mentions(line.text, taxonomy, line.section)
        if intent:
            ranges, carry = _intent_ranges(line.text, carry)
            found = [m for m in found if not any(a <= m.start < b for a, b in ranges)]
        for mention in found:
            yield line, mention


def extract_skills(resume: ResumeText, taxonomy: dict[str, dict], intent: bool = True) -> list[Skill]:
    lines: dict[str, list[int]] = {}
    sections: dict[str, set[str]] = {}
    for line, mention in _mentions(resume, taxonomy, intent):
        lines.setdefault(mention.skill, [])
        if line.no not in lines[mention.skill]:
            lines[mention.skill].append(line.no)
        sections.setdefault(mention.skill, set()).add(line.section)
    return [Skill(id=sid, lines=nos, listed_only=sections[sid] <= _LISTING_SECTIONS)
            for sid, nos in sorted(lines.items())]


def extract_jobs(resume: ResumeText) -> list[Job]:
    jobs = []
    for line in resume.lines:
        if line.section != "experience":
            continue
        for m in _RANGE.finditer(line.text):
            start = _point(m.group(1))
            if start is None:
                continue
            open_ended = re.fullmatch(_OPEN, m.group(2).strip(), re.I) is not None
            jobs.append(Job(start=start, end=None if open_ended else _point(m.group(2)),
                            current=open_ended, lines=[line.no]))
    return jobs


def extract_education(resume: ResumeText) -> list[Education]:
    """A degree line opens a block; the block's first year (same line or the next lines,
    up to the next degree line) is the end year."""
    found: list[Education] = []
    block: dict | None = None
    for line in resume.lines:
        if line.section != "education":
            continue
        level = next((lvl for lvl, rx in _DEGREE_RES if rx.search(line.text)), None)
        if level is not None:
            if block:
                found.append(Education(**block))
            block = {"degree": level, "end_year": None, "expected": False, "lines": [line.no]}
        elif block is None:
            continue
        else:
            block["lines"].append(line.no)
        if block["end_year"] is None and (years := _YEAR.findall(line.text)):
            block["end_year"] = int(years[-1])   # "2016 – 2020" -> 2020
        if _EXPECTED.search(line.text):
            block["expected"] = True
    if block:
        found.append(Education(**block))
    return found


def extract(resume: ResumeText, resume_id: str, taxonomy: dict[str, dict],
            system: str = SYSTEM) -> Extraction:
    if system not in SYSTEMS:
        raise ValueError(f"unknown baseline {system!r}; choose from {SYSTEMS}")
    return Extraction(resume_id=resume_id, system=system,
                      not_attempted=["job.title", "job.employer", "education.field", "education.institution"],
                      skills=extract_skills(resume, taxonomy, intent=system != "rules-v1"),
                      experience=extract_jobs(resume),
                      education=extract_education(resume))
