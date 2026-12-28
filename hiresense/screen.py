"""Step 6.7 — what HR checks first, by rules: who this is, and which requirements the resume shows.

    card(raw resume)          name, newest title, months worked, degrees, skills — with their lines
    check(card, requirements) one row per requirement: met, only listed, or not found
    read_posting(text)        the requirements a job posting states, for HR to correct

The 12 points of Phase 3's judge gave reasons that other lines of the same resume contradicted
(docs/review-web.md §3.2). Here every row is something code found on a line, or says "not found".
"Not found" is about the text, not about the person: the page says so.

The name is read from the raw text and is for people only: nothing here goes to a model.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from hiresense.baseline import _ABBREVIATION_RES, _DEGREES, _MONTH, _OPEN, _RANGE, _point
from hiresense.fair import without_ages
from hiresense.find import Term, Use, best, term_uses, uses
from hiresense.judge import private_view
from hiresense.match import DEGREE_RANK, _month_index
from hiresense.pdf_text import HEADINGS, ResumeText, hanging_heading, heading_section
from hiresense.taxonomy import all_mentions

# ---- one resume ---------------------------------------------------------------------------------

_PREFIX = re.compile(r"^(?:mr|mrs|ms|miss|mx|dr|prof)\b\.?\s*", re.I)
_PRONOUNS = re.compile(r"\s*\((?:he|she|they|ze|xe)\s*/[^)]*\)\s*$", re.I)
_NAME = re.compile(r"[^\W\d_][^\W\d_.'’-]*[.]?(?:[ '’-][^\W\d_][^\W\d_'’-]*[.]?){1,4}")
_SENTENCE = re.compile(r"^\s*[•▪●*]|[.;]\s*$|^[A-Z][\w &]{2,30}:\s")      # a description, not a title
_SHORT_RANGE = re.compile(rf"(?<![\w/])({_MONTH})\s*(?:–|—|-|to)\s*({_MONTH})\s+(\d{{4}})(?![\w/])", re.I)
_ROLE = re.compile(r"\b(?:engineer|developer|programmer|architect|analyst|scientist|researcher|designer|manager|director|"
                   r"president|officer|head|lead|leader|supervisor|coordinator|administrator|admin|assistant|associate|"
                   r"consultant|advisor|specialist|technician|operator|tester|accountant|auditor|nurse|teacher|lecturer|"
                   r"tutor|instructor|trainer|editor|writer|translator|recruiter|representative|executive|clerk|cashier|"
                   r"ambassador|freelancer|volunteer|apprentice|trainee|intern|internship)s?\b", re.I)
SCHOOL = re.compile(r"\b(?:university|institute|college|polytechnic)\b", re.I)
_BAR = re.compile(r"\s*[|·]\s*|\s+[—–]\s+")
_SPLIT = re.compile(r"\s+[—–|·-]\s+|\s*[|·]\s*|,\s+")


@dataclass(frozen=True)
class Span:
    """One job as its dates are written. Line numbers are the PDF's."""
    title: str | None
    start: str
    end: str | None                 # None while current
    current: bool
    line: int


@dataclass(frozen=True)
class Card:
    name: str | None
    spans: tuple[Span, ...]
    degrees: tuple[tuple[str, int], ...]             # (level, line)
    private: ResumeText                              # what may be searched and shown as a quote
    original: dict[int, int] = field(hash=False)     # private line number -> the PDF's
    skills: dict[str, tuple[Use, ...]] = field(hash=False)      # private line numbers

    @property
    def title(self) -> str | None:
        newest = max(self.spans, key=lambda s: (s.current, s.start), default=None)
        return newest.title if newest else None


def read_name(resume: ResumeText) -> str | None:
    """The first line of the header that can be a name. Prefix and pronouns are left out: they
    say nothing HR needs in a list."""
    for line in resume.lines:
        if line.section != "header":
            continue
        text = _PREFIX.sub("", _PRONOUNS.sub("", line.text)).strip()
        if _NAME.fullmatch(text) and text.lower() not in HEADINGS:
            return text.title() if text.isupper() else text
    return None


@dataclass(frozen=True)
class Dates:
    start: str
    end: str | None
    current: bool
    at: tuple[int, int]             # where in the text


def date_ranges(text: str) -> Iterator[Dates]:
    """The ranges the baseline knows, and one whose year is written once: "Apr – Jun 2026"."""
    for m in _RANGE.finditer(text):
        if start := _point(m[1]):
            current = re.fullmatch(_OPEN, m[2].strip(), re.I) is not None
            yield Dates(start, None if current else _point(m[2]), current, m.span())
    for m in _SHORT_RANGE.finditer(text):
        end = _point(f"{m[2]} {m[3]}")
        start = _point(f"{m[1]} {m[3]}")
        if start and end:
            if start > end:                                         # "Nov – Jan 2026" began in 2025
                start = f"{int(m[3]) - 1}{start[4:]}"
            yield Dates(start, end, False, m.span())


def without(text: str, dates: Dates) -> str:
    """The text around the dates: a title, an employer, both or nothing."""
    rest = (text[:dates.at[0]] + " " + text[dates.at[1]:]).strip(" ·|—–-,")
    if rest.count("(") != rest.count(")"):          # "Acme (2021 – 2022)", not "Acme (Thailand)"
        rest = rest.strip("() ·|—–-,")
    return re.sub(r"\(\s*\)", "", rest).strip()


def title_and_employer(text: str) -> tuple[str, str] | None:
    """The two halves of "Acme Co., Ltd. | Software Intern", whichever comes first. None unless
    there are two and exactly one names a role: "Acme | Bangkok" says nothing about the title."""
    parts = [p for p in _BAR.split(text) if p]
    if len(parts) != 2 or max(map(len, parts)) > 80:
        return None
    a, b = parts
    roles = [_ROLE.search(p) is not None for p in parts]
    return None if roles[0] == roles[1] else (a, b) if roles[0] else (b, a)


def _title_in(text: str) -> str:
    if hanging_heading(text) == "experience":
        text = re.sub(r"^(?:\w+ )?(?:Experience|History|Employment)\s+", "", text)
    title = _SPLIT.split(text)[0].strip() if text else ""
    return "" if heading_section(title) or len(title) > 80 else title


_MIXED = re.compile(r"\beducation\b.*\bexperience\b|\bexperience\b.*\beducation\b", re.I)


def _at_school(lines: Sequence, i: int) -> bool:
    """Under a heading for both ("Education & Experience"), dates beside a school and no role are not work."""
    heading = next((x.text for x in reversed(lines[:i + 1]) if heading_section(x.text) == "experience"), "")
    near = [x.text for x in lines[max(i - 2, 0):i + 3] if not heading_section(x.text)]
    return bool(_MIXED.search(heading)) and any(SCHOOL.search(t) for t in near) and not any(
        _ROLE.search(x.text) for x in lines[max(i - 1, 0):i + 2])


def spans(resume: ResumeText) -> tuple[Span, ...]:
    lines = [x for x in resume.lines if x.section == "experience"]
    out = []
    for i, line in enumerate(lines):
        for d in date_ranges(line.text) if not _at_school(lines, i) else ():
            rest = without(line.text, d)
            # As in chunk._job_starts: the title is on this line, or above it when the date line
            # is empty or names the employer ("Acme · Jan 2022 – Present").
            above = not rest or re.search(r"[·|]", line.text) is not None
            title = _title_in(lines[i - 1].text if above and i else "" if above else rest)
            if above and rest and (not title or _SENTENCE.search(lines[i - 1].text)):
                title = _title_in(rest)       # "Ambassador | Acme Dec 2025 – Present" under the last job's text
            if both := title_and_employer(rest):
                title = both[0]
            out.append(Span(title or None, d.start, d.end, d.current, line.no))
    return tuple(out)


# baseline.degree_level guards only the first of each level's spellings against matching inside a
# word: it reads "B.Sc. Multimedia" as a master's ("m.ed"). It stays as measured; here all are
# guarded, on both sides ("Digital Media" is no M.Ed. either).
_LEVELS = [(level, re.compile(rf"(?<![a-z])(?:{pattern})(?![a-z])", re.I)) for level, pattern in _DEGREES] + _ABBREVIATION_RES


def degree_level(text: str) -> str | None:
    return next((level for level, rx in _LEVELS if rx.search(text)), None)


def _degrees(resume: ResumeText) -> tuple[tuple[str, int], ...]:
    found = ((degree_level(x.text), x.no) for x in resume.lines if x.section == "education")
    return tuple((level, no) for level, no in found if level)


def card(resume: ResumeText, taxonomy: dict[str, dict]) -> Card:
    view = private_view(resume)
    return Card(read_name(resume), spans(resume), _degrees(resume), view.resume, view.original, uses(view.resume, taxonomy))


def years(spans: Sequence, today: date) -> float | None:
    """Years with at least one job (overlaps counted once). None: no dates were read.
    Takes anything with start, end and current: spans, or a profile that HR corrected."""
    now, months, read = today.year * 12 + today.month - 1, set(), False
    for s in spans:
        start = _month_index(s.start)
        end = now if s.current else _month_index(s.end)
        if start is not None and end is not None:
            read = True
            months.update(range(start, min(end, now) + 1))
    return round(len(months) / 12, 1) if read else None


def unread_dates(spans: Sequence[Span], used: Sequence[int]) -> list[Span]:
    """Jobs whose dates are on the page but in no job of the profile. A title or an employer may be
    on the line above or below the dates, so a neighbouring line counts as read — unless another
    job's dates are on it."""
    dates = {s.line for s in spans}
    seen = set(used)
    return [s for s in spans if s.line not in seen
            and not any(n in seen and n not in dates for n in (s.line - 1, s.line + 1))]


# ---- a job's requirements ------------------------------------------------------------------------

@dataclass(frozen=True)
class Either:
    """"Power BI or Tableau": one of them is enough."""
    terms: tuple[Term, ...]

    @property
    def name(self) -> str:
        return " or ".join(t.name for t in self.terms)


@dataclass(frozen=True)
class Requirements:
    required: tuple[Term | Either, ...] = ()
    preferred: tuple[Term | Either, ...] = ()
    min_years: float | None = None
    max_years: float | None = None
    min_degree: str | None = None
    fields: tuple[str, ...] = ()                     # shown to HR, not judged


_OR = re.compile(r"\s+or\s+|\s*หรือ\s*", re.I)


def either(terms: Sequence[Term]) -> Term | Either:
    once = tuple(dict.fromkeys(terms))
    return once[0] if len(once) == 1 else Either(once)


def key(t: Term | Either) -> str:
    """How a requirement is stored: taxonomy ids where there is one, else HR's words."""
    return " or ".join(map(key, t.terms)) if isinstance(t, Either) else t.skill or t.name


def term(name: str, taxonomy: dict[str, dict]) -> Term | Either:
    """A skill as HR typed it: the taxonomy's, by id or by any of its names, else the word itself.
    "X or Y" is met by either."""
    name = re.sub(r"\s+", " ", name).strip()
    if len(parts := [p for p in _OR.split(name) if p]) > 1:
        return either([term(p, taxonomy) for p in parts])
    if name in taxonomy:
        return Term(taxonomy[name]["canonical"], name)
    for m in all_mentions(name, taxonomy):
        if (m.start, m.end) == (0, len(name)):
            return Term(taxonomy[m.skill]["canonical"], m.skill)
    return Term(name)


def requirements(spec: dict | None, taxonomy: dict[str, dict]) -> Requirements:
    spec = spec or {}
    exp, edu = spec.get("experience") or {}, spec.get("education") or {}
    return Requirements(tuple(term(s, taxonomy) for s in spec.get("required_skills") or []),
                        tuple(term(s, taxonomy) for s in spec.get("preferred_skills") or []),
                        exp.get("min_years"), exp.get("max_years"), edu.get("min_degree"), tuple(edu.get("fields") or ()))


State = Literal["met", "listed", "learning", "missing", "unknown"]


@dataclass(frozen=True)
class Check:
    kind: Literal["skill", "years", "degree"]
    name: str                                        # the skill; "" for years and degree
    required: bool
    state: State                                     # unknown: nothing on the page to judge it by
    lines: tuple[int, ...] = ()                      # the PDF's
    value: str = ""                                  # years worked, the degree found, or which of "X or Y"


_SKILL_STATE: dict[str | None, State] = {"work": "met", "other": "listed", "learning": "learning", None: "missing"}


def check(c: Card, need: Requirements, today: date, corrected: Sequence | None = None,
          degrees: Sequence[tuple[str, Sequence[int]]] | None = None) -> list[Check]:
    """`corrected`, `degrees`: jobs and degrees HR corrected, instead of what the rules read."""
    out = []
    for terms, required in ((need.required, True), (need.preferred, False)):
        for t in terms:
            options = t.terms if isinstance(t, Either) else (t,)
            each = {o.name: term_uses(o, c.private, c.skills) for o in options}
            found = [u for uses_ in each.values() for u in uses_]
            place = best(found)
            named = ", ".join(n for n, u in each.items() if best(u) == place) if place and len(options) > 1 else ""
            lines = sorted({c.original[u.line] for u in found if u.place == place})
            out.append(Check("skill", t.name, required, _SKILL_STATE[place], tuple(lines[:3]), named))
    if need.min_years:
        jobs = c.spans if corrected is None else corrected
        worked = years(jobs, today)
        lines = tuple(s.line for s in c.spans) if corrected is None else tuple(n for j in corrected for n in j.lines)
        state: State = "unknown" if worked is None else "met" if worked >= need.min_years else "missing"
        out.append(Check("years", "", True, state, lines, "" if worked is None else str(worked)))
    if need.min_degree:
        held = [(lv, (no,)) for lv, no in c.degrees] if degrees is None else list(degrees)
        top = max(held, key=lambda d: DEGREE_RANK[d[0]], default=None)
        state = "unknown" if top is None else "met" if DEGREE_RANK[top[0]] >= DEGREE_RANK[need.min_degree] else "missing"
        out.append(Check("degree", "", True, state, tuple(top[1]) if top else (), top[0] if top else ""))
    return out


def order(checks: Sequence[Check]) -> tuple:
    """Sort key, best first: requirements met, then those only listed, then the preferred ones.
    Not a score: two people with the same key are equal, and are shown by id."""
    must = [c.state for c in checks if c.required]
    nice = [c.state for c in checks if not c.required]
    return -must.count("met") - must.count("listed"), -must.count("met"), -nice.count("met") - nice.count("listed")


# ---- a posting ------------------------------------------------------------------------------------

_NICE = re.compile(r"nice to have|preferred|bonus|a plus|good to have|desirable|advantage|จะพิจารณาเป็นพิเศษ|หากมี", re.I)
_MUST = re.compile(r"requirements?|qualifications?|must have|what you(?:'|’)?ll need|you have|who you are|คุณสมบัติ", re.I)
_YEARS = re.compile(r"(\d{1,2})\s*(?:(?:-|–|to|ถึง)\s*(\d{1,2}))?\s*\+?\s*(?:years?|yrs?|ปี)", re.I)
_THAI_DEGREE = (("phd", "ปริญญาเอก"), ("master", "ปริญญาโท"), ("bachelor", "ปริญญาตรี"), ("vocational", "ปวส"), ("vocational", "ปวช"))


# "Bachelor's degree or higher in Statistics, Economics or a related field": what was studied, up to
# where the line goes on to something else.
_STUDY = re.compile(r"(?:\bdegrees?|\bbachelor\S*|\bmaster\S*|\bph\.?d\.?|\bdiploma|\b[bm]\.?sc\.?)(?=\s)"
                    r"(?:(?!experience|years?|\d)[^.;:]){0,30}?\s(?:in|of)\s+|สาขา(?:วิชา)?\s*", re.I)
_STUDY_END = re.compile(r"[.;()]|\b(?:with|from|plus|preferred|required|strong|solid|good|proficien\w*|experienced?|knowledge|"
                        r"skills?|abilit\w*|familiar\w*|hands-on|fluen\w*|equivalent|minimum|at least)\b|\d|ที่|เทียบเท่า|ประสบการณ์", re.I)
_LIST = re.compile(r"\s*[,/]\s*")
_LIST_OR = re.compile(r"\s*,?\s*(?:\b(?:and/or|or)\b|หรือ)\s*(?:an?\s+)?", re.I)
_LIST_AND = re.compile(r"\s*,?\s*(?:and|และ)\s*", re.I)
_OR_OTHERS = re.compile(r"\s*,?\s*(?:and/or|or)\s+(?:an?\s+)?(?:similar|equivalent|other|another|comparable|related|any)\b", re.I)
_ONE_OF = re.compile(r"\b(?:one|any|either)(?: or more)?(?: of)?(?: the following| these)?\s*:?\s*$", re.I)


def _fields(row: str) -> tuple[int, int, list[str]]:
    """Where a line names fields of study, and which."""
    if not (m := _STUDY.search(row)):
        return 0, 0, []
    stop = _STUDY_END.search(row, m.end())
    end = stop.start() if stop else len(row)
    parts = re.split(r"\s*[,/]\s*|\s+(?:or|and)\b\s*|^(?:or|and)\s+|\s*(?:หรือ|และ)\s*", row[m.end():end])
    names = (re.sub(r"^(?:an?|the)\s+", "", p.split(" in ")[-1].strip(" -–"), flags=re.I) for p in parts)
    return m.end(), end, [n for n in names if 1 < len(n) <= 100 and n.lower() not in ("or", "and")]


def _alternatives(row: str, found: Sequence) -> list[list]:
    """The mentions of a line, those joined by "or" together: "AWS, GCP or Azure" is one requirement,
    "SQL, Python and Excel" are three."""
    out: list[list] = []
    group: list = []
    chosen = one_of = False

    def close() -> None:
        nonlocal group, chosen
        if len(group) > 1 and (chosen or one_of or _OR_OTHERS.match(row, group[-1].end)):
            out.append(group)
        else:
            out.extend([m] for m in group)
        group, chosen = [], False
    for m in found:
        gap = row[group[-1].end:m.start] if group else ""
        joined = bool(group) and (_LIST_OR.fullmatch(gap) or not chosen and (
            _LIST.fullmatch(gap) or one_of and _LIST_AND.fullmatch(gap)))
        if not joined:
            close()
            one_of = _ONE_OF.search(row[:m.start]) is not None
        elif _LIST_OR.fullmatch(gap):
            chosen = True
        group.append(m)
    close()
    return out


_LABEL = re.compile(r"^(?:job title|position|role|ตำแหน่ง(?:งาน)?)\s*[:：]\s*(.+)$", re.I)


def posting_title(text: str) -> str | None:
    """The job's title, if a line near the top says it. A guess for HR's form, like the rest."""
    rows = [r.strip() for r in text.splitlines() if r.strip()][:5]
    named = next((m[1] for r in rows if (m := _LABEL.match(r.replace("*", "")))), None)
    if named is None and rows:
        first = re.sub(r"^#+\s*", "", rows[0]).replace("*", "")
        heading = _MUST.search(first) or _NICE.search(first)
        if len(first) <= 80 and not heading and not re.search(r"[.!?:,]$|\b(?:we|our|you|your|is|are)\b", first, re.I) and (
                rows[0].startswith("# ") or _ROLE.search(first)):
            named = first
    if named is None:
        return None
    title = re.sub(r"\s*\([^()]*\)\s*$", "", named).strip(" -–|")
    return title if 2 <= len(title) <= 120 else None


def _rows(text: str) -> list[str]:
    """The lines of a posting. A bullet that goes on, indented, on the next line is one."""
    rows: list[str] = []
    for line in text.splitlines():
        bullet = re.match(r"\s*[-•*]", line)
        if rows and re.match(r"\s{2,}\S", line) and not bullet and re.match(r"[-•*]", rows[-1]):
            rows[-1] += " " + line.strip()
        elif line.strip():
            rows.append(line.strip())
    return rows


def read_posting(text: str, taxonomy: dict[str, dict]) -> Requirements:
    """A first guess. With headings, only the requirements part gives must-haves; without any,
    every skill named is taken as one. The lowest degree named is the minimum. "Statistics" after
    "degree in" is a field of study, not a skill."""
    rows = _rows(text)

    def heading(row: str) -> bool:
        return row.startswith("#") or (len(row) < 60 and (row.endswith(":") or not re.search(r"[.,;]|^[-•*]", row)))
    has_must = any(heading(r) and _MUST.search(r) and not _NICE.search(r) for r in rows)
    part = "about" if has_must else "must"
    must: dict[Term | Either, None] = {}
    nice: dict[Term | Either, None] = {}
    fields: dict[str, None] = {}
    low = high = None
    levels = []
    for row in rows:
        if heading(row):
            if _NICE.search(row):
                part = "nice"
            elif _MUST.search(row):
                part = "must"
            elif row.startswith("#") or row.endswith(":"):
                part = "about" if has_must else part
        kind = "nice" if part != "about" and _NICE.search(row) else part
        if kind == "about":
            continue
        start, end, studied = _fields(row)
        fields.update(dict.fromkeys(studied))
        found = [m for m in all_mentions(row, taxonomy, case_rules=True)
                 if not (m.gated and m.text.islower() and m.text != taxonomy[m.skill]["canonical"])
                 and not (start <= m.start < end and taxonomy[m.skill].get("category") == "concept")]
        for group in _alternatives(row, found):
            need = either([Term(taxonomy[m.skill]["canonical"], m.skill) for m in group])
            (nice if kind == "nice" else must)[need] = None
        if kind == "must":
            if low is None and (y := _YEARS.search(without_ages(row))):
                low, high = float(y.group(1)), float(y.group(2)) if y.group(2) else None
            level = next((lv for lv, th in _THAI_DEGREE if th in row), None) or degree_level(row)
            if level:
                levels.append(level)
    return Requirements(tuple(must), tuple(t for t in nice if t not in must), low, high,
                        min(levels, key=DEGREE_RANK.__getitem__, default=None), tuple(fields))
