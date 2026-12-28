"""Step 6.8 — the profile HR sees for an uploaded resume: read_resume, plus repairs.

Found on six real resumes: jobs and degrees were missing, though the model had read them.
read_resume stays as Phase 2 measured it; the repairs are here, for the system only.

Before the model: contact details are redacted in every line, wherever the layout puts them.
In its answer, before the evidence check, which is unchanged:
  1. An end_line that cannot be (before the line, or a whole job's block of lines), or that the quote
     does not need, is taken out, and a quote with line breaks in it is checked line by line. A quote
     that runs over two or three lines gets the end_line it needs.
  2. A quote that is not on the line it cites, but is word for word on exactly one other line,
     is moved to that line.
  3. A title, employer, school or subject that no quote holds, but that is word for word on a line
     next to one, gets that line as evidence. So do a job's dates, if both ends are as claimed, and
     the year of a degree, if it is on one of its lines or up to two lines below them, and a level or
     subject that is on a line of an attached transcript that names the degree.
After the check:
  4. A project is not a job, nor is its name an employer ("Role: Backend Developer" under it), and the first year of "2024 – Present" is not a year of graduation.
  5. An entry without dates in the text of a job is a project of that job, not a job. When the
     line of an employer also gives a role, that role is the title, not a project's.
  6. A degree whose level did not pass the check gets the one that its own lines name ("Diploma in").
  7. A school with dates that no entry names is added by rules, as it is written.
  8. When nothing is left of the jobs, or of the degrees, the rules fill in what they can read.
Every value still has to be on the lines it cites.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from pydantic import BaseModel

from hiresense import screen
from hiresense.baseline import _OPEN, parse_date
from hiresense.evidence import MAX_EXTRA_LINES, canon
from hiresense.llm import Prompt, Reader, Result, read_resume
from hiresense.pdf_text import IDENTITY_SECTIONS, ResumeText, heading_section, names_degree
from hiresense.redact import redact
from hiresense.schema import Education, Evidence, Job, LLMStructure

_FIELD = re.compile(r"\b(?:in|of)\s+(?:(?:Science|Arts|Engineering)\s+in\s+)?([^|,·—–()]+)")
_SCHOOL = screen.SCHOOL
_PARTS = re.compile(r"\s*[|·,]\s*|\s+[—–-]\s+")


_OPEN_FROM = re.compile(rf"(\d{{4}})\s*(?:–|—|-|to)\s*{_OPEN}\b", re.I)
_MIN_MOVED = 8          # characters: a shorter quote ("2026", "Intern") may be on another line by chance
_COMPANY = re.compile(r"\b(?:co|ltd|inc|corp|llc|plc|gmbh|company|limited|corporation|university|institute|college|school|"
                      r"bank|hospital|agency|group|studio|foundation|ministry)\b", re.I)
_DIPLOMA = re.compile(r"\bdiploma\b", re.I)
_PLACE = re.compile(rf"{_SCHOOL.pattern}|\b(?:high |secondary )?school\b", re.I)
_GRADUATE = re.compile(r"graduate (?:diploma|certificate)", re.I)
_PROJECT_ROLE = re.compile(r"\W*(?:my )?role\s*:", re.I)
_PROJECTS = frozenset({"projects", "achievements"})


def _by_line(ev: Evidence) -> list[Evidence]:
    """A quote copied with its line breaks, as one quote per line."""
    parts = ev.quote.splitlines()
    if len(parts) < 2:
        return [ev]
    return [Evidence(line=ev.line + n, end_line=None, quote=p) for n, p in enumerate(parts) if p.strip()]


class _Repaired:
    """The reader, with the citations in its answers repaired. The reader's own answer, which may
    come from the cache, is not touched."""

    def __init__(self, reader: Reader):
        self.reader, self.name = reader, reader.name

    def read(self, resume_id: str, resume: ResumeText, prompt: Prompt) -> BaseModel:
        raw = self.reader.read(resume_id, resume, prompt)
        if not isinstance(raw, LLMStructure):
            return raw
        raw = raw.model_copy(deep=True)
        shown = {x.no: canon(x.text) for x in resume.lines if x.section not in IDENTITY_SECTIONS}
        section = {x.no: x.section for x in resume.lines}
        for item in [*raw.experience, *raw.education]:
            item.evidence = [part for ev in item.evidence for part in _by_line(ev)]
            for ev in item.evidence:
                if ev.end_line is not None and not ev.line <= ev.end_line <= ev.line + MAX_EXTRA_LINES:
                    ev.end_line = None
                quote = canon(ev.quote)
                if ev.end_line is not None and quote in canon(resume.span(ev.line)):
                    ev.end_line = None                               # it may point past what the model was shown
                if len(quote) >= _MIN_MOVED and quote not in canon(resume.span(ev.line, ev.end_line)):
                    if len(there := [no for no, text in shown.items() if quote in text]) == 1:
                        ev.line, ev.end_line = there[0], None
                    elif not there:
                        ends = range(ev.line + 1, ev.line + MAX_EXTRA_LINES + 1)
                        ev.end_line = next((n for n in ends if quote in canon(resume.span(ev.line, n))), ev.end_line)
            names = ("title", "employer") if hasattr(item, "employer") else ("field", "institution")
            cited = [ev.line for ev in item.evidence if canon(ev.quote) in shown.get(ev.line, "")]
            near = [n + d for d in (0, 1, -1) for n in cited if section.get(n + d) == section[n] and n + d in shown]
            for value in filter(None, (getattr(item, n) for n in names)):
                if any(canon(value) in canon(ev.quote) for ev in item.evidence if ev.line in cited):
                    continue
                if (at := next((n for n in near if canon(value) in shown[n]), None)) is not None:
                    item.evidence.append(Evidence(line=at, end_line=None, quote=value))
            if start := parse_date(getattr(item, "start", None) or ""):
                if not any(any(screen.date_ranges(ev.quote)) for ev in item.evidence):
                    end = parse_date(item.end or "")
                    dates = ((resume.span(n), n, d) for n in near for d in screen.date_ranges(resume.span(n)))
                    if found := next(((t[slice(*d.at)], n) for t, n, d in dates if (d.start, d.end) == (start, end)), None):
                        item.evidence.append(Evidence(line=found[1], end_line=None, quote=found[0]))
            if hasattr(item, "end_year"):
                for no in (x.no for x in resume.lines if x.section == "education" and names_degree(x.text)):
                    text, said = resume.span(no), " ".join(ev.quote for ev in item.evidence)
                    if (item.degree and _level(said) is None and _level(text) == item.degree
                            or item.field and canon(item.field) not in canon(said) and canon(item.field) in canon(text)):
                        item.evidence.append(Evidence(line=no, end_line=None, quote=text))
            if year := getattr(item, "end_year", None):
                held = [ev for ev in item.evidence if canon(ev.quote) in canon(resume.span(ev.line, ev.end_line))]
                if not any(str(year) in ev.quote for ev in held):
                    lines = {n for ev in held for n in range(ev.line, (ev.end_line or ev.line) + 1)}
                    if (at := _year_line(year, lines & shown.keys(), resume)) is not None:
                        item.evidence.append(Evidence(line=at, end_line=None, quote=resume.span(at)))
        return raw


def _year_line(year: int, cited: set[int], resume: ResumeText) -> int | None:
    """The line of this degree that has the year the model gave: one it cited, or one of the two after
    them, before the next degree or school. Not a line where a course began that year."""
    text = {x.no: x for x in resume.lines if x.section == "education"}
    if not cited or not cited <= text.keys():
        return None
    for n in range(min(cited), max(cited) + 3):
        if n not in text or n not in cited and (_level(text[n].text) or _SCHOOL.search(text[n].text)):
            return None
        began = any(d.start[:4] == str(year) != (d.end or "")[:4] for d in screen.date_ranges(text[n].text))
        if re.search(rf"(?<!\d){year}(?!\d)", text[n].text) and not began:
            return n
    return None


def _level(text: str) -> str | None:
    """As HR's check reads it, and "Diploma, Computer Science" too. A postgraduate diploma has no level here."""
    if _GRADUATE.search(text):
        return None
    return screen.degree_level(text) or ("vocational" if _DIPLOMA.search(text) else None)


def _with_level(e: Education, resume: ResumeText) -> Education:
    """The level the degree's own lines name, if the model's did not pass the check and they name one."""
    levels = {level for n in e.lines if (level := _level(resume.span(n)))}
    return e.model_copy(update={"degree": levels.pop()}) if e.degree is None and len(levels) == 1 else e


def _redacted(resume: ResumeText) -> ResumeText:
    """The same lines with the same numbers, without e-mail addresses, phone numbers and links."""
    return replace(resume, lines=tuple(
        x if x.section in IDENTITY_SECTIONS else replace(x, text=redact(x.text).text) for x in resume.lines))


def _is_job(job: Job, resume: ResumeText) -> bool:
    """False for an entry of the projects section, unless the resume has no other place for jobs
    and the entry names an employer."""
    section = {x.no: x.section for x in resume.lines}
    if not {section[n] for n in job.lines} <= _PROJECTS:
        return True
    if job.employer is None or "experience" in section.values():
        return False
    alone = any(canon(x.text) == canon(job.employer) for x in resume.lines if x.no in job.lines)
    return not (alone and not _COMPANY.search(job.employer) or any(_PROJECT_ROLE.match(resume.span(n)) for n in job.lines))


@dataclass(frozen=True)
class _Header:
    """A line that gives a whole job: "Acme Co., Ltd. | Software Intern Apr – Jun 2026"."""
    line: int
    title: str
    employer: str
    dates: screen.Dates

    def job(self) -> Job:
        return Job(title=self.title, employer=self.employer, start=self.dates.start, end=self.dates.end,
                   current=self.dates.current, lines=[self.line])


def _headers(resume: ResumeText) -> dict[int, _Header]:
    out = {}
    for x in resume.lines:
        if x.section == "experience" and len(dates := list(screen.date_ranges(x.text))) == 1:
            if both := screen.title_and_employer(screen.without(x.text, dates[0])):
                out[x.no] = _Header(x.no, *both, dates[0])
    return out


def _parent(job: Job, resume: ResumeText, headers: dict[int, _Header]) -> _Header | None:
    """The job that this entry is a part of: "Booking App | Frontend work", without dates, in the
    text under a line that gives a whole job. None if it may be a job of its own."""
    if job.start or job.end or _COMPANY.search(job.employer or "") or (not job.employer and screen._ROLE.search(job.title or "")):
        return None
    text = {x.no: x for x in resume.lines}
    first, last = min(job.lines), max(job.lines)
    if any(any(screen.date_ranges(text[n].text)) for n in range(first, last + 3) if n in text and n not in headers):
        return None                                                  # dates the model did not use
    above = text.get(first - 1)
    if above and any(not screen.without(above.text, d) for d in screen.date_ranges(above.text)):
        return None                                                  # a layout with the dates on top
    line = first - 1
    while line in text and text[line].section == text[first].section == "experience":
        if line in headers:
            return headers[line]
        line -= 1
    return None


def _whole_jobs(jobs: list[Job], resume: ResumeText) -> list[Job]:
    """Projects inside a job are part of it, and its title is the one beside its employer."""
    headers, out = _headers(resume), []
    for job in jobs:
        own = next((h for n in job.lines if (h := headers.get(n)) and canon(h.employer) == canon(job.employer or "")), None)
        if own and canon(job.title or "") not in canon(resume.span(own.line)):
            job = own.job()                                          # the title was a project's
        elif own and not job.start:
            job = job.model_copy(update={"start": own.dates.start, "end": own.dates.end, "current": own.dates.current})
        elif not own and (parent := _parent(job, resume, headers)):
            job = parent.job()
        same = next((i for i, j in enumerate(out) if _same_job(j, job)), None)
        if same is None:
            out.append(job)
        else:
            out[same] = out[same].model_copy(update={"lines": sorted({*out[same].lines, *job.lines})})
    return out


def _same_job(a: Job, b: Job) -> bool:
    return (canon(a.title or ""), canon(a.employer or ""), a.start, a.end) == (canon(b.title or ""), canon(b.employer or ""), b.start, b.end)


def _without_start_year(e: Education, resume: ResumeText) -> Education:
    text = " ".join(x.text for x in resume.lines if x.no in e.lines)
    started = {int(y) for y in _OPEN_FROM.findall(text)}
    return e.model_copy(update={"end_year": None}) if e.end_year in started else e


def _degrees(resume: ResumeText) -> list[Education]:
    lines = [x for x in resume.lines if x.section == "education"]
    out = []
    for i, line in enumerate(lines):
        text = re.split(r"\s+Date of\b", line.text)[0]                # a transcript's next column
        level = screen.degree_level(text)
        if level is None:
            continue
        cited, school = [line.no], None
        for near in [line, *lines[max(i - 1, 0):i], *lines[i + 1:i + 2]]:      # its own line, above, below
            if near is not line and screen.degree_level(near.text):
                continue                                                     # another degree's line
            school = next((p.strip() for p in _PARTS.split(near.text) if _SCHOOL.search(p)), None)
            if school:
                cited.append(near.no)
                break
        field = _FIELD.search(text)
        out.append(Education(degree=level, field=field.group(1).strip() if field else None, institution=school,
                             end_year=None, expected=False, lines=sorted(set(cited))))
    return out


def _schools(found: list[Education], resume: ResumeText) -> list[Education]:
    """Schools with dates that the model left out: "Example High School", "2018 - 2024" below it. The
    level is given only if the line names one: a "college" may be a high school."""
    lines = [x for x in resume.lines if x.section == "education" and not names_degree(x.text)]
    known = canon(" ".join(e.institution or "" for e in found))
    cited = {n for e in found for n in e.lines}
    open_ended = {n + d for e in found if not e.institution for n in e.lines for d in (-2, -1, 0, 1, 2)}    # it may be theirs
    out = []
    for i, line in enumerate(lines):
        dates = list(screen.date_ranges(line.text))
        name = screen.without(line.text, dates[0]) if dates else line.text
        if (not _PLACE.search(name) or len(name.split()) > 8 or line.no in cited | open_ended or heading_section(line.text) or _level_of_degree(name)
                or canon(name) in known):
            continue
        at = line.no
        for after in lines[i + 1:i + 3] if not dates else ():
            if after.no in cited or _PLACE.search(after.text):
                break
            if dates := list(screen.date_ranges(after.text)):
                at = after.no
                break
        if len(dates) == 1:
            end = dates[0].end
            out.append(Education(degree=_level(name), field=None, institution=name, end_year=int(end[:4]) if end else None,
                                 expected=False, lines=sorted({line.no, at})))
    return out


def _level_of_degree(text: str) -> bool:
    return _level(text) not in (None, "high_school")


def _jobs(resume: ResumeText) -> list[Job]:
    headers = _headers(resume)
    return [headers[s.line].job() if s.line in headers else
            Job(title=s.title, employer=None, start=s.start, end=s.end, current=s.current, lines=[s.line])
            for s in screen.spans(resume)]


def read_profile(resume_id: str, resume: ResumeText, reader: Reader, taxonomy: dict[str, dict], version: str) -> Result:
    resume = _redacted(resume)
    result = read_resume(resume_id, resume, _Repaired(reader), taxonomy, version)
    ext = result.extraction
    jobs = _whole_jobs([j for j in ext.experience or [] if _is_job(j, resume)] or _jobs(resume), resume)
    degrees = [_with_level(_without_start_year(e, resume), resume) for e in ext.education or []] or _degrees(resume)
    degrees += _schools(degrees, resume)
    result.extraction = ext.model_copy(update={"experience": jobs, "education": degrees})
    return result
