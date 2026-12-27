"""Step 6.8 — the profile HR sees for an uploaded resume: read_resume, plus repairs.

Found on six real resumes: jobs and degrees were missing, though the model had read them.
read_resume stays as Phase 2 measured it; the repairs are here, for the system only.

Before the model: contact details are redacted in every line, wherever the layout puts them.
In its answer, before the evidence check, which is unchanged:
  1. An end_line that cannot be (before the line, or a whole job's block of lines) is taken out,
     and a quote with line breaks in it is checked line by line.
  2. A quote that is not on the line it cites, but is word for word on exactly one other line,
     is moved to that line.
  3. A title, employer, school or subject that no quote holds, but that is word for word on a line
     next to one, gets that line as evidence. So do a job's dates, if both ends are as claimed.
After the check:
  4. A project is not a job, and the first year of "2024 – Present" is not a year of graduation.
  5. When nothing is left of the jobs, or of the degrees, the rules fill in what they can read.
Every value still has to be on the lines it cites.
"""

from __future__ import annotations

import re
from dataclasses import replace

from pydantic import BaseModel

from hiresense import screen
from hiresense.baseline import _OPEN, _RANGE, _point, parse_date
from hiresense.evidence import MAX_EXTRA_LINES, canon
from hiresense.llm import Prompt, Reader, Result, read_resume
from hiresense.pdf_text import IDENTITY_SECTIONS, ResumeText
from hiresense.redact import redact
from hiresense.schema import Education, Evidence, Job, LLMStructure

_FIELD = re.compile(r"\b(?:in|of)\s+(?:(?:Science|Arts|Engineering)\s+in\s+)?([^|,·—–()]+)")
_SCHOOL = re.compile(r"\b(?:university|institute|college|polytechnic)\b", re.I)
_PARTS = re.compile(r"\s*[|·,]\s*|\s+[—–-]\s+")


_OPEN_FROM = re.compile(rf"(\d{{4}})\s*(?:–|—|-|to)\s*{_OPEN}\b", re.I)
_MIN_MOVED = 8          # characters: a shorter quote ("2026", "Intern") may be on another line by chance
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
                if len(quote) >= _MIN_MOVED and quote not in canon(resume.span(ev.line, ev.end_line)):
                    if len(there := [no for no, text in shown.items() if quote in text]) == 1:
                        ev.line, ev.end_line = there[0], None
            names = ("title", "employer") if hasattr(item, "employer") else ("field", "institution")
            cited = [ev.line for ev in item.evidence if canon(ev.quote) in shown.get(ev.line, "")]
            near = [n + d for d in (0, 1, -1) for n in cited if section.get(n + d) == section[n] and n + d in shown]
            for value in filter(None, (getattr(item, n) for n in names)):
                if any(canon(value) in canon(ev.quote) for ev in item.evidence if ev.line in cited):
                    continue
                if (at := next((n for n in near if canon(value) in shown[n]), None)) is not None:
                    item.evidence.append(Evidence(line=at, end_line=None, quote=value))
            if start := parse_date(getattr(item, "start", None) or ""):
                if not any(_RANGE.search(ev.quote) for ev in item.evidence):
                    end = parse_date(item.end or "")
                    dates = ((n, m) for n in near for m in _RANGE.finditer(resume.span(n)))
                    if found := next(((n, m) for n, m in dates if _point(m[1]) == start and _point(m[2]) == end), None):
                        item.evidence.append(Evidence(line=found[0], end_line=None, quote=found[1][0]))
        return raw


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
    return job.employer is not None and "experience" not in section.values()


def _without_start_year(e: Education, resume: ResumeText) -> Education:
    text = " ".join(x.text for x in resume.lines if x.no in e.lines)
    started = {int(y) for y in _OPEN_FROM.findall(text)}
    return e.model_copy(update={"end_year": None}) if e.end_year in started else e


def _degrees(resume: ResumeText) -> list[Education]:
    lines = [x for x in resume.lines if x.section == "education"]
    out = []
    for i, line in enumerate(lines):
        level = screen.degree_level(line.text)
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
        field = _FIELD.search(line.text)
        out.append(Education(degree=level, field=field.group(1).strip() if field else None, institution=school,
                             end_year=None, expected=False, lines=sorted(set(cited))))
    return out


def _jobs(resume: ResumeText) -> list[Job]:
    return [Job(title=s.title, employer=None, start=s.start, end=s.end, current=s.current, lines=[s.line])
            for s in screen.spans(resume)]


def read_profile(resume_id: str, resume: ResumeText, reader: Reader, taxonomy: dict[str, dict], version: str) -> Result:
    resume = _redacted(resume)
    result = read_resume(resume_id, resume, _Repaired(reader), taxonomy, version)
    ext = result.extraction
    jobs = [j for j in ext.experience or [] if _is_job(j, resume)] or _jobs(resume)
    degrees = [_without_start_year(e, resume) for e in ext.education or []] or _degrees(resume)
    result.extraction = ext.model_copy(update={"experience": jobs, "education": degrees})
    return result
