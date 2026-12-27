"""Step 6.8 — the profile HR sees for an uploaded resume: read_resume, plus two repairs.

Found on a real resume: its profile came out with no job and no degree, though the model had read
both. read_resume stays as Phase 2 measured it; the repairs are here, for the system only.

  1. The model sometimes ends a quote before it starts (line 18, end_line 17), and the evidence
     check drops the item. Such an end means nothing, so it is taken out. The quote must still be
     on the line it cites, word for word.
  2. When nothing is left of the jobs, or of the degrees, the rules fill in what they can read:
     a degree line, or a job's dates and title. They too keep the lines they come from.
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from hiresense import screen
from hiresense.llm import Prompt, Reader, Result, read_resume
from hiresense.pdf_text import ResumeText
from hiresense.schema import Education, Job, LLMStructure

_FIELD = re.compile(r"\b(?:in|of)\s+(?:(?:Science|Arts|Engineering)\s+in\s+)?([^|,·—–()]+)")
_SCHOOL = re.compile(r"\b(?:university|institute|college|polytechnic)\b", re.I)
_PARTS = re.compile(r"\s*[|·,]\s*|\s+[—–-]\s+")


class _Ends:
    """The reader, with impossible quote ends taken out of its answers."""

    def __init__(self, reader: Reader):
        self.reader, self.name = reader, reader.name

    def read(self, resume_id: str, resume: ResumeText, prompt: Prompt) -> BaseModel:
        raw = self.reader.read(resume_id, resume, prompt)
        if not isinstance(raw, LLMStructure):
            return raw
        raw = raw.model_copy(deep=True)
        for item in [*raw.experience, *raw.education]:
            for ev in item.evidence:
                if ev.end_line is not None and ev.end_line < ev.line:
                    ev.end_line = None
        return raw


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
    result = read_resume(resume_id, resume, _Ends(reader), taxonomy, version)
    ext = result.extraction
    filled = {}
    if not ext.experience and (jobs := _jobs(resume)):
        filled["experience"] = jobs
    if not ext.education and (degrees := _degrees(resume)):
        filled["education"] = degrees
    if filled:
        result.extraction = ext.model_copy(update=filled)
    return result
