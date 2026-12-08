"""Mock readers — run the whole pipeline with no model, and test the evidence check both ways.

OracleReader  answers from the generator's answer key, citing real lines of the real PDF.
              Everything it says is true, so the evidence check must keep all of it:
              any drop is a false rejection — a bug that would punish a correct model.
LiarReader    gives the oracle's answer plus a fixed set of lies, so the evidence check must
              remove exactly those lies and nothing else.

Neither is a baseline: the oracle reads the answer key.
"""

from __future__ import annotations

from hiresense.evidence import canon
from hiresense.pdf_text import IDENTITY_SECTIONS, Line, ResumeText
from hiresense.schema import Evidence, LLMEducation, LLMJob, LLMResume, LLMSkill, LLMStructure
from hiresense.taxonomy import all_mentions

_MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _as_written(value: str) -> str:
    """'2023-04' -> 'Apr 2023' (how the templates print dates)."""
    year, _, month = str(value).partition("-")
    return f"{_MONTH_NAMES[int(month) - 1]} {year}" if month else year


def _shown(resume: ResumeText) -> list[Line]:
    return [line for line in resume.lines if line.section not in IDENTITY_SECTIONS]


def _find(resume: ResumeText, lines: list[Line], value, section: str) -> Evidence | None:
    """Evidence for `value`: a shown line containing it — in `section` first, so a degree's
    "Mathematics" is quoted from "B.Ed. Mathematics", not "Former mathematics teacher" —
    else a pair of lines it wraps across ("Example Institute of" / "Technology")."""
    if value in (None, ""):
        return None
    target = canon(str(value))
    shown = {line.no for line in lines}
    ordered = [line for line in lines if line.section == section] + [line for line in lines if line.section != section]
    for line in ordered:
        if target in canon(line.text):
            return Evidence(line=line.no, quote=line.text)
    for line in ordered:
        if line.no + 1 in shown and target in canon(resume.span(line.no, line.no + 1)):
            return Evidence(line=line.no, end_line=line.no + 1, quote=resume.span(line.no, line.no + 1))
    return None


def _evidence(found: list[Evidence | None]) -> list[Evidence]:
    seen, out = set(), []
    for ev in found:
        if ev is not None and (ev.line, ev.end_line) not in seen:
            seen.add((ev.line, ev.end_line))
            out.append(ev)
    return out


class OracleReader:
    name = "mock-oracle"

    def __init__(self, keys: dict[str, dict], taxonomy: dict[str, dict]):
        self.keys = keys
        self.taxonomy = taxonomy

    def read(self, resume_id: str, resume: ResumeText, prompt=None) -> LLMResume | LLMStructure:
        answer = self._answer(resume_id, resume)
        if prompt is not None and prompt.schema is LLMStructure:      # hybrid: jobs and degrees only
            return LLMStructure(experience=answer.experience, education=answer.education)
        return answer

    def _answer(self, resume_id: str, resume: ResumeText) -> LLMResume:
        gold = self.keys[resume_id]
        shown = _shown(resume)
        skills = []
        for sid in gold.get("skills_stated") or []:
            for line in shown:
                hit = next((m for m in all_mentions(line.text, self.taxonomy, case_rules=True) if m.skill == sid), None)
                if hit:
                    skills.append(LLMSkill(name=hit.text, evidence=[Evidence(line=line.no, quote=line.text)]))
                    break
        jobs = []
        for job in gold.get("experience") or []:
            start = job.get("start")
            found = [_find(resume, shown, job.get("title"), "experience"),
                     _find(resume, shown, job.get("employer"), "experience"),
                     _find(resume, shown, _as_written(start), "experience") if start else None]
            if evidence := _evidence(found):
                jobs.append(LLMJob(title=job.get("title"), employer=job.get("employer"),
                                   start=str(start) if start else None,
                                   end=str(job["end"]) if job.get("end") else None,
                                   current=job.get("end") is None, evidence=evidence))
        education = []
        for edu in gold.get("education") or []:
            found = [_find(resume, shown, edu.get("field"), "education"),
                     _find(resume, shown, edu.get("institution"), "education"),
                     _find(resume, shown, edu.get("end_year"), "education")]
            if evidence := _evidence(found):
                education.append(LLMEducation(degree=edu.get("degree"), field=edu.get("field"),
                                              institution=edu.get("institution"), end_year=edu.get("end_year"),
                                              evidence=evidence))
        return LLMResume(skills=skills, experience=jobs, education=education)


# The lies LiarReader adds, and what the evidence check must do with each.
LIES = {
    "invented skill":        "skill:quote_not_found",
    "real skill, wrong line": "skill:quote_lacks_skill",
    "quote from name line":  "skill:line_not_shown",
    "invented employer":     "job.employer",
    "invented year":         "education.end_year",
}


class LiarReader(OracleReader):
    name = "mock-liar"

    def read(self, resume_id: str, resume: ResumeText, prompt=None) -> LLMResume:
        answer = self._answer(resume_id, resume)
        shown = _shown(resume)
        first_shown = shown[0]
        header = next(line for line in resume.lines if line.section == "header")
        answer.skills += [
            LLMSkill(name="Kubernetes", evidence=[Evidence(line=first_shown.no, quote="Kubernetes")]),
            LLMSkill(name="Rust", evidence=[Evidence(line=first_shown.no, quote=first_shown.text)]),
            LLMSkill(name="Leadership", evidence=[Evidence(line=header.no, quote=header.text)]),
        ]
        if answer.experience:
            answer.experience[0].employer = "Globex Invented Corp"
        if answer.education:
            answer.education[0].end_year = 1987
        if prompt is not None and prompt.schema is LLMStructure:
            return LLMStructure(experience=answer.experience, education=answer.education)
        return answer
