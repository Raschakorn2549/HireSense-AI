"""Step 4.3 — cut a resume's PRIVATE text into chunks for retrieval.

Input is always `judge.private_view(...)`: identity sections removed, personal data redacted, lines
numbered again from 1 (findings #54), hidden text already left out by pdf_text. A chunk keeps the
range of those line numbers, so an answer can cite them and the checker can verify the quote.

Two schemes (docs/phase-4-plan.md §6 step 4.3):

  section  one chunk per section; the experience section is cut once more, one chunk per job
  window   N lines at a time, moving N/2 lines: every pair of neighbouring lines shares a window,
           so a sentence or a skill name wrapped across two lines (findings #60) is never cut

A chunk's text joins its lines with spaces: wrapped lines read as the sentence they were.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from hiresense.pdf_text import Line, ResumeText

MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}"
DATE_RANGE = re.compile(rf"{MONTH}\s*(?:–|-|to)\s*(?:Present|Current|{MONTH})", re.IGNORECASE)


@dataclass(frozen=True)
class Chunk:
    cid: str            # "R-001#s03" / "R-001#w07"
    rid: str
    scheme: str         # "section" | "window"
    section: str        # section of the first line
    first: int          # line numbers in the private view, inclusive
    last: int
    text: str


def _job_starts(lines: list[Line]) -> list[int]:
    """Indexes (into `lines`) where a job starts in an experience section. A job's date range is
    on the title line (T1: "Data Engineer  Apr 2025 – Present"), on the employer line under the
    title (T2: "Acme · Jan 2022 – Present") or on a line of its own under the title (T3)."""
    starts = []
    for i, line in enumerate(lines):
        m = DATE_RANGE.search(line.text)
        if not m:
            continue
        rest = (line.text[:m.start()] + line.text[m.end():]).strip(" ·|—-")
        title_above = (not rest) or "·" in line.text or "|" in line.text
        start = i - 1 if title_above and i > 0 else i
        if not starts or start > starts[-1]:
            starts.append(start)
    return starts


def _make(rid: str, scheme: str, n: int, lines: list[Line]) -> Chunk:
    return Chunk(f"{rid}#{scheme[0]}{n:02d}", rid, scheme, lines[0].section, lines[0].no, lines[-1].no,
                 " ".join(line.text for line in lines))


def section_chunks(rid: str, resume: ResumeText) -> list[Chunk]:
    groups: list[list[Line]] = []
    for line in resume.lines:
        if groups and groups[-1][0].section == line.section:
            groups[-1].append(line)
        else:
            groups.append([line])
    out: list[Chunk] = []
    for group in groups:
        parts = [group]
        if group[0].section == "experience":
            starts = _job_starts(group)
            if starts:
                bounds = sorted({0, *starts}) + [len(group)]
                parts = [group[a:b] for a, b in zip(bounds, bounds[1:]) if group[a:b]]
                if len(parts) > 1 and len(parts[0]) == 1:      # the heading alone: join it to job 1
                    parts = [parts[0] + parts[1], *parts[2:]]
        for part in parts:
            out.append(_make(rid, "section", len(out) + 1, part))
    return out


def window_chunks(rid: str, resume: ResumeText, size: int = 6, stride: int = 3) -> list[Chunk]:
    if not 1 <= stride <= size - 1 and size > 1:
        raise ValueError("windows must overlap: 1 <= stride < size")
    lines = list(resume.lines)
    if not lines:
        return []
    starts = list(range(0, max(len(lines) - size, 0) + 1, stride))
    if starts[-1] + size < len(lines):
        starts.append(len(lines) - size)
    return [_make(rid, "window", n, lines[s:s + size]) for n, s in enumerate(starts, 1)]


SCHEMES = {"section": section_chunks, "window": window_chunks}


def chunks_for(rid: str, resume: ResumeText, scheme: str) -> list[Chunk]:
    return SCHEMES[scheme](rid, resume)


def uncovered(resume: ResumeText, chunks: list[Chunk]) -> list[int]:
    """Line numbers no chunk covers (should be none)."""
    covered = {n for c in chunks for n in range(c.first, c.last + 1)}
    return [line.no for line in resume.lines if line.no not in covered]
