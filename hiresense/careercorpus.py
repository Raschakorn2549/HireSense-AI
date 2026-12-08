"""Step 3.1 — CareerCorpus: 302 resumes scored 0–1 by two experts, six domains, three levels.

The spreadsheet lives in dataset/raw/ (git-ignored): it holds real people's resumes. Nothing
here prints or writes resume text. Only row numbers and counts leave this module.

    ID | Domain | Education | Skills and Achievements | Experience | Job_type | Annotator-1 | Annotator-2

A resume is known by its spreadsheet row (the header is row 1). The ID column cannot be used:
Excel stored the IDs as numbers and two of them collapsed into one (findings #45).

The text is read with zipfile + ElementTree, as experiments/02-realism-check does: no new
dependency for one sheet.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from hiresense.redact import redact

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "dataset" / "raw" / "external" / "careercorpus" / "CareerCorpus.xlsx"
SPLIT_FILE = ROOT / "dataset" / "splits" / "careercorpus.json"
JOBS = ROOT / "dataset" / "jobs" / "careercorpus"

SPLIT_SEED = "hiresense-phase3"
DEV_SHARE = 1 / 3                                     # phase-3-plan §5: dev ⅓, test ⅔

DOMAINS = {"accountant": "accountant", "apparel": "apparel", "banking": "banking",
           "finance": "finance", "research assistant": "research_assistant", "teacher": "teacher"}
LEVELS = {"entry-level": "entry", "mid-level": "mid", "senior-level": "senior"}
SECTIONS = {"C": "education", "D": "skills", "E": "experience"}
HEADINGS = {"education": "EDUCATION", "skills": "SKILLS AND ACHIEVEMENTS", "experience": "EXPERIENCE"}

_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


@dataclass(frozen=True)
class Record:
    row: int                            # spreadsheet row; the resume's id
    domain: str                         # one of DOMAINS' values
    level: str                          # entry / mid / senior
    sections: dict[str, str]            # education / skills / experience, personal data removed
    scores: tuple[float, float]         # annotator 1, annotator 2

    @property
    def score(self) -> float:
        """The experts' mean: what Phase 3 ranks against."""
        return (self.scores[0] + self.scores[1]) / 2

    def text(self) -> str:
        """The resume as one text, section by section. Every matcher reads this."""
        return "\n\n".join(f"{HEADINGS[name]}\n{self.sections[name]}" for name in HEADINGS
                           if self.sections[name])


@dataclass
class Corpus:
    records: list[Record]
    removed: Counter                    # personal data taken out, by kind ("email", "age", ...)
    sha256: str                         # of the spreadsheet, so a changed file is noticed


def read_rows(path: Path) -> list[tuple[int, dict[str, str]]]:
    """(row number, {column letter: cell text}) for every row of the first sheet."""
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        shared = []
        if "xl/sharedStrings.xml" in names:
            shared = ["".join(t.text or "" for t in si.iter(_NS + "t"))
                      for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(_NS + "si")]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))

    def value(cell: ET.Element) -> str:
        if cell.get("t") == "inlineStr":
            return "".join(t.text or "" for t in cell.iter(_NS + "t"))
        v = cell.find(_NS + "v")
        if v is None:
            return ""
        return shared[int(v.text)] if cell.get("t") == "s" else v.text or ""

    rows = []
    for row in sheet.iter(_NS + "row"):
        cells = {re.match(r"[A-Z]+", c.get("r")).group(0): value(c) for c in row.iter(_NS + "c")}
        rows.append((int(row.get("r")), cells))
    return rows


def load(path: Path = SOURCE) -> Corpus:
    """Every scored resume, with personal data removed from its text."""
    removed: Counter = Counter()
    records = []
    for number, cells in read_rows(path):
        if number == 1 or not cells.get("B", "").strip():
            continue                                       # header, empty rows
        domain = DOMAINS[cells["B"].strip().lower()]
        level = LEVELS[cells["F"].strip().lower()]         # "Entry-Level" once, "Entry-level" 70 times
        sections = {}
        for column, name in SECTIONS.items():
            cleaned = redact(cells.get(column, "").strip())
            removed.update({f"{name}:{kind}": n for kind, n in cleaned.removed.items()})
            sections[name] = cleaned.text
        records.append(Record(number, domain, level, sections,
                              (float(cells["G"]), float(cells["H"]))))
    return Corpus(records, removed, hashlib.sha256(path.read_bytes()).hexdigest())


def split(records: list[Record], seed: str = SPLIT_SEED, dev_share: float = DEV_SHARE) -> dict[str, list[int]]:
    """Rows for dev and test, stratified by domain × level. Scores are never looked at.

    Each stratum is shuffled with its own string-seeded generator, so the split depends only on
    the rows in that stratum, never on Python's hash seed or the order of the file.
    """
    strata: dict[tuple[str, str], list[int]] = {}
    for r in records:
        strata.setdefault((r.domain, r.level), []).append(r.row)
    dev, test = [], []
    for (domain, level), rows in sorted(strata.items()):
        rows = sorted(rows)
        random.Random(f"{seed}|{domain}|{level}").shuffle(rows)
        cut = round(len(rows) * dev_share)
        dev += rows[:cut]
        test += rows[cut:]
    return {"dev": sorted(dev), "test": sorted(test)}


def load_split(path: Path = SPLIT_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def job_text(domain: str, level: str, jobs: Path = JOBS) -> str:
    """The job description a resume is ranked against: the domain's text plus its level line.

    dataset/jobs/careercorpus/<domain>.md ends with a "## Levels" section holding one line per
    level ("- entry: ..."). The matcher sees the body and only the resume's own level line.
    """
    body, _, levels = (jobs / f"{domain}.md").read_text(encoding="utf-8").partition("\n## Levels\n")
    lines = dict(re.findall(r"^- (entry|mid|senior): (.+)$", levels, re.M))
    if level not in lines:
        raise ValueError(f"{domain}.md has no line for level {level!r}")
    return f"{body.rstrip()}\n\nLevel: {lines[level]}\n"
