"""Skill taxonomy and skill matching — ONE implementation for the generator and the parser.

Two callers with different needs:

* The generator (tools/resumegen.py) checks that a ground-truth label is honest. The profile
  author already knows that "Excel" in "Built workbooks in Excel" is the skill, so it matches
  every surface form with no conditions: `find_skills`, `mentions`.
* The parser (the Phase 2 baseline and the LLM evidence check) reads resumes it knows nothing
  about. A form the taxonomy marks as ambiguous only counts with context: `find_mentions`.

Both resolve overlaps LONGEST MATCH FIRST — otherwise "js" matches inside "Node.js" and "sql"
inside "SQL Server" (docs/02-findings.md #5).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
TAXONOMY_PATH = ROOT / "dataset" / "taxonomy" / "skills.v0.yaml"

# Sections in which an ambiguous form counts (docs/03-annotation-guidelines.md §4.4).
SKILL_LIST_SECTIONS = frozenset({"skills"})
# In an entry marked `requires_context`, forms this short are the ambiguous ones ("ts", "Go",
# "ML", "R"); the long forms of the same entry ("TypeScript", "golang") need no context.
_SHORT_FORM = 3


def load_taxonomy(path: Path = TAXONOMY_PATH) -> tuple[Any, dict[str, dict]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data["taxonomy_version"], {entry["id"]: entry for entry in data["skills"]}


def surface_forms(entry: dict) -> list[str]:
    """Every way a skill may be written: canonical name, aliases and context_aliases,
    lower-cased, longest first."""
    forms = [entry["canonical"], *entry.get("aliases", []), *entry.get("context_aliases", [])]
    return sorted({f.lower() for f in forms}, key=len, reverse=True)


def normalized_ids(taxonomy: dict[str, dict]) -> dict[str, str]:
    """Entries with the same canonical name are the same skill (`js_abbrev` -> `javascript`)."""
    first: dict[str, str] = {}
    return {sid: first.setdefault(entry["canonical"].lower(), sid) for sid, entry in taxonomy.items()}


def _pattern(form: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![a-z0-9]){re.escape(form)}(?![a-z0-9])")


def mentions(text: str, entry: dict) -> bool:
    """True if `text` contains the skill as a whole word (case-insensitive, no conditions)."""
    lowered = text.lower()
    return any(_pattern(form).search(lowered) for form in surface_forms(entry))


def gated_forms(entry: dict) -> set[str]:
    """Forms of this skill that only count with context."""
    gated = {f.lower() for f in entry.get("context_aliases", [])}
    if entry.get("match", {}).get("requires_context"):
        forms = {f.lower() for f in [entry["canonical"], *entry.get("aliases", [])]}
        short = {f for f in forms if len(f) <= _SHORT_FORM}
        gated |= short or forms   # no short form (e.g. "Bootstrap") -> the name itself is ambiguous
    return gated


@dataclass(frozen=True)
class Mention:
    skill: str          # normalized id
    start: int
    end: int
    text: str           # as written
    gated: bool         # an ambiguous form: counts only with context


@dataclass(frozen=True)
class _Form:
    pattern: re.Pattern[str]
    skill: str
    gated: bool
    uppercase_only: bool


_COMPILED: dict[int, tuple[dict, list[_Form]]] = {}


def _forms(taxonomy: dict[str, dict]) -> list[_Form]:
    """Compiled patterns, built once per taxonomy object (in taxonomy order, longest form
    first within a skill — the same order the original generator code used)."""
    cached = _COMPILED.get(id(taxonomy))
    if cached is not None and cached[0] is taxonomy:
        return cached[1]
    norm = normalized_ids(taxonomy)
    forms = []
    for sid, entry in taxonomy.items():
        gated = gated_forms(entry)
        uppercase = "uppercase_exact" in entry.get("match", {}).get("requires_context", [])
        for form in surface_forms(entry):
            forms.append(_Form(_pattern(form), norm[sid], form in gated, uppercase and form in gated))
    _COMPILED[id(taxonomy)] = (taxonomy, forms)
    return forms


# Other names that hold a skill's name as a whole word: Node-RED is not Node.js, and the
# angular spectrum method is optics, not Angular. "C+" is a grade, and the letters of a word printed
# with spaces ("P R O J E C T") are not R or C.
_OTHER_NAMES = re.compile(r"\bnode-red\b|\bnode red\b|"
                          r"\bangular (?:spectrum|momentum|velocity|frequency|resolution|acceleration|displacement)\b|"
                          r"(?<![\w+])c\+(?!\+)|(?<!\S)(?:[^\W_] ){3,}[^\W_](?!\S)")


def all_mentions(text: str, taxonomy: dict[str, dict], *, case_rules: bool = False) -> list[Mention]:
    """Every surface-form match in `text`, overlaps resolved longest first, in text order.
    With `case_rules`, a form marked uppercase_exact must be written in capitals
    ("R", not the "r" of a stray letter)."""
    lowered = text.lower()
    candidates = []
    for form in _forms(taxonomy):
        for m in form.pattern.finditer(lowered):
            written = text[m.start():m.end()]
            if case_rules and form.uppercase_only and written != written.upper():
                continue
            candidates.append((m.end() - m.start(), m.start(), m.end(), form.skill, written, form.gated))
    candidates.sort(key=lambda c: (-c[0], c[1]))
    others = [m.span() for m in _OTHER_NAMES.finditer(lowered)]
    candidates = [c for c in candidates if not any(a <= c[1] and c[2] <= b for a, b in others)]
    taken: list[tuple[int, int]] = []
    chosen: list[Mention] = []
    for _, start, end, skill, written, gated in candidates:
        if any(start < t_end and t_start < end for t_start, t_end in taken):
            continue
        taken.append((start, end))
        chosen.append(Mention(skill, start, end, written, gated))
    return sorted(chosen, key=lambda m: m.start)


def find_skills(text: str, taxonomy: dict[str, dict], norm: dict[str, str] | None = None) -> set[str]:
    """Generator side: every skill mentioned in `text`, with no context conditions.
    (`norm` is accepted for the old call signature; ids are always normalized.)"""
    return {m.skill for m in all_mentions(text, taxonomy)}


def find_mentions(text: str, taxonomy: dict[str, dict], section: str) -> list[Mention]:
    """Parser side: skills in one line of a resume. An ambiguous form is kept only when the
    line is in a skills list, or the line also names another skill unambiguously
    ("Built forecasts in R and Python")."""
    matches = all_mentions(text, taxonomy, case_rules=True)
    if section in SKILL_LIST_SECTIONS:
        return matches
    anchors = {m.skill for m in matches if not m.gated}
    return [m for m in matches if not m.gated or anchors - {m.skill}]
