"""Step 6.7 — "who has used X?" answered by looking for X in every resume, without a model.

The retrieval of Phase 4 reads the 10 closest passages, so a question that 27 people fit could
never name them all: a review found 16 of 90 (docs/review-web.md §3.1). A skill's name is
something code can look for, everywhere, in milliseconds. The model keeps the questions that
need reading.

    ask("Who has used Docker at work?")  ->  Question(terms=[Docker], at_work=True, complete=True)
    uses(resume, taxonomy)               ->  where each skill is written, and as what
    search(question, resumes)            ->  everyone, grouped:
        work      written in the work history
        other     written elsewhere (a skills list, a project, a certificate)
        learning  only as something they learn, want to learn, or say they lack

`complete` says that the question asks for nothing else. "Who has built Power BI dashboards for a
bank?" is not complete: the model answers it, and the list of everyone who names Power BI is
shown beside that. Nobody is left out silently: a doubtful mention goes to a group, not away.

Input is always the private view (judge.private_view): a name or a religion cannot be searched.
A name split by a line break ("Power / BI") is found: a section is read as one text.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from hiresense.baseline import _SENTENCE_END, degree_level
from hiresense.pdf_text import ResumeText
from hiresense.taxonomy import _pattern, all_mentions

Place = Literal["work", "other", "learning"]
_RANK: dict[str, int] = {"learning": 0, "other": 1, "work": 2}

# Wider than rules-v2's list (hiresense.baseline), which stays as it was measured.
_NOT_HELD = re.compile("|".join([
    r"\b(?:currently|now|still|started|begun)\s+(?:learning|studying)\b",
    r"\b(?:eager|keen|want(?:ing)?|hop(?:e|ing)|plan(?:s|ning)?|aim(?:ing)?|would like|looking forward)\s+to\s+(?:learn|pick up|study|try)\b",
    r"\b(?:taking|enrolled in|attending)\s+an?\s+(?:\w+\s+){0,2}(?:course|class|bootcamp)\b",
    r"\blearning goals?\b", r"\binterested in\b",
    r"\b(?:no|without|lack of|little)\b[^.;]{0,30}?\bexperience\s+(?:with|in|using)\b",
    r"\bnot\s+(?:yet\s+)?(?:used|familiar with)\b", r"\bnever\s+used\b",
]), re.I)


@dataclass(frozen=True)
class Term:
    """What is looked for: a skill of the taxonomy (`skill`), or a word it does not know."""
    name: str
    skill: str | None = None


@dataclass(frozen=True)
class Use:
    line: int                       # in the numbering of the resume that was given
    place: Place


# ---- reading a resume ------------------------------------------------------------------------

@dataclass(frozen=True)
class _Block:
    section: str
    text: str
    starts: tuple[tuple[int, int], ...]          # (offset, line number)
    learning: tuple[tuple[int, int], ...]        # character ranges about what is not held

    def line_at(self, offset: int) -> int:
        return next(no for start, no in reversed(self.starts) if start <= offset)

    def place(self, offset: int) -> Place:
        if any(a <= offset < b for a, b in self.learning):
            return "learning"
        return "work" if self.section == "experience" else "other"


def _blocks(resume: ResumeText) -> list[_Block]:
    groups: list[list] = []
    for line in resume.lines:
        if groups and groups[-1][0].section == line.section:
            groups[-1].append(line)
        else:
            groups.append([line])
    out = []
    for group in groups:
        text, starts = "", []
        for line in group:
            text += " " if text else ""
            starts.append((len(text), line.no))
            text += line.text
        ends = [s for s, _ in starts[1:]] + [len(text)]
        learning = []
        for cue in _NOT_HELD.finditer(text):
            stop = _SENTENCE_END.search(text, cue.end())
            # A sentence may wrap once. Without a full stop, the lines after that are other bullets.
            here = next(i for i, e in enumerate(ends) if cue.start() < e)
            limit = ends[min(here + 1, len(ends) - 1)]
            learning.append((cue.start(), min(stop.start() if stop else limit, limit)))
        out.append(_Block(group[0].section, text, tuple(starts), tuple(learning)))
    return out


def _counts(block: _Block, m, all_here: Sequence) -> bool:
    """An ambiguous form ("excel", "Go") counts in a skills list, beside another skill on its line,
    or written as a name inside a sentence ("reports in Excel", "services using Go")."""
    if not m.gated or block.section == "skills":
        return True
    line = block.line_at(m.start)
    if any(o.skill != m.skill and not o.gated and block.line_at(o.start) == line for o in all_here):
        return True
    before = block.text[:m.start].rstrip()
    if not m.text[0].isupper() or not before or before[-1] in ".;:!?|·•" or block.text[m.end:m.end + 1] == "&":
        return False                                             # "R&D" is not R
    return len(m.text) > 3 or before.split()[-1].lower() in {"using", "in", "with", "and", "or", "via"}


def uses(resume: ResumeText, taxonomy: dict[str, dict]) -> dict[str, tuple[Use, ...]]:
    """Every skill of the taxonomy the resume names, and where."""
    found: dict[str, dict[Use, None]] = {}
    for block in _blocks(resume):
        mentions = all_mentions(block.text, taxonomy, case_rules=True)
        for m in mentions:
            if _counts(block, m, mentions):
                found.setdefault(m.skill, {})[Use(block.line_at(m.start), block.place(m.start))] = None
    return {s: tuple(u) for s, u in found.items()}


def word_uses(resume: ResumeText, word: str) -> tuple[Use, ...]:
    """The same for a word the taxonomy does not know. Whole words, capitals ignored."""
    rx = _pattern(re.sub(r"\s+", " ", word.strip().lower()))
    return tuple(dict.fromkeys(Use(b.line_at(m.start()), b.place(m.start()))
                               for b in _blocks(resume) for m in rx.finditer(b.text.lower())))


def term_uses(term: Term, resume: ResumeText, skills: Mapping[str, tuple[Use, ...]]) -> tuple[Use, ...]:
    return skills.get(term.skill, ()) if term.skill else word_uses(resume, term.name)


def best(found: Sequence[Use]) -> Place | None:
    return max((u.place for u in found), key=_RANK.__getitem__, default=None)


# ---- reading a question ----------------------------------------------------------------------

@dataclass(frozen=True)
class Question:
    terms: tuple[Term, ...]
    any_of: bool                    # "Docker or Podman"
    at_work: bool
    complete: bool                  # the terms are all it asks for


_AT_WORK = re.compile(r"\bat work\b|\bin (?:a|their|any) jobs?\b|\bday-to-day\b|\bon the job\b|\bhands-on\b|\bprofessionally\b"
                      r"|ในงาน|ทำงานจริง|ในการทำงาน|ตอนทำงาน", re.I)
_FILLER = frozenset("""
a all an and any anybody anyone are at both can candidate candidates day-to-day did do does ever experience
experienced find for has hands-on have hold in is job jobs know knowledge knows list me on or our people person
please pool professionally real resume resumes show skill skilled skills some somebody someone that the their
there these they to us use used user uses using we well what which who whose with work worked working works applied
""".split())
_THAI_FILLER = sorted("""ใครบ้าง ใคร คนไหน ผู้สมัคร คนที่ คน ที่ เคยใช้ เคย ใช้ มี ประสบการณ์ ทักษะ ด้าน รู้จัก รู้ เป็น ทำงานจริง
ในการทำงาน ตอนทำงาน ในงาน ทำงาน งาน จริง ใน การ ด้วย บ้าง และ กับ หรือ ทั้ง หา ค้นหา ขอ รายชื่อ อยู่ คลัง เรซูเม่ ๆ ครับ ค่ะ คะ ไหม มั้ย"""
                      .split(), key=len, reverse=True)
_THAI = re.compile(r"[\u0e00-\u0e7f]")
_WORD = re.compile(r"[A-Za-z0-9][\w+#./&-]*|[\u0e00-\u0e7f]+")
_USED = re.compile(r"(?:\b(?:use[ds]?|using|knows?)|ใช้|รู้จัก)\s*$", re.I)


def ask(question: str, taxonomy: dict[str, dict]) -> Question:
    """What the question looks for, by rules."""
    text = re.sub(r"\bas well as\b", "and", question.strip().rstrip("?!. "), flags=re.I)
    skills = [m for m in all_mentions(text, taxonomy, case_rules=True)
              if not (m.gated and m.text.islower() and m.text != taxonomy[m.skill]["canonical"])]    # "who can go abroad"
    rest = list(text)
    for m in skills:
        rest[m.start:m.end] = "\x00" * (m.end - m.start)
    terms = [Term(taxonomy[m.skill]["canonical"], m.skill) for m in skills]
    left: list[re.Match] = []
    plain = "".join(rest)
    for word in _THAI_FILLER:
        plain = plain.replace(word, " " * len(word))
    for w in _WORD.finditer(plain):
        if w.group().lower().rstrip(".-/") not in _FILLER:
            left.append(w)
    joined = "".join(rest)
    either, both = re.search(r"\bor\b|หรือ", joined, re.I), re.search(r"\band\b|และ|กับ", joined, re.I)
    if left and _is_a_name(text, plain, left):
        terms.append(Term(text[left[0].start():left[-1].end()].rstrip(".,/-")))
        left = []
    return Question(tuple(dict.fromkeys(terms)), bool(either), _AT_WORK.search(text) is not None,
                    complete=bool(terms) and not left and not (either and both))


def _is_a_name(text: str, plain: str, left: list[re.Match]) -> bool:
    """What is left over is one name the taxonomy lacks: "Qlik Sense", "COBOL", or "used jira"."""
    first, last = left[0].start(), left[-1].end()
    words = [w.group() for w in left]
    if len(words) > 3 or len(re.findall(r"\S+", text[first:last])) != len(words) or any(_THAI.search(w) for w in words):
        return False
    if degree_level(text) or all(w.isdigit() for w in words):
        return False                                             # "a Master's", "5 years": not names to look for
    if all(re.search(r"[A-Z+#]", w) for w in words) and (first > 0 or len(text) == last):
        return True
    return len(words) == 1 and _USED.search(text[:first]) is not None


# ---- the answer --------------------------------------------------------------------------------

@dataclass(frozen=True)
class Hit:
    rid: str
    place: Place
    lines: tuple[int, ...]          # at most MAX_LINES, best place first


MAX_LINES = 3


def search(q: Question, resumes: Mapping[str, ResumeText],
           skills: Mapping[str, Mapping[str, tuple[Use, ...]]]) -> list[Hit]:
    """Everyone who names what the question names. `skills`: uses() of each resume."""
    hits = []
    for rid, resume in resumes.items():
        found = [term_uses(t, resume, skills[rid]) for t in q.terms]
        places = [best(f) for f in found]
        named = [p for p in places if p]
        if not named or (not q.any_of and len(named) < len(places)):
            continue
        place = (max if q.any_of else min)(named, key=_RANK.__getitem__)
        ranked = [sorted(f, key=lambda u: (-_RANK[u.place], u.line)) for f in found if f]
        lines: dict[int, None] = {}
        for n in range(MAX_LINES):                               # one line for each term first
            for r in ranked:
                if n < len(r) and len(lines) < MAX_LINES:
                    lines[r[n].line] = None
        hits.append(Hit(rid, place, tuple(sorted(lines))))
    return sorted(hits, key=lambda h: (-_RANK[h.place], h.rid))
