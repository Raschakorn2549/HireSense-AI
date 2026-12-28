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

It also takes what must not be there and years of work: "Python but not Java, at least 3 years".
Who is left out for naming Java, and whose dates cannot be read, is told beside the answer. Years
are of all jobs together: a resume does not say how long somebody used a skill.

`complete` says that the question asks for nothing else. "Who has built Power BI dashboards for a
bank?" is not complete: the model answers it, and the list of everyone who names Power BI is
shown beside that. Nobody is left out silently: a doubtful mention goes to a group, not away.

Input is always the private view (judge.private_view): a name or a religion cannot be searched.
A name split by a line break ("Power / BI") is found: a section is read as one text.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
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
    without: tuple[Term, ...] = ()  # none of these may be named
    without_at_work: bool = False   # "has not used Java at work": naming it elsewhere is fine
    min_years: float | None = None  # of work, all jobs together
    max_years: float | None = None


_AT_WORK = re.compile(r"\bat work\b|\bin (?:a|their|any) jobs?\b|\bday-to-day\b|\bon the job\b|\bhands-on\b|\bprofessionally\b"
                      r"|ในงาน|ทำงานจริง|ในการทำงาน|ตอนทำงาน", re.I)
_FILLER = frozenset("""
a all an and any anybody anyone are at both can candidate candidates day-to-day did do does ever experience
experienced familiar find for has hands-on have hold in is job jobs know knowledge knows list me on or our people person
please pool professionally real resume resumes show skill skilled skills some somebody someone that the their
there these they to us use used user uses using we well what which who whose with work worked working works applied
""".split())
_THAI_FILLER = sorted("""ใครบ้าง ใคร คนไหน ผู้สมัคร คนที่ คน ที่ เคยใช้ เคย ใช้ มี ประสบการณ์ ทักษะ ด้าน รู้จัก รู้ เป็น ทำงานจริง
ในการทำงาน ตอนทำงาน ในงาน ทำงาน งาน จริง ใน การ ด้วย บ้าง และ กับ หรือ ทั้ง หา ค้นหา ขอ รายชื่อ อยู่ คลัง เรซูเม่ ๆ ครับ ค่ะ คะ ไหม มั้ย แต่ ได้"""
                      .split(), key=len, reverse=True)
_THAI = re.compile(r"[\u0e00-\u0e7f]")
_WORD = re.compile(r"[A-Za-z0-9][\w+#./&-]*|[\u0e00-\u0e7f]+")
_USED = re.compile(r"(?:\b(?:use[ds]?|using|knows?)|ใช้|รู้จัก)\s*$", re.I)


# ---- "at least 3 years"

_N = r"(\d{1,2}(?:\.\d)?)"
_YEAR = r"\s*\+?\s*(?:years?|yrs?|ปี)(?![\w\u0e00-\u0e7f]*\s*old\b)"
_OF_WORK = (r"(?:\s*(?:or more|or above|and above|or less|or fewer|ขึ้นไป|ลงมา))?"
            r"(?:\s*(?:of|in)?\s*(?:(?:total|work(?:ing)?|professional|relevant)\s+)*(?:experience|work\b)|\s*(?:of\s+)?in total)?(?:\s*(?:of|with|using)\b)?")
_BEFORE = r"(?:\b(?:with|has|have|and)\s+)?(?:(?:มี)?(?:ประสบการณ์|อายุงาน|ทำงานมา|ทำงาน)\s*(?:ทำงาน\s*)?(?:รวม\s*)?)?"
_BETWEEN = re.compile(rf"{_BEFORE}(?:between\s+|from\s+|ระหว่าง\s*|ตั้งแต่\s*)?{_N}\s*(?:-|–|to|and|ถึง)\s*{_N}{_YEAR}{_OF_WORK}", re.I)
_AT_MOST = re.compile(rf"{_BEFORE}(?:(?:at most|up to|no more than|not more than|maximum(?: of)?|max|less than|fewer than|under|below|"
                      rf"ไม่เกิน|ไม่มากกว่า|สูงสุด|(?<!ไม่)น้อยกว่า|(?<!ไม่)ต่ำกว่า)\s*{_N}{_YEAR}{_OF_WORK}"
                      rf"|{_N}\s*(?:years?|yrs?|ปี)\s*(?:or less|or fewer|ลงมา)(?:\s+of\s+(?:work\s+)?experience)?)", re.I)
_AT_LEAST = re.compile(rf"{_BEFORE}(?:(?:at least|minimum(?: of)?|min|not less than|no less than|more than|over|"
                       rf"อย่างน้อย|ไม่น้อยกว่า|ไม่ต่ำกว่า|มากกว่า|เกิน|ตั้งแต่)\s*)?{_N}{_YEAR}{_OF_WORK}", re.I)


def _years(text: str) -> tuple[str, float | None, float | None]:
    """The question without its years of work, and those years. "Over 3" is read as 3 or more: the page says which."""
    for rx, low, high in ((_BETWEEN, 1, 2), (_AT_MOST, None, 1), (_AT_LEAST, 1, None)):
        if m := rx.search(text):
            got = [float(x) for x in m.groups() if x]
            return (text[:m.start()] + " , " + text[m.end():], got[low - 1] if low else None, got[high - 1] if high else None)
    return text, None, None


# ---- "but not Java"

_NOT = re.compile(r"\b(?:not|no|never|without|except|excluding|(?:do|does|did|has|have|is)n['’]t)\b(?!\s+only)"
                  r"|ไม่(?:ต้องการ|เอา|ได้|เคย|มี|ใช่|ใช้|รู้จัก)*(?:ใช้|มี)?|ยกเว้น", re.I)
# What follows is wanted again: "not Java but Python".
_AGAIN = re.compile(r"\bbut\b|,\s*with\b|\b(?:and|who)\s+(?:has|have|knows?|uses?|used)\b|แต่|และ(?:มี|ใช้|เคยใช้)|ที่(?:มี|ใช้|เคยใช้)", re.I)
_OR_NOT = re.compile(r"หรือ(?:ไม่|เปล่า|ยัง)\s*$")                     # "ใช้ Docker ได้หรือไม่" is only a question
_JOINS = re.compile(r"^(?:\s|[,;]|\b(?:and|but|or)\b|และ|แต่|กับ|หรือ)+|(?:\s|[,;]|\b(?:and|but|or|with|who)\b|และ|แต่|กับ|หรือ|ที่)+$", re.I)


def _parts(text: str) -> list[tuple[bool, str]]:
    """The question cut into what is wanted (True) and what is not."""
    cuts = sorted([(m.start(), m.end(), False) for m in _NOT.finditer(text)] + [(m.start(), m.end(), True) for m in _AGAIN.finditer(text)])
    if not any(not wanted for *_, wanted in cuts):
        return [(True, text)]
    out, wanted, start = [], True, 0
    for a, b, now in cuts:
        if a < start or now and wanted:
            continue
        out.append((wanted, text[start:a]))
        wanted, start = now, b
    return [*out, (wanted, text[start:])]


@dataclass(frozen=True)
class _Part:
    terms: tuple[Term, ...]
    either: bool
    at_work: bool
    clear: bool                     # nothing is left that was not understood


def _part(text: str, taxonomy: dict[str, dict], opens: bool) -> _Part:
    """`opens`: the question begins here, where a capital letter says nothing."""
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
    if left and _is_a_name(text, left, opens):
        terms.append(Term(text[left[0].start():left[-1].end()].rstrip(".,/-")))
        left = []
    return _Part(tuple(dict.fromkeys(terms)), bool(either), _AT_WORK.search(text) is not None, not left and not (either and both))


def ask(question: str, taxonomy: dict[str, dict]) -> Question:
    """What the question looks for, by rules."""
    text = re.sub(r"\bas well as\b", "and", question.strip().rstrip("?!. "), flags=re.I)
    text, low, high = _years(_OR_NOT.sub("", text))
    cut = _parts(text)
    if low is not None or high is not None or len(cut) > 1:          # a plain question is read as it is
        cut = [(wanted, _JOINS.sub("", x)) for wanted, x in cut]
    read = [(wanted, _part(x, taxonomy, n == 0)) for n, (wanted, x) in enumerate(cut)]
    yes, no = [p for wanted, p in read if wanted], [p for wanted, p in read if not wanted]
    terms = tuple(dict.fromkeys(t for p in yes for t in p.terms))
    without = tuple(dict.fromkeys(t for p in no for t in p.terms))
    either = any(p.either for p in yes)
    complete = (bool(terms or without) or low is not None or high is not None) and all(p.clear for p in yes + no) \
        and all(p.terms for p in no) and not set(terms) & set(without) \
        and not (either and sum(bool(p.terms) for p in yes) > 1) \
        and not (low is not None and high is not None and low > high)
    return Question(terms, either, any(p.at_work for p in yes), complete, without, any(p.at_work for p in no), low, high)


def _is_a_name(text: str, left: list[re.Match], opens: bool = True) -> bool:
    """What is left over is one name the taxonomy lacks: "Qlik Sense", "COBOL", or "used jira"."""
    first, last = left[0].start(), left[-1].end()
    words = [w.group() for w in left]
    if len(words) > 3 or len(re.findall(r"\S+", text[first:last])) != len(words) or any(_THAI.search(w) for w in words):
        return False
    if degree_level(text) or all(w.isdigit() for w in words):
        return False                                             # "a Master's", "5 years": not names to look for
    if all(re.search(r"[A-Z+#]", w) for w in words) and (first > 0 or len(text) == last or not opens):
        return True
    return len(words) == 1 and _USED.search(text[:first]) is not None


# ---- the answer --------------------------------------------------------------------------------

@dataclass(frozen=True)
class Hit:
    rid: str
    place: Place | None             # None: the question names nothing to look for
    lines: tuple[int, ...]          # at most MAX_LINES, best place first


MAX_LINES = 3


@dataclass(frozen=True)
class Found:
    hits: list[Hit]
    unsure: list[Hit]               # fit, but their years of work could not be read
    left_out: list[Hit]             # would fit, but name what the question leaves out; with those lines


def _lines(found: Sequence[Sequence[Use]]) -> tuple[int, ...]:
    ranked = [sorted(f, key=lambda u: (-_RANK[u.place], u.line)) for f in found if f]
    lines: dict[int, None] = {}
    for n in range(MAX_LINES):                                   # one line for each term first
        for r in ranked:
            if n < len(r) and len(lines) < MAX_LINES:
                lines[r[n].line] = None
    return tuple(sorted(lines))


def look(q: Question, resumes: Mapping[str, ResumeText], skills: Mapping[str, Mapping[str, tuple[Use, ...]]],
         years: Mapping[str, float | None] | None = None) -> Found:
    """Everyone the question fits. `skills`: uses() of each resume. `years`: worked, None if unknown."""
    out = Found([], [], [])
    timed = q.min_years is not None or q.max_years is not None
    for rid, resume in resumes.items():
        found = [term_uses(t, resume, skills[rid]) for t in q.terms]
        named = [p for p in map(best, found) if p]
        if q.terms and (not named or not q.any_of and len(named) < len(found)):
            continue
        worked = (years or {}).get(rid) if timed else None
        if worked is not None and not (q.min_years or 0) <= worked <= (q.max_years if q.max_years is not None else worked):
            continue
        place = (max if q.any_of else min)(named, key=_RANK.__getitem__) if named else None
        # Somebody who only learns Java, or says they lack it, does not have it.
        held = [[u for u in term_uses(t, resume, skills[rid]) if u.place == "work" or u.place == "other" and not q.without_at_work]
                for t in q.without]
        if any(held):
            out.left_out.append(Hit(rid, place, _lines(held)))
        else:
            (out.unsure if timed and worked is None else out.hits).append(Hit(rid, place, _lines(found)))
    for hits in (out.hits, out.unsure, out.left_out):
        hits.sort(key=lambda h: (-_RANK[h.place] if h.place else 0, h.rid))
    return out


def search(q: Question, resumes: Mapping[str, ResumeText], skills: Mapping[str, Mapping[str, tuple[Use, ...]]]) -> list[Hit]:
    return look(q, resumes, skills).hits


# ---- when nobody fits --------------------------------------------------------------------------

Change = Literal["any", "fewer", "years", "without", "related"]


@dataclass(frozen=True)
class Nearby:
    """Another question that somebody does fit. HR chooses it: nothing is widened without being asked."""
    change: Change
    question: str
    asks: Question
    people: int


def phrase(q: Question) -> str:
    """The question in words that ask() reads back as the same."""
    names = (" or " if q.any_of else " and ").join(t.name for t in q.terms)
    text = f"Who has used {names}{' at work' if q.at_work else ''}" if q.terms else ""
    if q.without:
        no = f"not used {' or '.join(t.name for t in q.without)}{' at work' if q.without_at_work else ''}"
        text += f", but {no}" if text else f"Who has {no}"
    low, high = q.min_years, q.max_years
    if low is not None or high is not None:
        span = f"{low:g} to {high:g}" if low is not None and high is not None else f"at least {low:g}" if low is not None else f"at most {high:g}"
        text += f"{', with' if text else 'Who has'} {span} years of experience"
    return text + "?"


def fits(q: Question, hits: Sequence[Hit]) -> list[Hit]:
    """Those who show what was asked: not the ones who only learn it, nor, for "at work", only list it."""
    return [h for h in hits if h.place != "learning" and (h.place != "other" or not q.at_work)]


def _related(skill: str | None, taxonomy: dict[str, dict]) -> tuple[list[str], list[str]]:
    """Skills of the same kind for the same thing (Tableau, Power BI: tools for data visualization),
    then those the taxonomy calls related."""
    if skill not in taxonomy:
        return [], []
    mine = taxonomy[skill]
    near = [x for x in mine.get("related", []) if x in taxonomy]
    aims = [x for x in near if taxonomy[x].get("category") == "concept"] or near      # deep learning, rather than Python
    same = [x for x, e in taxonomy.items() if x != skill and e.get("category") == mine.get("category")
            and set(e.get("related", [])) & set(aims)]
    return same, [x for x in near if x not in same]


def nearby(q: Question, resumes: Mapping[str, ResumeText], skills: Mapping[str, Mapping[str, tuple[Use, ...]]],
           years: Mapping[str, float | None], taxonomy: dict[str, dict], related: int = 3) -> list[Nearby]:
    """Questions one step away from `q`, each with how many people fit it."""
    options: list[tuple[Change, Question]] = []
    if q.min_years is not None or q.max_years is not None:
        options.append(("years", replace(q, min_years=None, max_years=None)))
    if q.without:
        options.append(("without", replace(q, without=(), without_at_work=False)))
    if len(q.terms) > 1 and not q.any_of:
        options += [("fewer", replace(q, terms=c)) for c in combinations(q.terms, len(q.terms) - 1)]
        options.append(("any", replace(q, any_of=True)))
    same: list[tuple[Change, Question]] = []
    near: list[tuple[Change, Question]] = []
    for n, t in enumerate(q.terms):
        for swaps, ids in zip((same, near), _related(t.skill, taxonomy)):
            others = [Term(taxonomy[x]["canonical"], x) for x in ids]
            swaps += [("related", replace(q, terms=(*q.terms[:n], o, *q.terms[n + 1:]))) for o in others if o not in q.terms + q.without]

    def count(options: list) -> list[Nearby]:
        out = []
        for change, asks in options:
            text = phrase(asks)
            if (asks.terms or asks.without or asks.min_years is not None or asks.max_years is not None) and ask(text, taxonomy) == asks \
                    and (people := len(fits(asks, look(asks, resumes, skills, years).hits))):
                out.append(Nearby(change, text, asks, people))
        return out
    swapped = [x for swaps in (same, near) for x in sorted(count(swaps), key=lambda x: -x.people)]
    return count(options) + swapped[:related]
