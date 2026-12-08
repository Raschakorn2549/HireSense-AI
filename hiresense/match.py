"""Step 3.3 — score one resume against one job: the matchers B0–B2.

    resume ──► Doc (text with identity and personal data removed) ─┐
                                                                    ├─► Matcher.score() ──► Match(score, reasons)
    job ─────► Job (description text; for IT jobs also the spec) ──┘

Scoring is a pure function of (resume, job, settings): no model call, no file access. What a
matcher learns from documents (TF-IDF / BM25 statistics) is fitted once with `fit` and passed in
as settings, so the same statistics can be fitted on dev and reused on test (findings #11).

    B0  RandomMatcher  a hash of the texts: the floor every method must beat
    B1  RulesMatcher   taxonomy skills + years + degree (IT jobs only: the taxonomy is tech)
    B2  TfidfMatcher, Bm25Matcher   word overlap, weighted by how rare each word is
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from typing import Protocol

from hiresense.baseline import extract_education, extract_jobs, extract_skills
from hiresense.pdf_text import IDENTITY_SECTIONS, ResumeText
from hiresense.redact import redact


@dataclass(frozen=True)
class Doc:
    id: str
    text: str                               # what text matchers read
    resume: ResumeText | None = None        # numbered lines, for B1 (sections, line numbers)
    sections: tuple[tuple[str, str], ...] = ()   # (education | skills | experience, text), for B3 per section


@dataclass(frozen=True)
class Job:
    id: str
    text: str                               # the job description
    spec: dict | None = None                # dataset/jobs/job-00N.yaml (IT jobs only)


@dataclass(frozen=True)
class Match:
    score: float
    reasons: tuple[str, ...] = ()


class Matcher(Protocol):
    name: str

    def score(self, doc: Doc, job: Job) -> Match: ...


def matchable_text(resume: ResumeText, private: bool = True) -> str:
    """The text every matcher reads. With `private` (the default), identity sections (name,
    contact, pronouns, personal details) are left out and personal data elsewhere is removed
    (findings #9, #10). private=False is only for measuring what that protection is worth."""
    if not private:
        return "\n".join(line.text for line in resume.lines)
    text = "\n".join(line.text for line in resume.lines if line.section not in IDENTITY_SECTIONS)
    return redact(text).text


# The three parts CareerCorpus gives (education / skills / experience); a PDF resume's sections
# are put into them so that B3 can embed each part on its own. Other sections are left out there.
SECTION_GROUPS = {
    "education": ("education", "certifications"),
    "skills": ("skills", "summary", "languages"),
    "experience": ("experience", "projects", "achievements"),
}


def section_texts(resume: ResumeText, private: bool = True) -> tuple[tuple[str, str], ...]:
    out = []
    for group, names in SECTION_GROUPS.items():
        text = "\n".join(line.text for line in resume.lines if line.section in names)
        out.append((group, redact(text).text if private else text))
    return tuple(out)


def resume_doc(doc_id: str, resume: ResumeText, private: bool = True) -> Doc:
    return Doc(doc_id, matchable_text(resume, private), resume, section_texts(resume, private))


# ---- B0 ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class RandomMatcher:
    """A pseudo-random score from the texts themselves. Keyed by text, not by id, so two
    resumes that read the same get the same score: B0 is unfair only if its input is."""
    seed: str = "b0"
    name: str = "B0-random"

    def score(self, doc: Doc, job: Job) -> Match:
        digest = hashlib.sha256(f"{self.seed}\x00{job.text}\x00{doc.text}".encode()).digest()
        return Match(int.from_bytes(digest[:8], "big") / 2**64)


# ---- B1 ----------------------------------------------------------------------------------

DEGREE_RANK = {"high_school": 0, "vocational": 1, "bachelor": 2, "master": 3, "phd": 4}


@dataclass(frozen=True)
class RulesMatcher:
    """What a recruiter's checklist does: required and preferred skills, years, degree.

    A skill used in experience counts 1, a skill only in the skills list or summary 0.5, a skill
    the resume only wants to learn 0 (rules-v2 reads intent). Years are the union of the job
    date ranges up to `today`. Weights are fixed here, not tuned.
    """
    taxonomy: dict = field(hash=False)
    today: date = date(2026, 12, 1)
    weights: tuple[float, float, float, float] = (0.6, 0.2, 0.1, 0.1)   # required, preferred, years, degree
    name: str = "B1-rules"
    # what was read from each resume, so ranking one pool for several jobs reads it once
    _read: dict = field(default_factory=dict, compare=False, hash=False, repr=False)

    def _facts(self, resume: ResumeText) -> tuple[dict, float, list[int]]:
        if resume not in self._read:
            held = {s.id: s for s in extract_skills(resume, self.taxonomy, intent=True)}
            levels = [DEGREE_RANK[e.degree] for e in extract_education(resume)]
            self._read[resume] = (held, self.years(resume), levels)
        return self._read[resume]

    def score(self, doc: Doc, job: Job) -> Match:
        if job.spec is None or doc.resume is None:
            raise ValueError("B1 needs an IT job spec and the resume's lines")
        spec = job.spec
        held, years, levels = self._facts(doc.resume)

        def credit(sid: str) -> float:
            if sid not in held:
                return 0.0
            return 0.5 if held[sid].listed_only else 1.0

        reasons = []
        required = spec.get("required_skills", [])
        preferred = spec.get("preferred_skills", [])
        for sid in required:
            if sid in held:
                kind = "listed only" if held[sid].listed_only else "used"
                reasons.append(f"required {sid} {kind} (L{', L'.join(map(str, held[sid].lines))})")
            else:
                reasons.append(f"required {sid} missing")
        req = sum(map(credit, required)) / len(required) if required else 1.0
        pref = sum(map(credit, preferred)) / len(preferred) if preferred else 1.0

        need = (spec.get("experience") or {}).get("min_years") or 0
        years_fit = 1.0 if years >= need else years / need
        reasons.append(f"{years:.1f} years (needs {need}+)")

        want = (spec.get("education") or {}).get("min_degree")
        if want is None:
            degree_fit = 1.0
        elif not levels:
            degree_fit = 0.0
            reasons.append(f"no degree found (needs {want})")
        else:
            best = max(levels)
            degree_fit = 1.0 if best >= DEGREE_RANK[want] else 0.5
            reasons.append(f"degree level {best} (needs {DEGREE_RANK[want]})")

        w_req, w_pref, w_years, w_degree = self.weights
        total = w_req * req + w_pref * pref + w_years * years_fit + w_degree * degree_fit
        return Match(total, tuple(reasons))

    def years(self, resume: ResumeText) -> float:
        """Months covered by at least one job, so overlapping jobs are not counted twice."""
        months: set[int] = set()
        end_of_today = self.today.year * 12 + self.today.month - 1
        for job in extract_jobs(resume):
            start = _month_index(job.start)
            end = end_of_today if job.current or job.end is None else _month_index(job.end)
            if start is not None and end is not None:
                months.update(range(start, min(end, end_of_today) + 1))
        return len(months) / 12


def _month_index(value: str | None) -> int | None:
    if not value:
        return None
    year, _, month = value.partition("-")
    return int(year) * 12 + (int(month) - 1 if month else 0)


# ---- B2 ----------------------------------------------------------------------------------

_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#]*(?:\.[a-z0-9+#]+)*")
STOPWORDS = frozenset("""
a about above after all also an and any are as at be been being but by can could did do does
for from had has have having he her his how i if in into is it its may me more most my no not
of on or our out over own she so some such than that the their them then there these they this
those through to too under up very was we were what when where which while who will with would
you your
""".split())


@lru_cache(maxsize=None)
def tokens(text: str) -> tuple[str, ...]:
    """Lower-cased words; keeps c++, c#, node.js, asp.net together; drops stop words."""
    return tuple(t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS)


@lru_cache(maxsize=None)
def _counts(text: str) -> Counter:
    return Counter(tokens(text))


@dataclass(frozen=True)
class Stats:
    """What B2 learns from a set of documents: how many contain each word, and their length."""
    n_docs: int
    df: dict = field(hash=False)
    avg_len: float


def fit(texts: list[str]) -> Stats:
    if not texts:
        raise ValueError("fit needs at least one document")
    df: Counter = Counter()
    for text in texts:
        df.update(set(tokens(text)))
    return Stats(len(texts), dict(df), sum(len(tokens(t)) for t in texts) / len(texts))


@dataclass(frozen=True)
class TfidfMatcher:
    """Cosine similarity of TF-IDF vectors: tf = 1 + log(count), idf = log((1+N)/(1+df)) + 1."""
    stats: Stats
    name: str = "B2-tfidf"

    def _vector(self, text: str) -> dict[str, float]:
        n = self.stats.n_docs
        return {t: (1 + math.log(c)) * (math.log((1 + n) / (1 + self.stats.df.get(t, 0))) + 1)
                for t, c in _counts(text).items()}

    def score(self, doc: Doc, job: Job) -> Match:
        a, b = self._vector(job.text), self._vector(doc.text)
        shared = {t: a[t] * b[t] for t in a.keys() & b.keys()}
        norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
        if not norm:
            return Match(0.0)
        top = sorted(shared, key=lambda t: (-shared[t], t))[:5]
        return Match(sum(shared.values()) / norm, tuple(f"shares '{t}'" for t in top))


@dataclass(frozen=True)
class Bm25Matcher:
    """Okapi BM25 with the job's distinct words as the query.

    idf = log(1 + (N - df + 0.5) / (df + 0.5)); a word's weight saturates with k1 and long
    resumes are discounted by b. Scores are not on a 0–1 scale: compare them within one job.
    """
    stats: Stats
    k1: float = 1.2
    b: float = 0.75
    name: str = "B2-bm25"

    def score(self, doc: Doc, job: Job) -> Match:
        counts = _counts(doc.text)
        length = sum(counts.values())
        n = self.stats.n_docs
        norm = self.k1 * (1 - self.b + self.b * length / self.stats.avg_len) if self.stats.avg_len else self.k1
        parts = {}
        for term in set(tokens(job.text)):
            tf = counts.get(term, 0)
            if tf:
                df = self.stats.df.get(term, 0)
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                parts[term] = idf * tf * (self.k1 + 1) / (tf + norm)
        top = sorted(parts, key=lambda t: (-parts[t], t))[:5]
        return Match(sum(parts.values()), tuple(f"matches '{t}'" for t in top))
