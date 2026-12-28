"""Step 6.7 — who is in the pool, as HR sees it: name, newest title, years, and what a resume names.

Read by rules (hiresense.screen), so it needs no model and no queue. A resume is read once and
kept until its file changes. For HR's pages only: the models get judge.private_view, as before.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from types import SimpleNamespace

from psycopg_pool import ConnectionPool

from hiresense import screen
from hiresense.find import Hit, Question, fits, look, nearby
from hiresense.store_pg import load_resumes
from hiresense.taxonomy import load_taxonomy


@dataclass(frozen=True)
class Person:
    card: screen.Card
    edits: dict | None                       # {"experience": [...], "education": [...]}, by HR
    read: tuple[SimpleNamespace, ...] = ()   # the profile's jobs, for a title the rules cannot see

    @property
    def jobs(self) -> list | None:
        """The jobs HR corrected, or None."""
        return None if self.edits is None else [SimpleNamespace(**j) for j in self.edits["experience"]]

    @property
    def degrees(self) -> list | None:
        return None if self.edits is None else [(e["degree"], e["lines"]) for e in self.edits["education"] if e["degree"]]

    @property
    def title(self) -> str | None:
        if self.jobs is None and self.card.title:
            # The rules know the dates, but not whether the words beside them are the title or the
            # employer. The model does, if it read the same job.
            span = max(self.card.spans, key=lambda s: (s.current, s.start))
            return next((j.title for j in self.read if j.title and j.start == span.start and j.current == span.current),
                        self.card.title)
        newest = max(self.read if self.jobs is None else self.jobs, key=lambda j: (j.current, j.start or ""), default=None)
        return newest.title if newest else None

    @property
    def years(self) -> float | None:
        return screen.years(self.card.spans if self.jobs is None else self.jobs, date.today())


class People:
    def __init__(self, db: ConnectionPool):
        self.db = db
        self._cards: dict[str, tuple[str, screen.Card]] = {}
        self._lock = threading.Lock()

    def all(self) -> dict[str, Person]:
        with self.db.connection() as conn:
            stored = dict(conn.execute("SELECT id, pdf_sha256 FROM resumes ORDER BY id").fetchall())
            edits = dict(conn.execute("SELECT resume_id, edits FROM profile_edits").fetchall())
            read = {rid: tuple(SimpleNamespace(**j) for j in jobs or ())
                    for rid, jobs in conn.execute("SELECT resume_id, extraction->'experience' FROM profiles").fetchall()}
        with self._lock:
            self._cards = {r: c for r, c in self._cards.items() if stored.get(r) == c[0]}
            if new := [r for r in stored if r not in self._cards]:
                taxonomy = load_taxonomy()[1]
                with self.db.connection() as conn:           # only those still there: one may just have been deleted
                    new = [r for r, in conn.execute("SELECT id FROM resumes WHERE id = ANY(%s)", (new,))]
                for rid, resume in load_resumes(self.db, new).items():
                    self._cards[rid] = (stored[rid], screen.card(resume, taxonomy))
            return {rid: Person(self._cards[rid][1], edits.get(rid), read.get(rid, ())) for rid in stored if rid in self._cards}

    def find(self, q: Question) -> dict:
        """The part of AskResult that needs no model: everyone the question fits, and what else HR
        should know. Of a question that asks for more, only what it names is looked for."""
        if not q.complete:
            q = replace(q, without=(), without_at_work=False, min_years=None, max_years=None)
        people = self.all()
        cards = {rid: p.card for rid, p in people.items()}
        private, skills = {r: c.private for r, c in cards.items()}, {r: c.skills for r, c in cards.items()}
        years = {r: p.years for r, p in people.items()}
        text = {r: {line.no: line.text for line in x.lines} for r, x in private.items()}

        def shown(hits: Sequence[Hit]) -> list[dict]:
            return [{"resume": h.rid, "place": h.place,
                     "quotes": [{"line": cards[h.rid].original[n], "quote": text[h.rid][n]} for n in h.lines]} for h in hits]
        found = look(q, private, skills, years) if q.complete or q.terms else look(q, {}, {})
        other = nearby(q, private, skills, years, load_taxonomy()[1]) if q.complete and not fits(q, found.hits) else []
        return {"terms": [t.name for t in q.terms], "any_of": q.any_of, "at_work": q.at_work, "without": [t.name for t in q.without],
                "without_at_work": q.without_at_work, "min_years": q.min_years, "max_years": q.max_years, "pool": len(cards),
                "mentions": shown(found.hits), "unsure": shown(found.unsure), "left_out": shown(found.left_out),
                "nearby": [{"change": x.change, "question": x.question, "terms": [t.name for t in x.asks.terms], "any_of": x.asks.any_of,
                            "people": x.people} for x in other]}
