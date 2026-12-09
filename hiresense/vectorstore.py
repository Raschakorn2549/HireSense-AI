"""Step 4.0 — where chunk vectors live, behind one small interface.

    VectorStore.add(ids, vectors)  ->  .search(query, k)  ->  [(id, cosine similarity), ...]

ExactStore     numpy, every vector compared: the reference. Nothing to install, nothing saved.
SqliteVecStore sqlite-vec 0.1.9 (a vec0 table, cosine distance) in one SQLite file. The search
               is exact too: its top 20 equalled brute force in 50 of 50 checks (2026-12-09),
               and tests/test_vectorstore.py keeps checking it against ExactStore.

Results are ordered by similarity, highest first; equal similarities by id, so a run gives the
same order every time. Phase 6 can add a pgvector store behind the same interface.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np


class VectorStore(Protocol):
    dim: int

    def add(self, ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> None: ...
    def search(self, query: Sequence[float], k: int) -> list[tuple[str, float]]: ...
    def delete(self, ids: Sequence[str]) -> None: ...
    def __len__(self) -> int: ...


def _unit(vectors: Sequence[Sequence[float]], dim: int) -> np.ndarray:
    a = np.asarray(vectors, dtype=np.float32).reshape(-1, dim)
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("a zero vector has no direction: cosine is undefined")
    return a / norms


def _ranked(pairs: list[tuple[str, float]], k: int) -> list[tuple[str, float]]:
    return sorted(pairs, key=lambda p: (-p[1], p[0]))[:k]


class ExactStore:
    """Every vector compared with the query. The reference the other stores are tested against."""

    def __init__(self, dim: int):
        self.dim = dim
        self._ids: list[str] = []
        self._vectors = np.zeros((0, dim), dtype=np.float32)

    def add(self, ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> None:
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors differ in length")
        if set(ids) & set(self._ids) or len(set(ids)) < len(ids):
            raise ValueError("ids must be new and unique")
        unit = _unit(vectors, self.dim)          # may refuse: nothing is changed before this
        self._ids += list(ids)
        self._vectors = np.vstack([self._vectors, unit])

    def search(self, query: Sequence[float], k: int) -> list[tuple[str, float]]:
        if not self._ids:
            return []
        sims = self._vectors @ _unit([query], self.dim)[0]
        return _ranked([(i, float(s)) for i, s in zip(self._ids, sims)], k)

    def delete(self, ids: Sequence[str]) -> None:
        drop = set(ids)
        keep = [n for n, i in enumerate(self._ids) if i not in drop]
        self._ids = [self._ids[n] for n in keep]
        self._vectors = self._vectors[keep]

    def __len__(self) -> int:
        return len(self._ids)


class SqliteVecStore:
    """A vec0 table (cosine distance) plus a table mapping our string ids to SQLite rowids."""

    def __init__(self, dim: int, path: Path | str = ":memory:"):
        import sqlite_vec            # imported here: the rest of hiresense does not need it

        self.dim = dim
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path))
        self._db.enable_load_extension(True)
        sqlite_vec.load(self._db)
        self._db.enable_load_extension(False)
        self._serialize = sqlite_vec.serialize_float32
        self._db.execute("CREATE TABLE IF NOT EXISTS ids (rowid INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL)")
        self._db.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS vecs USING vec0(e float[{dim}] distance_metric=cosine)")

    def add(self, ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> None:
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors differ in length")
        unit = _unit(vectors, self.dim)
        try:
            with self._db:
                for i, v in zip(ids, unit):
                    rowid = self._db.execute("INSERT INTO ids(id) VALUES (?)", (i,)).lastrowid
                    self._db.execute("INSERT INTO vecs(rowid, e) VALUES (?, ?)", (rowid, self._serialize(v.tolist())))
        except sqlite3.IntegrityError as exc:
            raise ValueError("ids must be new and unique") from exc

    def search(self, query: Sequence[float], k: int) -> list[tuple[str, float]]:
        if k <= 0 or not len(self):
            return []
        q = _unit([query], self.dim)[0]
        # Ask for a few more than k, so ids tied at the k-th place can be ordered by id.
        rows = self._db.execute(
            "SELECT ids.id, v.distance FROM (SELECT rowid, distance FROM vecs WHERE e MATCH ? AND k = ?) v "
            "JOIN ids ON ids.rowid = v.rowid", (self._serialize(q.tolist()), min(len(self), k + 10))).fetchall()
        return _ranked([(i, 1.0 - d) for i, d in rows], k)

    def delete(self, ids: Sequence[str]) -> None:
        with self._db:
            for i in ids:
                row = self._db.execute("SELECT rowid FROM ids WHERE id = ?", (i,)).fetchone()
                if row:
                    self._db.execute("DELETE FROM vecs WHERE rowid = ?", row)
                    self._db.execute("DELETE FROM ids WHERE rowid = ?", row)

    def __len__(self) -> int:
        return self._db.execute("SELECT count(*) FROM ids").fetchone()[0]

    def close(self) -> None:
        self._db.close()
