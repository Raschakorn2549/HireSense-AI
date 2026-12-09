"""Step 4.0 — vector stores: the same contract for each, and sqlite-vec checked against exact search."""

from __future__ import annotations

import random

import pytest

from hiresense.vectorstore import ExactStore, SqliteVecStore

STORES = [ExactStore, SqliteVecStore]


def random_vectors(n: int, dim: int, seed: int = 1) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n)]


@pytest.mark.parametrize("make", STORES)
def test_add_search_delete(make):
    s = make(3)
    s.add(["a", "b", "c"], [[1, 0, 0], [0, 1, 0], [1, 1, 0]])
    assert len(s) == 3
    hits = s.search([1, 0.1, 0], 2)
    assert [i for i, _ in hits] == ["a", "c"]
    assert hits[0][1] == pytest.approx(0.995, abs=1e-3)        # cosine similarity, not distance
    s.delete(["a"])
    assert len(s) == 2 and [i for i, _ in s.search([1, 0, 0], 5)] == ["c", "b"]
    assert s.search([1, 0, 0], 0) == []


@pytest.mark.parametrize("make", STORES)
def test_scale_does_not_matter_and_ties_go_by_id(make):
    s = make(2)
    s.add(["z", "m", "a"], [[2, 0], [5, 0], [0.5, 0]])
    assert [i for i, _ in s.search([3, 0], 3)] == ["a", "m", "z"]


@pytest.mark.parametrize("make", STORES)
def test_bad_input_is_refused(make):
    s = make(2)
    s.add(["a"], [[1, 0]])
    with pytest.raises(ValueError):
        s.add(["a"], [[0, 1]])                                   # id already there
    with pytest.raises(ValueError):
        s.add(["b", "b"], [[0, 1], [1, 1]])                      # id twice
    with pytest.raises(ValueError):
        s.add(["c"], [[0, 0]])                                   # no direction
    with pytest.raises(ValueError):
        s.add(["d", "e"], [[0, 1]])
    assert len(s) == 1


@pytest.mark.parametrize("make", STORES)
def test_empty_store(make):
    assert make(4).search([1, 0, 0, 0], 3) == []


def test_sqlite_vec_equals_exact_search():
    dim, vectors = 32, random_vectors(500, 32)
    ids = [f"c{n:04d}" for n in range(len(vectors))]
    exact, vec = ExactStore(dim), SqliteVecStore(dim)
    exact.add(ids, vectors)
    vec.add(ids, vectors)
    for q in random_vectors(30, dim, seed=2):
        a, b = exact.search(q, 10), vec.search(q, 10)
        assert [i for i, _ in a] == [i for i, _ in b]
        assert [s for _, s in a] == pytest.approx([s for _, s in b], abs=1e-5)


def test_sqlite_vec_store_persists(tmp_path):
    path = tmp_path / "v.sqlite"
    s = SqliteVecStore(2, path)
    s.add(["a", "b"], [[1, 0], [0, 1]])
    s.close()
    again = SqliteVecStore(2, path)
    assert len(again) == 2 and again.search([0, 1], 1)[0][0] == "b"
