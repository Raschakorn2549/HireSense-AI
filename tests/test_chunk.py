"""Step 4.3 — chunking and the chunk index. Hand-made resumes; no PDF, no model."""

from __future__ import annotations

import re

import pytest

from hiresense.chunk import chunks_for, section_chunks, uncovered, window_chunks
from hiresense.embed import HashEmbedder
from hiresense.pdf_text import Line, ResumeText
from hiresense.ragindex import ChunkIndex
from hiresense.vectorstore import ExactStore, SqliteVecStore


def resume(rows):
    return ResumeText("test", tuple(Line(i, 1, text, section) for i, (section, text) in enumerate(rows, 1)))


T1 = resume([("summary", "SUMMARY"), ("summary", "Data engineer building pipelines."),
             ("experience", "EXPERIENCE"),
             ("experience", "Data Engineer Apr 2025 – Present"), ("experience", "Acme Example Co"),
             ("experience", "Built Airflow jobs for nightly loads."),
             ("experience", "Junior Analyst Jan 2023 – Mar 2025"), ("experience", "Beta Example Co"),
             ("experience", "Wrote SQL reports for the finance team, using Sentence"),
             ("experience", "Transformers to group feedback."),
             ("education", "EDUCATION"), ("education", "B.Sc. Statistics, 2022")])
T2 = resume([("experience", "EXPERIENCE"), ("experience", "Platform Engineer"),
             ("experience", "Acme Example Co · Jan 2022 – Present"), ("experience", "Ran Kubernetes clusters."),
             ("experience", "Junior Engineer"), ("experience", "Beta Example Co · Jan 2020 – Dec 2021"),
             ("experience", "Wrote Bash scripts.")])
T3 = resume([("experience", "Experience Data Analyst — Acme Example Co"), ("experience", "Feb 2026 to Present"),
             ("experience", "Built Power BI dashboards."), ("experience", "Reporting Analyst — Beta Example Co"),
             ("experience", "May 2023 to Feb 2026"), ("experience", "Cleaned data in Excel.")])


@pytest.mark.parametrize("r, jobs", [(T1, 2), (T2, 2), (T3, 2)])
def test_one_chunk_per_job_in_every_template(r, jobs):
    exp = [c for c in section_chunks("R", r) if c.section == "experience"]
    assert len(exp) == jobs
    assert "Acme" in exp[0].text and "Beta" in exp[1].text and "Acme" not in exp[1].text


def test_sections_and_line_ranges():
    cs = section_chunks("R-1", T1)
    assert [c.section for c in cs] == ["summary", "experience", "experience", "education"]
    assert [(c.first, c.last) for c in cs] == [(1, 2), (3, 6), (7, 10), (11, 12)]
    assert cs[0].cid == "R-1#s01" and cs[0].text == "SUMMARY Data engineer building pipelines."


def test_windows_overlap_so_a_wrapped_name_stays_whole():
    for size, stride in [(6, 3), (4, 2), (3, 1)]:
        ws = window_chunks("R", T1, size, stride)
        assert uncovered(T1, ws) == []
        for a in range(1, len(T1.lines)):            # every pair of neighbouring lines shares a window
            assert any(c.first <= a and a + 1 <= c.last for c in ws)
    assert any("Sentence Transformers" in c.text for c in window_chunks("R", T1))
    with pytest.raises(ValueError):
        window_chunks("R", T1, 4, 4)


def test_every_line_covered_and_short_resumes():
    for r in (T1, T2, T3):
        for scheme in ("section", "window"):
            assert uncovered(r, chunks_for("R", r, scheme)) == []
    tiny = resume([("summary", "One line only.")])
    assert [(c.first, c.last) for c in window_chunks("R", tiny)] == [(1, 1)]
    assert window_chunks("R", resume([])) == []


def test_bm25_finds_the_rare_word():
    chunks = section_chunks("A", T1) + section_chunks("B", T2) + section_chunks("C", T3)
    index = ChunkIndex(chunks)
    top = index.bm25("Who has run Kubernetes clusters?", 3)
    assert top[0][0].startswith("B#") and all(s > 0 for _, s in top)
    assert index.bm25("zzzz", 5) == []


@pytest.mark.parametrize("make_store", [lambda d: ExactStore(d), lambda d: SqliteVecStore(d)])
def test_dense_search_and_too_long(make_store):
    chunks = section_chunks("A", T1) + section_chunks("B", T2)
    index = ChunkIndex(chunks)
    emb = HashEmbedder(dim=512, max_words=12)
    index.add_vectors("hash", emb, make_store(512))
    long_ids = [c.cid for c in chunks if len(re.findall(r"[a-z0-9+#.]+", c.text.lower())) > 12]  # as HashEmbedder counts
    assert index.too_long["hash"] == long_ids and len(index.stores["hash"]) == len(chunks) - len(long_ids)
    hits = index.dense("hash", emb, "Kubernetes clusters", 2)
    assert hits and hits[0][0].startswith("B#")
    with pytest.raises(ValueError):
        index.add_vectors("hash", emb, index.stores["hash"])        # never refill a used store


def test_duplicate_chunk_ids_refused():
    cs = section_chunks("A", T1)
    with pytest.raises(ValueError):
        ChunkIndex(cs + cs[:1])
