"""Step 3.4 — B3 embeddings. No model is needed: HashEmbedder and a fake Ollama stand in."""

from __future__ import annotations

import math
from array import array

import pytest

from hiresense.embed import (
    MODELS, TOO_LONG, CachedEmbedder, EmbedError, EmbeddingMatcher, HashEmbedder, OllamaEmbedder, combine, cosine)
from hiresense.match import Doc, Job, resume_doc, section_texts
from hiresense.pdf_text import Line, ResumeText


def resume(*rows: tuple[str, str]) -> ResumeText:
    return ResumeText("t", tuple(Line(i, 1, text, section) for i, (section, text) in enumerate(rows, start=1)))


R = resume(
    ("header", "Ms. Anna Example (she/her)"),
    ("summary", "Backend developer."),
    ("skills", "Python, FastAPI, Docker"),
    ("experience", "Built REST APIs in Python with FastAPI. Email anna.e@example.com"),
    ("projects", "Open-source parser"),
    ("education", "B.Sc. Computer Science 2023"),
    ("interests", "Chess"),
    ("personal", "Nationality: Thai"),
)
JOB = Job("j", "Backend developer: Python, FastAPI, REST APIs")
EQUAL = (("education", 1.0), ("skills", 1.0), ("experience", 1.0))


# ---- sections ----------------------------------------------------------------------------

def test_section_texts_groups_sections_and_leaves_identity_out():
    parts = dict(section_texts(R))
    assert parts["skills"] == "Backend developer.\nPython, FastAPI, Docker"      # summary joins skills, in order
    assert "Open-source parser" in parts["experience"]
    assert parts["education"] == "B.Sc. Computer Science 2023"
    joined = " ".join(parts.values())
    assert "Anna" not in joined and "Thai" not in joined and "Chess" not in joined
    assert "anna.e@example.com" not in joined                  # redacted inside a kept section


def test_section_texts_raw_keeps_contact_details_in_kept_sections():
    assert "anna.e@example.com" in dict(section_texts(R, private=False))["experience"]


def test_resume_doc_carries_sections():
    assert [name for name, _ in resume_doc("r", R).sections] == ["education", "skills", "experience"]


# ---- cosine and combine ------------------------------------------------------------------

def test_cosine():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1)
    assert cosine([1, 0], [0, 1]) == 0
    assert cosine([1, 0], [-1, 0]) == pytest.approx(-1)
    assert cosine([0, 0], [1, 0]) == 0


def test_combine_averages_only_sections_present():
    assert combine({"education": 0.2, "skills": 0.8}, EQUAL).score == pytest.approx(0.5)
    assert combine({"education": 0.2, "skills": 0.8}, (("education", 3.0), ("skills", 1.0))).score == pytest.approx(0.35)
    assert combine({"education": 0.2, "skills": None}, EQUAL).score == pytest.approx(0.2)   # too long: left out
    assert combine({}, EQUAL).score == -math.inf
    assert combine({"skills": 0.9}, (("skills", 0.0), ("education", 1.0))).score == -math.inf


# ---- the matcher -------------------------------------------------------------------------

def test_whole_text_matcher_prefers_overlap_and_is_text_only():
    m = EmbeddingMatcher(HashEmbedder())
    near = Doc("a", "Python FastAPI REST APIs backend developer")
    far = Doc("b", "Retail cashier, customer service, stock")
    assert m.score(near, JOB).score > m.score(far, JOB).score
    assert m.score(Doc("c", near.text), JOB) == m.score(near, JOB)       # same text, same score
    assert m.name == "B3-hash"


def test_sections_matcher_ignores_text_outside_its_sections():
    m = EmbeddingMatcher(HashEmbedder(), EQUAL, "sections")
    base = resume_doc("r", R, private=False)
    renamed = resume_doc("r2", resume(*[(s, t.replace("Anna Example", "Somchai Jaidee")) for s, t in
                                       ((l.section, l.text) for l in R.lines)]), private=False)
    assert base.text != renamed.text
    assert m.score(base, JOB) == m.score(renamed, JOB)
    assert m.name == "B3-hash-sections"
    assert len(m.score(base, JOB).reasons) == 3


def test_too_long_is_ranked_last_and_counted():
    emb = HashEmbedder(max_words=5)
    m = EmbeddingMatcher(emb)
    long_doc = Doc("l", "python " * 10)
    assert m.score(long_doc, Job("j", "python")).score == -math.inf
    assert m.prepare([long_doc, Doc("s", "python")], [Job("j", "python")])["too_long"] == 1
    with pytest.raises(EmbedError):
        m.score(Doc("s", "python"), Job("j", "python " * 10))           # a job must always fit


# ---- Ollama client and cache (no server) -------------------------------------------------

def test_query_prefix_only_on_the_query_side():
    qwen = OllamaEmbedder("qwen3-embedding:0.6b")
    assert qwen.prepared("JD", "query").startswith("Instruct: ") and qwen.prepared("JD", "query").endswith("Query:JD")
    assert qwen.prepared("CV", "document") == "CV"
    assert OllamaEmbedder("bge-m3").prepared("JD", "query") == "JD"
    assert set(MODELS) == {"qwen3-embedding:0.6b", "bge-m3"}


def test_split_finds_the_too_long_text(monkeypatch):
    e = OllamaEmbedder("bge-m3", batch=8)
    requests = []

    def fake(inputs):
        requests.append(len(inputs))
        if any("LONG" in t for t in inputs):
            raise EmbedError(f"bge-m3: 400 {{\"error\":\"the input length {TOO_LONG}\"}}")
        return [array("f", [float(len(t)), 1.0]) for t in inputs]

    monkeypatch.setattr(e, "_embed", fake)
    out = e.embed(["a", "bb", "LONG", "ccc", "dddd"], "document")
    assert [None if v is None else v[0] for v in out] == [1.0, 2.0, None, 3.0, 4.0]
    assert len(requests) < 5 + 2                                          # halves, not one by one


def test_other_errors_are_not_swallowed(monkeypatch):
    e = OllamaEmbedder("bge-m3")
    monkeypatch.setattr(e, "_embed", lambda inputs: (_ for _ in ()).throw(EmbedError("bge-m3: 500 boom")))
    with pytest.raises(EmbedError, match="boom"):
        e.embed(["a"], "document")


class FakeInner:
    """What CachedEmbedder needs from OllamaEmbedder, counting how many texts it embeds."""
    def __init__(self, digest="d1"):
        self.name, self.digest, self.spec, self.texts = "fake", digest, MODELS["bge-m3"], []

    def prepared(self, text, role):
        return f"{role}:{text}"

    def embed(self, texts, role):
        self.texts += texts
        return [None if "LONG" in t else array("f", [len(t) / 3, 0.1]) for t in texts]


def test_cache_reuses_vectors_across_instances(tmp_path):
    path = tmp_path / "v.sqlite"
    first = FakeInner()
    a = CachedEmbedder(first, path)
    v1 = a.embed(["x", "yy", "x", "LONG"], "document")
    assert first.texts == ["x", "yy", "LONG"]                              # duplicates embedded once
    second = FakeInner()
    b = CachedEmbedder(second, path)
    v2 = b.embed(["x", "yy", "LONG"], "document")
    assert second.texts == [] and b.hits == 3
    assert list(v2[0]) == list(v1[0]) and v2[2] is None                    # float32 both ways; None kept
    b.embed(["x"], "query")
    assert second.texts == ["x"]                                           # role is part of the key


def test_cache_key_changes_with_the_model_digest(tmp_path):
    path = tmp_path / "v.sqlite"
    CachedEmbedder(FakeInner("d1"), path).embed(["x"], "document")
    other = FakeInner("d2")
    CachedEmbedder(other, path).embed(["x"], "document")
    assert other.texts == ["x"]
