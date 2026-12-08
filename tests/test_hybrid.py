"""Step 3.0 — the hybrid reader: the model reads jobs and degrees (prompt-v4), skills come
from the rules. Mock readers only, no model needed."""

from __future__ import annotations

from pathlib import Path

import pytest

from hiresense import baseline, ollama_reader
from hiresense.cache import CachedReader, cache_key
from hiresense.llm import build_prompt, read_resume
from hiresense.mock_llm import LiarReader, OracleReader
from hiresense.ollama_reader import OllamaReader
from hiresense.pdf_text import Line, ResumeText, extract
from hiresense.schema import Evidence, LLMJob, LLMResume, LLMSkill, LLMStructure
from hiresense.taxonomy import load_taxonomy
from tests.test_llm_pipeline import KEYS, PDFS
from tests.test_ollama_reader import FakeChain

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def taxonomy():
    return load_taxonomy()[1]


@pytest.fixture(scope="module")
def resumes():
    return {rid: extract(pdf) for rid, pdf in PDFS.items()}


def test_prompt_v4_asks_for_structure_only():
    resume = ResumeText("x", (Line(1, 1, "Python", "skills"),))
    v3, v4 = build_prompt(resume, "prompt-v3"), build_prompt(resume, "prompt-v4")
    assert (v3.schema, v3.hybrid) == (LLMResume, False)
    assert (v4.schema, v4.hybrid) == (LLMStructure, True)
    assert "skills" not in LLMStructure.model_json_schema()["properties"]
    assert v3.user == v4.user                       # same resume text, different task
    with pytest.raises(ValueError):
        build_prompt(resume, "prompt-v9")


@pytest.mark.parametrize("rid", sorted(PDFS))
def test_hybrid_skills_are_the_rules_and_structure_is_the_models(rid, resumes, taxonomy):
    resume = resumes[rid]
    hybrid = read_resume(rid, resume, OracleReader(KEYS, taxonomy), taxonomy, "prompt-v4")
    llm_only = read_resume(rid, resume, OracleReader(KEYS, taxonomy), taxonomy, "prompt-v3")
    rules = baseline.extract(resume, rid, taxonomy)
    assert hybrid.extraction.skills == rules.skills
    assert hybrid.extraction.experience == llm_only.extraction.experience
    assert hybrid.extraction.education == llm_only.extraction.education
    assert hybrid.extraction.system == "rules-v2+mock-oracle/prompt-v4"
    assert hybrid.extraction.oov is None and hybrid.extraction.not_attempted == []
    assert hybrid.check.claimed["skill"] == 0       # the model was never asked for skills
    assert sum(hybrid.check.dropped.values()) == 0  # a truthful reader loses nothing


@pytest.mark.parametrize("rid", sorted(PDFS))
def test_hybrid_still_catches_invented_structure(rid, resumes, taxonomy):
    lies = read_resume(rid, resumes[rid], LiarReader(KEYS, taxonomy), taxonomy, "prompt-v4")
    truth = read_resume(rid, resumes[rid], OracleReader(KEYS, taxonomy), taxonomy, "prompt-v4")
    # the lies are cleared, the rest is untouched
    expected = truth.extraction.model_copy(deep=True, update={"system": "rules-v2+mock-liar/prompt-v4"})
    cleared = {}
    if expected.experience:
        expected.experience[0].employer = None
        cleared["job.employer"] = 1
    if expected.education:
        expected.education[0].end_year = None
        cleared["education.end_year"] = 1
    assert lies.extraction == expected
    assert dict(lies.check.cleared) == cleared
    assert lies.check.origin["invented"] == len(cleared)


def test_skills_a_reader_sends_anyway_are_ignored(taxonomy):
    resume = ResumeText("x", (Line(1, 1, "SKILLS", "skills"), Line(2, 1, "Python", "skills")))

    class Chatty:
        name = "chatty"

        def read(self, resume_id, resume, prompt):     # answers in the v3 shape despite v4
            return LLMResume(skills=[LLMSkill(name="Rust", evidence=[Evidence(line=2, quote="Rust")])])

    result = read_resume("R-1", resume, Chatty(), taxonomy, "prompt-v4")
    assert [s.id for s in result.extraction.skills] == ["python"]
    assert result.check.claimed["skill"] == 0


class StructureReader:
    name = "fake"
    settings = {"seed": 0}
    last_usage = {}

    def __init__(self):
        self.calls = 0

    def read(self, resume_id, resume, prompt):
        self.calls += 1
        return LLMStructure(experience=[LLMJob(title="Developer", evidence=[Evidence(line=1, quote="Developer")])])


def test_v4_answers_are_cached_under_their_own_schema(tmp_path):
    resume = ResumeText("x", (Line(1, 1, "Developer", "experience"),))
    v3, v4 = build_prompt(resume, "prompt-v3"), build_prompt(resume, "prompt-v4")
    inner = StructureReader()
    assert cache_key(inner, v3) != cache_key(inner, v4)
    first = CachedReader(inner, tmp_path).read("R-1", resume, v4)
    again = CachedReader(inner, tmp_path)
    second = again.read("R-1", resume, v4)
    assert inner.calls == 1 and again.hits == 1
    assert isinstance(second, LLMStructure) and second == first


def test_ollama_reader_constrains_the_answer_to_the_prompts_schema(monkeypatch):
    monkeypatch.setattr(ollama_reader, "_digest", lambda model, base_url: "sha256:fake")
    reader = OllamaReader("fake-model")
    resume = ResumeText("x", (Line(1, 1, "Developer", "experience"),))
    answer = LLMStructure()
    reader._chains[LLMStructure] = FakeChain("stop", parsed=answer)
    assert reader.read("R-1", resume, build_prompt(resume, "prompt-v4")) is answer
    assert LLMResume not in reader._chains          # the v3 chain was never built or used
