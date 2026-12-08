"""OllamaReader without a server: an answer cut off at num_predict must fail, not pass (findings #40)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hiresense import ollama_reader
from hiresense.llm import build_prompt
from hiresense.ollama_reader import OllamaReader, ReaderError
from hiresense.pdf_text import Line, ResumeText
from hiresense.schema import Evidence, LLMResume, LLMSkill

RESUME = ResumeText("x", (Line(1, 1, "SKILLS", "skills"), Line(2, 1, "Python", "skills")))
ANSWER = LLMResume(skills=[LLMSkill(name="Python", evidence=[Evidence(line=2, quote="Python")])])


class FakeChain:
    """Stands in for ChatOllama(...).with_structured_output(..., include_raw=True)."""

    def __init__(self, done_reason: str, parsed=ANSWER, parsing_error=None):
        raw = SimpleNamespace(usage_metadata={"output_tokens": 4096 if done_reason == "length" else 50},
                              response_metadata={"done_reason": done_reason})
        self.out = {"raw": raw, "parsed": parsed, "parsing_error": parsing_error}

    def invoke(self, messages):
        return self.out


@pytest.fixture
def reader(monkeypatch):
    monkeypatch.setattr(ollama_reader, "_digest", lambda model, base_url: "sha256:fake")
    return OllamaReader("fake-model")


def test_complete_answer_is_returned(reader):
    reader._chains[LLMResume] = FakeChain("stop")
    assert reader.read("R-1", RESUME, build_prompt(RESUME)) == ANSWER


def test_truncated_answer_fails_even_when_langchain_repaired_it(reader):
    reader._chains[LLMResume] = FakeChain("length")         # parsed is a valid LLMResume, as LangChain returns it
    with pytest.raises(ReaderError) as err:
        reader.read("R-1", RESUME, build_prompt(RESUME))
    assert err.value.kind == "truncated"
    assert reader.last_usage == {"output_tokens": 4096}     # still recorded for reporting


def test_answer_that_does_not_parse_is_a_schema_failure(reader):
    reader._chains[LLMResume] = FakeChain("stop", parsed=None, parsing_error="bad json")
    with pytest.raises(ReaderError) as err:
        reader.read("R-1", RESUME, build_prompt(RESUME))
    assert err.value.kind == "schema"


def test_the_truncation_rule_is_part_of_the_cache_key(reader):
    # answers cached before the rule existed may be truncated ones: they must not be replayed
    assert reader.settings["reject_truncated"] is True
