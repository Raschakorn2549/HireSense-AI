"""Step 2.5 — the answer cache: replay when nothing changed, call the model when anything did."""

from __future__ import annotations

from dataclasses import replace

import pytest

from hiresense.cache import CachedReader, cache_key
from hiresense.llm import build_prompt
from hiresense.pdf_text import Line, ResumeText
from hiresense.schema import Evidence, LLMResume, LLMSkill

RESUME = ResumeText("x", (Line(1, 1, "SKILLS", "skills"), Line(2, 1, "Python", "skills")))


class CountingReader:
    """A fake model that counts its calls and can be told to fail."""

    def __init__(self, name="fake", settings=None):
        self.name = name
        self.settings = settings or {"seed": 0}
        self.calls = 0
        self.fail = False
        self.last_usage = {"output_tokens": 7}

    def read(self, resume_id, resume, prompt):
        self.calls += 1
        if self.fail:
            raise RuntimeError("model broke")
        return LLMResume(skills=[LLMSkill(name="Python", evidence=[Evidence(line=2, quote="Python")])])


@pytest.fixture
def prompt():
    return build_prompt(RESUME)


def test_second_read_is_replayed_without_calling_the_model(tmp_path, prompt):
    inner = CountingReader()
    cached = CachedReader(inner, tmp_path)
    first = cached.read("R-1", RESUME, prompt)
    second = cached.read("R-1", RESUME, prompt)
    assert inner.calls == 1 and (cached.hits, cached.misses) == (1, 1)
    assert first == second
    assert cached.last_from_cache and cached.last_usage == {"output_tokens": 7}


def test_cached_answer_is_byte_identical_across_reader_instances(tmp_path, prompt):
    CachedReader(CountingReader(), tmp_path).read("R-1", RESUME, prompt)
    again = CachedReader(CountingReader(), tmp_path)
    assert again.read("R-1", RESUME, prompt).model_dump_json() == \
        CountingReader().read("R-1", RESUME, prompt).model_dump_json()
    assert again.hits == 1


@pytest.mark.parametrize("change", ["prompt text", "prompt version", "model", "settings"])
def test_any_change_is_a_miss(tmp_path, prompt, change):
    CachedReader(CountingReader(), tmp_path).read("R-1", RESUME, prompt)
    inner, p = CountingReader(), prompt
    if change == "prompt text":          # a silent edit without a version bump
        p = replace(prompt, system=prompt.system + " ")
    elif change == "prompt version":
        p = replace(prompt, version="prompt-vX")
    elif change == "model":
        inner = CountingReader(name="other-model")
    elif change == "settings":
        inner = CountingReader(settings={"seed": 1})
    cached = CachedReader(inner, tmp_path)
    cached.read("R-1", RESUME, p)
    assert inner.calls == 1 and cached.misses == 1


def test_failures_are_not_cached(tmp_path, prompt):
    inner = CountingReader()
    inner.fail = True
    cached = CachedReader(inner, tmp_path)
    with pytest.raises(RuntimeError):
        cached.read("R-1", RESUME, prompt)
    inner.fail = False
    cached.read("R-1", RESUME, prompt)
    assert inner.calls == 2


def test_a_damaged_entry_is_a_miss_not_a_crash(tmp_path, prompt):
    inner = CountingReader()
    cached = CachedReader(inner, tmp_path)
    cached.read("R-1", RESUME, prompt)
    key = cache_key(inner, prompt)
    (tmp_path / key[:2] / f"{key}.json").write_text("{not json", encoding="utf-8")
    cached.read("R-1", RESUME, prompt)
    assert inner.calls == 2


def test_no_replay_still_calls_the_model_and_refreshes_the_entry(tmp_path, prompt):
    inner = CountingReader()
    CachedReader(inner, tmp_path).read("R-1", RESUME, prompt)
    CachedReader(inner, tmp_path, replay=False).read("R-1", RESUME, prompt)
    assert inner.calls == 2
    assert CachedReader(inner, tmp_path).read("R-1", RESUME, prompt) is not None
    assert inner.calls == 2      # the refreshed entry is replayed


def test_no_temporary_files_are_left_behind(tmp_path, prompt):
    CachedReader(CountingReader(), tmp_path).read("R-1", RESUME, prompt)
    assert not list(tmp_path.rglob("*.tmp"))
