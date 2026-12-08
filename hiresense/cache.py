"""Step 2.5 — cache the model's RAW answers, so a rerun gives the same bytes and costs nothing.

What is cached is the answer before the evidence check. The check (and scoring) always runs
again, so improving the checker never needs a model call.

The key changes whenever anything that could change the answer changes:
    reader name + reader settings (context size, seed, thinking, …)
    + sha256 of the exact prompt text (system and user)
    + sha256 of the JSON schema the model is constrained to
Editing one word of the prompt without bumping its version is therefore still a cache miss —
a stale answer can never be served for a new prompt.

Files live under cache/ (git-ignored): answers about real resumes must never be committed.
Only successful answers are cached; a failed call is retried next time.
"""

from __future__ import annotations

import hashlib
import json
import time
from functools import cache
from pathlib import Path

from pydantic import BaseModel, ValidationError

from hiresense.llm import Prompt, Reader
from hiresense.pdf_text import ResumeText
from hiresense.schema import LLMResume

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache" / "llm"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@cache
def schema_sha(schema: type[BaseModel]) -> str:
    return _sha(json.dumps(schema.model_json_schema(), sort_keys=True))


SCHEMA_SHA = schema_sha(LLMResume)


def cache_key(reader: Reader, prompt: Prompt) -> str:
    parts = {
        "reader": reader.name,
        "settings": getattr(reader, "settings", {}),
        "prompt_version": prompt.version,
        "prompt_sha": _sha(prompt.system + "\x00" + prompt.user),
        "schema_sha": schema_sha(prompt.schema),    # LLMResume (v1–v3) or LLMStructure (v4)
    }
    return _sha(json.dumps(parts, sort_keys=True))


class CachedReader:
    """Wraps any Reader. Same interface; `hits`, `misses` and `last_seconds` tell what happened."""

    def __init__(self, inner: Reader, cache_dir: Path = CACHE_DIR, *, replay: bool = True):
        self.inner = inner
        self.name = inner.name
        self.cache_dir = cache_dir
        self.replay = replay            # False: always call the model, but still save the answer
        self.hits = 0
        self.misses = 0
        self.last_seconds = 0.0
        self.last_usage: dict = {}
        self.last_from_cache = False

    def _path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def read(self, resume_id: str, resume: ResumeText, prompt: Prompt) -> BaseModel:
        key = cache_key(self.inner, prompt)
        path = self._path(key)
        if self.replay and path.exists():
            try:
                entry = json.loads(path.read_text(encoding="utf-8"))
                answer = prompt.schema.model_validate(entry["answer"])
            except (ValueError, KeyError, ValidationError):
                path.unlink()            # a damaged entry is a miss, never a crash
            else:
                self.hits += 1
                self.last_from_cache = True
                self.last_seconds = entry["seconds"]
                self.last_usage = entry.get("usage", {})
                return answer
        self.misses += 1
        self.last_from_cache = False
        start = time.perf_counter()
        answer = self.inner.read(resume_id, resume, prompt)      # failures propagate, uncached
        self.last_seconds = round(time.perf_counter() - start, 1)
        self.last_usage = dict(getattr(self.inner, "last_usage", {}) or {})
        entry = {"reader": self.inner.name, "settings": getattr(self.inner, "settings", {}),
                 "prompt_version": prompt.version, "resume_sha": resume.sha256,
                 "seconds": self.last_seconds, "usage": self.last_usage,
                 "answer": json.loads(answer.model_dump_json())}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(entry, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        tmp.replace(path)               # never leave a half-written entry behind
        return answer
