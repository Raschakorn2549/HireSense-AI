"""Step 2.4 — a Reader backed by a local model served by Ollama (http://localhost:11434).

Resume text never leaves the machine:
  * the model runs locally;
  * LangSmith tracing (installed with langchain-core) is forced OFF before LangChain is
    imported, whatever the environment says — resumes are personal data.

Structured output uses Ollama's JSON-schema mode: decoding is constrained to the prompt's
schema (LLMResume, or LLMStructure for the hybrid), so the answer always parses. Whether it is
TRUE is the evidence check's job.
"""

from __future__ import annotations

import os

for _var in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
    os.environ[_var] = "false"

from langchain_ollama import ChatOllama  # noqa: E402

from pydantic import BaseModel  # noqa: E402

from hiresense.llm import Prompt  # noqa: E402
from hiresense.pdf_text import ResumeText  # noqa: E402


class ReaderError(RuntimeError):
    """No usable answer. `kind` says why: "truncated", "schema" or "setup"."""

    def __init__(self, message: str, kind: str = "schema"):
        super().__init__(message)
        self.kind = kind


def _digest(model: str, base_url: str | None) -> str:
    """The pulled weights' digest: re-pulling a tag with new weights must change cache keys."""
    import ollama
    for entry in ollama.Client(host=base_url).list().models:
        if entry.model == model or entry.model == f"{model}:latest":
            return entry.digest
    raise ReaderError(f"model {model!r} is not pulled — run: ollama pull {model}", kind="setup")


class OllamaReader:
    def __init__(self, model: str, *, num_ctx: int = 8192, num_predict: int = 4096,
                 reasoning: bool = False, seed: int = 0, base_url: str | None = None):
        self.name = model if not reasoning else f"{model}+think"
        # Everything that can change the answer — part of the cache key (hiresense.cache).
        options = {"temperature": 0, "seed": seed, "num_ctx": num_ctx,
                   "num_predict": num_predict, "reasoning": reasoning}
        # "reject_truncated" changes which answers are accepted (and so cached): answers cached
        # before the check existed may be truncated ones, so they must not be replayed.
        self.settings = options | {"model_digest": _digest(model, base_url), "reject_truncated": True}
        self._llm = ChatOllama(model=model, base_url=base_url, **options)
        self._chains: dict[type[BaseModel], object] = {}     # one structured-output chain per schema
        self.last_usage: dict = {}

    def _chain(self, schema: type[BaseModel]):
        if schema not in self._chains:
            self._chains[schema] = self._llm.with_structured_output(schema, method="json_schema", include_raw=True)
        return self._chains[schema]

    def read(self, resume_id: str, resume: ResumeText, prompt: Prompt) -> BaseModel:
        out = self._chain(prompt.schema).invoke([("system", prompt.system), ("human", prompt.user)])
        raw = out.get("raw")
        self.last_usage = dict(getattr(raw, "usage_metadata", None) or {})
        # LangChain's JSON parser closes a reply that was cut off at num_predict and validates it
        # as if it were complete (parse_partial_json) — findings #40. Ollama says so: done_reason.
        if (getattr(raw, "response_metadata", None) or {}).get("done_reason") == "length":
            raise ReaderError(f"{resume_id}: answer cut off at {self.settings['num_predict']} tokens",
                              kind="truncated")
        if out.get("parsing_error") is not None or out.get("parsed") is None:
            raise ReaderError(f"{resume_id}: answer does not fit the schema: {out.get('parsing_error')}")
        return out["parsed"]
