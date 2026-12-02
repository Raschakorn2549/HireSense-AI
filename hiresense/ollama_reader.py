"""Step 2.4 — a Reader backed by a local model served by Ollama (http://localhost:11434).

Resume text never leaves the machine:
  * the model runs locally;
  * LangSmith tracing (installed with langchain-core) is forced OFF before LangChain is
    imported, whatever the environment says — resumes are personal data.

Structured output uses Ollama's JSON-schema mode: decoding is constrained to the LLMResume
schema, so the answer always parses. Whether it is TRUE is the evidence check's job.
"""

from __future__ import annotations

import os

for _var in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
    os.environ[_var] = "false"

from langchain_ollama import ChatOllama  # noqa: E402

from hiresense.llm import Prompt  # noqa: E402
from hiresense.pdf_text import ResumeText  # noqa: E402
from hiresense.schema import LLMResume  # noqa: E402


class ReaderError(RuntimeError):
    """The model returned something that does not fit the schema."""


class OllamaReader:
    def __init__(self, model: str, *, num_ctx: int = 8192, num_predict: int = 4096,
                 reasoning: bool = False, seed: int = 0, base_url: str | None = None):
        self.name = model if not reasoning else f"{model}+think"
        llm = ChatOllama(model=model, temperature=0, seed=seed, num_ctx=num_ctx,
                         num_predict=num_predict, reasoning=reasoning, base_url=base_url)
        self._chain = llm.with_structured_output(LLMResume, method="json_schema", include_raw=True)
        self.last_usage: dict = {}

    def read(self, resume_id: str, resume: ResumeText, prompt: Prompt) -> LLMResume:
        out = self._chain.invoke([("system", prompt.system), ("human", prompt.user)])
        raw = out.get("raw")
        self.last_usage = dict(getattr(raw, "usage_metadata", None) or {})
        if out.get("parsing_error") is not None or out.get("parsed") is None:
            raise ReaderError(f"{resume_id}: answer does not fit the schema: {out.get('parsing_error')}")
        return out["parsed"]
