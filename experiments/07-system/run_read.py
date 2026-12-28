"""Step 6.8 — how well does the profile HR sees match the answer key, with this version's repairs?

    .venv/Scripts/python.exe -I -B -X utf8 experiments/07-system/run_read.py        # Ollama, about 12 minutes

Phase 2 measured the reader once on its 8 test resumes; they are not opened again. Since then
hiresense/profile.py repairs what comes out (found on real resumes). Here both are scored on the same
model answers:
  before  read_resume, as Phase 2 measured it
  now     read_profile, what the page shows
on the synthetic resumes of Phase 4 (templates T1-T3), which have an answer key, in two groups of 50:
  looked_at      R-001, R-004, …  the repair of degrees (2026-12-29) was written from the mistakes here
  not_looked_at  R-002, R-005, …  first read after that repair was finished
Dev data: all of them were in the pool while the system was built, and they are cleaner than real ones.
The intervals are 95 %, from 2,000 draws of 50 resumes.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]

from hiresense.api.engine import PROFILE_PROMPT, TOOL_MODEL  # noqa: E402
from hiresense.cache import CachedReader  # noqa: E402
from hiresense.evaluate import Counts, score  # noqa: E402
from hiresense.llm import read_resume  # noqa: E402
from hiresense.ollama_reader import OllamaReader, ReaderError  # noqa: E402
from hiresense.pdf_text import extract  # noqa: E402
from hiresense.profile import _redacted, read_profile  # noqa: E402
from hiresense.scenarios import pdf_path  # noqa: E402
from hiresense.taxonomy import load_taxonomy  # noqa: E402

TAXONOMY = load_taxonomy()[1]
FIELDS = {"job_titles": "job title + employer", "job_dates": "job dates", "education": "degree + year",
          "education_names": "subject + school", "skills": "skills"}


def f1(counts: list[Counts]) -> float:
    total = Counts(sum(c.tp for c in counts), sum(c.fp for c in counts), sum(c.fn for c in counts))
    return total.as_dict()["f1"]


def report(found: dict, keys: dict) -> dict:
    each = {rid: score({rid: found[rid]} if rid in found else {}, {rid: keys[rid]}) for rid in keys}
    draw, out = random.Random("run_read"), {}
    for name, title in FIELDS.items():
        counts = [getattr(r, name) for r in each.values()]
        again = sorted(f1(draw.choices(counts, k=len(counts))) for _ in range(2000))
        out[title] = {"f1": f1(counts), "from": again[49], "to": again[1949],
                      "right": sum(c.tp for c in counts), "extra": sum(c.fp for c in counts), "missed": sum(c.fn for c in counts),
                      "resumes_with_a_mistake": [rid for rid, c in zip(each, counts) if c.fp or c.fn]}
    taken, planted = sum(len(r.hidden_trap) for r in each.values()), sum(r.hidden_trap_total for r in each.values())
    out["skills_from_hidden_text"] = f"{taken} of {planted}"
    return out


def main() -> int:
    reader = CachedReader(OllamaReader(TOOL_MODEL))
    out = {"split": "dev", "looked_at": group(1, reader), "not_looked_at": group(2, reader)}
    out["model_calls"] = reader.misses
    (Path(__file__).resolve().parent / "output" / "read-dev.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


def group(first: int, reader: CachedReader) -> dict:
    ids = [f"R-{n:03d}" for n in range(first, 151, 3)]
    keys = {rid: yaml.safe_load((ROOT / "dataset/rag/labels" / f"{rid}.yaml").read_text(encoding="utf-8")) for rid in ids}
    before, now, failed = {}, {}, []
    for rid in ids:
        resume = extract(pdf_path(rid))
        try:
            now[rid] = read_profile(rid, resume, reader, TAXONOMY, PROFILE_PROMPT).extraction
            raw = read_resume(rid, _redacted(resume), reader, TAXONOMY, PROFILE_PROMPT)      # the same answer, from the cache
        except ReaderError as e:
            failed.append({"resume": rid, "error": str(e)[:200]})
            continue
        before[rid] = raw.extraction
        print(rid, end=" ", flush=True)
    out = {"resumes": len(ids), "failed": failed, "before": report(before, keys), "now": report(now, keys)}
    print()
    for name in FIELDS.values():
        print(f"{name:22s}", *(f"{k}: {out[k][name]['f1']} [{out[k][name]['from']}, {out[k][name]['to']}] "
                               f"(+{out[k][name]['extra']} -{out[k][name]['missed']})" for k in ("before", "now")))
    print("hidden:", out["before"]["skills_from_hidden_text"], out["now"]["skills_from_hidden_text"], "failed:", len(failed))
    return out


if __name__ == "__main__":
    raise SystemExit(main())
