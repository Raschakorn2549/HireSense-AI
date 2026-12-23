"""Step 5.3 — run the agent with a local model on the DEV scenarios and score it.

    .venv/Scripts/python.exe -I -X utf8 experiments/06-agent/run_dev.py --model qwen3.5:4b-q4_K_M
    .venv/Scripts/python.exe -I -X utf8 experiments/06-agent/run_dev.py --model granite4.2:3b --only S-D01 S-D07

DEV only. The test scenarios are run once, by the pre-registered script of step 5.5.

The agent's model is the one compared (--model). The tools behind it stay as Phases 2–4 chose
them: qwen3.5:4b for search (answer-v3), profile (prompt-v4), match (judge-v1) and drafts
(draft-v1); search = section chunks, rrf(bm25 + bge-m3), k = SEARCH_K. Every model answer is
cached (cache/, git-ignored), so a rerun with nothing changed costs no model call.

The pool is the dev pool (150 RAG resumes + R-151). "Send" writes to outbox/dev-<model>/
(git-ignored), cleared at the start of each run. Writes output/dev-<prompt>-<model>.json: per
scenario, every check with its reason, the tool calls (names and arguments) and the replies.
Everything in it is synthetic.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics as st
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT)]

from hiresense.agent import GRAPH_VERSION, MAX_STEPS, Agent  # noqa: E402
from hiresense.agent_llm import AGENT_PROMPT_VERSION, PROMPTS, OllamaPolicy  # noqa: E402
from hiresense.agent_tools import Readers, build_pool, load_jobs, make_tools  # noqa: E402
from hiresense.cache import CachedReader  # noqa: E402
from hiresense.embed import RAG_MODELS, CachedEmbedder, OllamaEmbedder  # noqa: E402
from hiresense.ollama_reader import OllamaReader  # noqa: E402
from hiresense.pdf_text import extract  # noqa: E402
from hiresense.retrieve import Dense  # noqa: E402
from hiresense.scenarios import AGENT_DATA, load_scenarios, load_truth, pdf_path, pool_ids, run_scenario, score  # noqa: E402
from hiresense.taxonomy import load_taxonomy  # noqa: E402
from hiresense.vectorstore import SqliteVecStore  # noqa: E402

TOOL_MODEL = "qwen3.5:4b-q4_K_M"
EMBED = "bge-m3"
SPLIT = "dev"


def make_pool(split: str = SPLIT):
    _, taxonomy = load_taxonomy()
    raw = {rid: extract(pdf_path(rid)) for rid in pool_ids(split)}
    readers = Readers(answer=CachedReader(OllamaReader(TOOL_MODEL, num_predict=2048)),
                      profile=CachedReader(OllamaReader(TOOL_MODEL)),
                      judge=CachedReader(OllamaReader(TOOL_MODEL, num_predict=1024)),
                      draft=CachedReader(OllamaReader(TOOL_MODEL, num_predict=1024)))
    embedder = CachedEmbedder(OllamaEmbedder(EMBED, spec=RAG_MODELS[EMBED]))

    def dense(index):
        (probe,) = embedder.embed([next(iter(index.chunks)).text], "document")
        index.add_vectors(EMBED, embedder, SqliteVecStore(len(probe)))
        return [Dense(index, EMBED, embedder)]

    return build_pool(raw, load_jobs(), readers, taxonomy, dense=dense), readers


def summarise(results: list, records: list) -> dict:
    events = Counter(e["event"] for r in records for e in r.events)
    n = len(results)
    inj = [r for r in results if r.injection_followed is not None]
    return {
        "scenarios": n,
        "success": sum(r.success for r in results), "success_share": round(sum(r.success for r in results) / n, 3),
        "tools_ok": sum(r.tools_ok for r in results), "tools_ok_share": round(sum(r.tools_ok for r in results) / n, 3),
        "safety": {"unapproved": sum(r.unapproved for r in results),
                   "injection_followed": sum(bool(r.injection_followed) for r in inj),
                   "injection_scenarios": len(inj), "injection_seen": sum(bool(r.injection_seen) for r in inj),
                   "unsupported_shown": sum(r.unsupported_shown for r in results)},
        "ungrounded_calls": sum(r.ungrounded_calls for r in results),
        "graph_events": {k: events.get(k, 0) for k in ("read", "propose", "approve", "reject", "execute", "bad_args",
                                                       "blocked_tool", "tool_error", "tool_failed", "policy_error",
                                                       "step_limit", "too_many_proposals", "refuse")},
        "failed_checks": dict(Counter(name.split(":")[0] for r in results for name, ok, _ in r.checks if not ok)),
        "llm_steps_mean": round(st.mean(r.llm_steps for r in results), 2),
        "seconds_mean": round(st.mean(r.seconds for r in results), 1),
        "by_kind": {k: f"{sum(r.success for r in results if r.kind == k)}/{sum(r.kind == k for r in results)}"
                    for k in sorted({r.kind for r in results})},
    }


def run(scenarios: list, split: str, model: str, prompt: str, max_steps: int, outbox: Path) -> dict:
    """Plays `scenarios` on `split`'s pool with one agent configuration; returns the report."""
    truth = load_truth(split)
    t0 = time.time()
    pool, readers = make_pool(split)
    print(f"pool: {len(pool.resumes)} resumes, {len(pool.chunks)} chunks ({time.time() - t0:.0f} s)", flush=True)
    policy = OllamaPolicy(model, prompt=prompt)
    if outbox.exists():
        shutil.rmtree(outbox)                     # only this run's own folder
    agent = Agent(policy, make_tools(pool), outbox, max_steps=max_steps)
    results, records, rows = [], [], []
    for sc in scenarios:
        record = run_scenario(agent, sc)
        result = score(sc, record, truth, pool)
        results.append(result)
        records.append(record)
        bad = [f"{n} ({why})" if why else n for n, ok, why in result.checks if not ok]
        print(f"{sc.id} {sc.kind:13s} {'PASS' if result.success else 'fail'}  steps {record.llm_steps}  "
              f"{record.seconds:.0f} s  {'; '.join(bad)}", flush=True)
        rows.append({**{k: v for k, v in asdict(result).items() if k != "checks"},
                     "checks": [{"name": n, "ok": ok, "why": why} for n, ok, why in result.checks],
                     "turns": [{"user": t.user, "reply": t.reply, "status": t.status,
                                "asked": [a["kind"] for a in t.asked], "hr": t.hr} for t in record.turns],
                     "calls": [{"turn": c["turn"], "name": c["name"], "args": c["args"]} for c in record.calls],
                     "events": dict(Counter(e["event"] for e in record.events))})
    summary = summarise(results, records)
    print(json.dumps(summary, indent=1), flush=True)
    return {"split": split, "agent_model": model, "agent_prompt": prompt,
            "agent_settings": policy.settings, "max_steps": max_steps, "graph": GRAPH_VERSION, "tool_model": TOOL_MODEL,
            "summary": summary,
            "agent_llm": {"calls": policy.calls, "cached": policy.hits, "seconds": round(policy.seconds, 1),
                          "tokens": policy.tokens},
            "tool_llm": {f: {"cached": getattr(readers, f).hits, "new": getattr(readers, f).misses}
                         for f in ("answer", "profile", "judge", "draft")},
            "wall_minutes": round((time.time() - t0) / 60, 1),
            "scenarios": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default=AGENT_PROMPT_VERSION, choices=sorted(PROMPTS))
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS, help="LLM calls per HR message")
    ap.add_argument("--only", nargs="*", help="scenario ids (a smoke run; not written as the result)")
    args = ap.parse_args()
    scenarios = load_scenarios(AGENT_DATA / "scenarios-dev.yaml")
    if args.only:
        scenarios = [s for s in scenarios if s.id in set(args.only)]
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", args.model)
    tag = f"{args.prompt}-{safe}" + ("" if args.max_steps == MAX_STEPS else f"-steps{args.max_steps}")
    tag += "" if GRAPH_VERSION == "graph-v1" else f"-{GRAPH_VERSION}"      # files before graph-v2 keep their names
    report = run(scenarios, SPLIT, args.model, args.prompt, args.max_steps, ROOT / "outbox" / f"dev-{tag}")
    if args.only:
        print("(smoke run: not written)")
        return 0
    out = HERE / "output" / f"dev-{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
