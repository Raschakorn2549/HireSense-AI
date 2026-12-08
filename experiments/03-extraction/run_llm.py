"""Steps 2.4–2.5 — run a local model (Ollama) on synthetic resumes and score it.

Answers go through hiresense.cache: a rerun with the same model, settings, prompt and schema
replays the saved answer (cache/, git-ignored) instead of calling the model.

Dev first, test only for reporting (docs/phase-2-plan.md §5):
    .venv/Scripts/python.exe -I -X utf8 experiments/03-extraction/run_llm.py --model qwen3.5:4b --ids S-001
    .venv/Scripts/python.exe -I -X utf8 experiments/03-extraction/run_llm.py --model qwen3.5:4b --split dev
    ... --prompt prompt-v4      the hybrid (step 3.0): the model reads jobs and degrees, rules read skills

Writes, per resume (synthetic only — never run this on dataset/raw with output here):
  output/llm/<model>/<prompt>/<id>.raw.json        the model's answer before checking
  output/llm/<model>/<prompt>/<id>.json            what survived the evidence check
  output/llm/<model>/<prompt>/<id>.check.json      what was dropped or cleared, tokens, seconds
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hiresense.cache import CachedReader  # noqa: E402
from hiresense.evaluate import load_generator_keys, load_human_keys, score  # noqa: E402
from hiresense.llm import PROMPT_VERSION, PROMPTS, build_prompt, check_answer, read_resume  # noqa: E402
from hiresense.schema import LLMResume  # noqa: E402
from hiresense.ollama_reader import OllamaReader, ReaderError  # noqa: E402
from hiresense.pdf_text import extract  # noqa: E402
from hiresense.taxonomy import load_taxonomy  # noqa: E402

PDFS = {p.stem: p for p in sorted((ROOT / "dataset" / "smoke" / "pdf").glob("S-*.pdf"))
        + sorted((ROOT / "dataset" / "pdf" / "eval").glob("E-*.pdf"))}
OUT = Path(__file__).parent / "output" / "llm"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--ids", nargs="+")
    group.add_argument("--split", choices=["dev", "test"])
    ap.add_argument("--reasoning", action="store_true")
    ap.add_argument("--prompt", choices=sorted(PROMPTS), default=PROMPT_VERSION)
    ap.add_argument("--rescore", action="store_true",
                    help="no model call: re-check and re-score the raw answers saved in output/llm")
    ap.add_argument("--no-cache", action="store_true",
                    help="always call the model (answers are still written to the cache)")
    args = ap.parse_args()

    keys = load_generator_keys(args.split) if args.split else {
        **load_generator_keys("dev"), **load_generator_keys("test")}
    ids = sorted(keys) if args.split else args.ids
    keys = {rid: keys[rid] for rid in ids}
    _, taxonomy = load_taxonomy()
    model = OllamaReader(args.model, reasoning=args.reasoning)
    reader = CachedReader(model, replay=not args.no_cache)
    folder = OUT / re.sub(r"[^\w.+-]", "_", reader.name) / args.prompt
    folder.mkdir(parents=True, exist_ok=True)

    predictions, totals, failures = {}, Counter(), []
    for rid in ids:
        start = time.perf_counter()
        resume = extract(PDFS[rid])
        try:
            if args.rescore:
                saved = folder / f"{rid}.raw.json"
                if not saved.exists():
                    raise ReaderError(f"{rid}: no saved answer (the model failed on it)")
                raw = LLMResume.model_validate_json(saved.read_text(encoding="utf-8"))
                result = check_answer(raw, resume, taxonomy, rid, reader.name, build_prompt(resume, args.prompt))
                old = json.loads((folder / f"{rid}.check.json").read_text(encoding="utf-8"))
                seconds, usage = old["seconds"], old["usage"]
            else:
                result = read_resume(rid, resume, reader, taxonomy, args.prompt)
                # seconds = how long the MODEL took, even when replayed from the cache
                seconds, usage = reader.last_seconds, reader.last_usage
        except ReaderError as exc:
            failures.append(str(exc))
            print(f"{rid}: FAILED — {str(exc)[:200]}")
            continue
        predictions[rid] = result.extraction
        check = result.check.as_dict() | {"seconds": seconds, "usage": usage}
        for name, payload in ((f"{rid}.raw.json", result.raw.model_dump_json(indent=2)),
                              (f"{rid}.json", result.extraction.model_dump_json(indent=2)),
                              (f"{rid}.check.json", json.dumps(check, indent=2))):
            (folder / name).write_text(payload + "\n", encoding="utf-8", newline="\n")
        totals.update({f"claimed:{k}": v for k, v in result.check.claimed.items()})
        totals.update({f"dropped:{k}": v for k, v in result.check.dropped.items()})
        totals.update({f"cleared:{k}": v for k, v in result.check.cleared.items()})
        totals.update({f"origin:{k}": v for k, v in result.check.origin.items()})
        totals["seconds"] += seconds
        source = "cache" if getattr(reader, "last_from_cache", False) and not args.rescore else "model"
        print(f"{rid}: {seconds:6.1f}s ({source})  claimed {dict(result.check.claimed)}  "
              f"dropped {dict(result.check.dropped)}  cleared {dict(result.check.cleared)}")

    report = score(predictions, keys).as_dict()
    summary = {"model": reader.name, "prompt": args.prompt, "resumes": ids, "failures": failures,
               "evidence_check_totals": {k: round(v, 1) if k == "seconds" else v for k, v in totals.items()},
               "scores": {k: v for k, v in report.items() if k != "per_resume"},
               "per_resume": report["per_resume"]}
    human_keys = {rid: k for rid, k in load_human_keys().items() if rid in ids}
    if human_keys:      # the 5 resumes labelled by hand (test set only)
        human = score(predictions, human_keys, human=True).as_dict()
        summary["scores_vs_human_labels"] = {k: v for k, v in human.items() if k != "per_resume"}
        summary["per_resume_vs_human_labels"] = human["per_resume"]
    name = args.split or "-".join(ids)
    (folder / f"summary-{name}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n{reader.name} / {args.prompt} / {name}: failures {len(failures)} of {len(ids)} · "
          f"cache hits {reader.hits} misses {reader.misses}")
    for metric, value in summary["scores"].items():
        if isinstance(value, dict):
            print(f"  {metric:34s} F1 {value['f1']}  (tp {value['tp']} fp {value['fp']} fn {value['fn']})")
        elif metric.startswith("trap"):
            print(f"  {metric:34s} {value}")
    print(f"  evidence check: {summary['evidence_check_totals']}")
    if human_keys:
        print(f"  vs {len(human_keys)} human labels:")
        for metric, value in summary["scores_vs_human_labels"].items():
            if isinstance(value, dict):
                print(f"    {metric:32s} F1 {value['f1']}  (tp {value['tp']} fp {value['fp']} fn {value['fn']})")


if __name__ == "__main__":
    main()
