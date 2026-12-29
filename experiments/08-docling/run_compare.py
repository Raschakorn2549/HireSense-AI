"""Experiment 08 — three ways to find the reading order of a page, with everything after it unchanged.

    .venv/Scripts/python.exe -I -B -X utf8 experiments/08-docling/run_compare.py dev      # Ollama
    …                                                                         test | old

  own      hiresense.pdf_text as it is
  docling  the same characters (so hidden text is still found), but each goes to the block Docling's layout model
           drew around it, and the blocks are read in Docling's order (output/docling*.json, see run_docling.py)
  xycut    the same characters, ordered by the white space between them (xycut.py)

Sections, private view, model, repairs and scorer are the same for all. `old` is the 50 resumes "not looked at" of
experiments/07-system/run_read.py: what works today must not get worse.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from collections import defaultdict
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/08-docling")]

import xycut  # noqa: E402

from hiresense import pdf_text, screen  # noqa: E402
from hiresense.api.engine import PROFILE_PROMPT, TOOL_MODEL  # noqa: E402
from hiresense.cache import CachedReader  # noqa: E402
from hiresense.evaluate import Counts, score  # noqa: E402
from hiresense.evidence import canon  # noqa: E402
from hiresense.judge import private_view  # noqa: E402
from hiresense.ollama_reader import OllamaReader, ReaderError  # noqa: E402
from hiresense.profile import read_profile  # noqa: E402
from hiresense.scenarios import pdf_path  # noqa: E402
from hiresense.taxonomy import load_taxonomy  # noqa: E402

HERE = Path(__file__).resolve().parent
TAXONOMY = load_taxonomy()[1]
TODAY = date(2026, 12, 29)
FACTS = {"job_titles": "job title + employer", "job_dates": "job dates", "education": "degree + year", "education_names": "subject + school"}
HIDDEN = pdf_text.IDENTITY_SECTIONS
METHODS = ("own", "docling", "xycut")


@contextmanager
def reading(method: str, blocks: list | None = None):
    """extract() asks for the order of one page after another; answer in another way."""
    own, page = pdf_text._reading_order, 0
    if method == "own":
        yield
        return

    def order(lines):
        nonlocal page
        page += 1
        if method == "xycut":
            return xycut.order(lines)
        return by_blocks(lines, [b[2:] for b in blocks if b[0] == page])

    pdf_text._reading_order = order
    try:
        yield
    finally:
        pdf_text._reading_order = own


def by_blocks(lines, boxes):
    """Cut the stored lines where they pass from one block to another or to another row, and put the pieces in the order of the blocks."""
    def home(c) -> int:
        x, y = (c.left + c.right) / 2, (c.low + c.high) / 2
        inside = [(r - l) * (t - b) for l, r, b, t in boxes]
        at = [n for n, (l, r, b, t) in enumerate(boxes) if l - 1 <= x <= r + 1 and b - 1 <= y <= t + 1]
        if at:
            return min(at, key=inside.__getitem__)
        far = [max(l - x, 0, x - r) + 3 * max(b - y, 0, y - t) for l, r, b, t in boxes]      # sooner the block beside it
        return min(range(len(boxes)), key=far.__getitem__)

    if not boxes:
        return lines
    groups = defaultdict(list)
    for line in lines:
        part, at, last = [], None, None
        for c in [*line, None]:
            here = at if c is not None and c.left is None else home(c) if c is not None else None
            row = c is not None and c.left is not None and last is not None and not (c.low < last.high and last.low < c.high)
            if part and (c is None or here != at or row):
                if box := pdf_text._box(part):
                    groups[at].append((part, box))
                part = []
            if c is not None:
                part.append(c)
                at = here
                last = c if c.left is not None else last
    # Its order takes dates at the right edge for a column of their own; give them back to their rows.
    flat = [(n, piece) for n in sorted(groups) for piece in groups[n]]
    moved = xycut.stray_dates([piece for _, piece in flat])
    final = defaultdict(list)
    for i, (n, piece) in enumerate(flat):
        final[flat[moved[i]][0] if i in moved else n].append(piece)
    return [row for n in sorted(final) for row in pdf_text._rows(final[n])]


def right_section(resume, truth: list[dict]) -> tuple[int, int]:
    """Of the blocks of text on the page, how many ended up in the section they belong to. Identity, personal lines and transcript count as one."""
    seen, right, total = [(canon(x.text), "hidden" if x.section in HIDDEN else x.section) for x in resume.lines], 0, 0
    for t in truth:
        text = canon(t["text"])
        if pdf_text.heading_section(t["text"]) or len(text) < 3:
            continue
        want = "hidden" if t["section"] in HIDDEN else t["section"]
        found = [s for line, s in seen if len(line) >= 3 and (line in text or text in line)]
        total += 1
        right += bool(found) and want in found and sum(s == want for s in found) * 2 >= len(found)
    return right, total


def true_years(key: dict) -> float:
    months = set()
    for job in key["experience"]:
        a, b = ([int(v) for v in (job[k] or TODAY.isoformat()[:7]).split("-")[:2]] for k in ("start", "end"))
        months |= set(range(a[0] * 12 + a[1], b[0] * 12 + b[1] + 1))
    return len(months) / 12


def leaks(resume, key: dict) -> list[str]:
    shown = " ".join(x.text for x in private_view(resume).resume.lines)
    return [v for v in key.get("private", []) if (any(ch.isdigit() for ch in v) or "@" in v or v in key["private"][:2]) and v in shown]


def run(split: str) -> dict:
    if split == "old":
        ids = [f"R-{n:03d}" for n in range(2, 151, 3)]
        keys = {r: yaml.safe_load((ROOT / "dataset/rag/labels" / f"{r}.yaml").read_text(encoding="utf-8")) for r in ids}
        paths, seen = {r: pdf_path(r) for r in ids}, "docling-old.json"
    else:
        keys = {r: k for r, k in json.loads((HERE / "keys.json").read_text(encoding="utf-8")).items() if k["split"] == split}
        paths, seen = {r: HERE / "pdf" / f"{r}.pdf" for r in keys}, "docling.json"
    blocks = json.loads((HERE / "output" / seen).read_text(encoding="utf-8"))["files"]
    reader, each = CachedReader(OllamaReader(TOOL_MODEL)), {m: {} for m in METHODS}
    for rid, key in keys.items():
        for method in each:
            with reading(method, blocks[rid]["blocks"]):
                resume = pdf_text.extract(paths[rid])
            try:
                found = {rid: read_profile(rid, resume, reader, TAXONOMY, PROFILE_PROMPT).extraction}
            except ReaderError as e:
                found = {}
                print(rid, method, "failed:", str(e)[:80])
            r = score(found, {rid: key})
            worked, true = screen.years(screen.card(resume, TAXONOMY).spans, TODAY) or 0, true_years(key)
            each[method][rid] = {"counts": {n: getattr(r, n) for n in [*FACTS, "skills"]}, "leaks": leaks(resume, key),
                                 "sections": right_section(resume, key.get("lines", [])), "wrong_years": abs(worked - true) > 0.5}
        print(rid, end=" ", flush=True)
    print()
    return {"split": split, "resumes": len(keys), "model_calls": reader.misses, "seconds_docling": round(statistics.median(
        blocks[r]["seconds"] for r in keys), 2), **report(each, keys)}


def f1(rows: list[dict], names) -> float:
    c = [r["counts"][n] for r in rows for n in names]
    return Counts(sum(x.tp for x in c), sum(x.fp for x in c), sum(x.fn for x in c)).as_dict()["f1"] or 0.0


def report(each: dict, keys: dict) -> dict:
    ids, draw, out = list(keys), random.Random("08"), {}
    names = {**{t: [n] for n, t in FACTS.items()}, "all facts": list(FACTS), "skills": ["skills"]}
    draws = [draw.choices(ids, k=len(ids)) for _ in range(2000)]
    for title, fields in names.items():
        out[title] = {m: f1(list(rows.values()), fields) for m, rows in each.items()}
        for m in METHODS[1:]:
            diff = sorted(f1([each[m][i] for i in d], fields) - f1([each["own"][i] for i in d], fields) for d in draws)
            out[title][f"{m} - own"] = [round(out[title][m] - out[title]["own"], 3), round(diff[49], 3), round(diff[1949], 3)]
    for m, rows in each.items():
        total = sum(r["sections"][1] for r in rows.values())
        out[m] = {"blocks_in_the_right_section": round(sum(r["sections"][0] for r in rows.values()) / total, 3) if total else None,
                  "resumes_with_personal_data_shown": [i for i, r in rows.items() if r["leaks"]],
                  "resumes_with_wrong_years_of_work": [i for i, r in rows.items() if r["wrong_years"]],
                  "resumes_with_a_wrong_fact": [i for i, r in rows.items() if any(r["counts"][n].fp or r["counts"][n].fn for n in FACTS)]}
    if "layout" in next(iter(keys.values())):
        out["all facts by layout"] = {lay: [f1([each[m][i] for i in ids if keys[i]["layout"] == lay], list(FACTS)) for m in each]
                                      for lay in sorted({k["layout"] for k in keys.values()})}
    return out


if __name__ == "__main__":
    result = run(sys.argv[1])
    (HERE / "output" / f"{sys.argv[1]}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    for k, v in result.items():
        print(k, v if not isinstance(v, dict) else json.dumps(v))
