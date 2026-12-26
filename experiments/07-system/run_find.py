"""Step 6.7 — questions that name a skill: the words of every resume (now) against the model (before).

    .venv/Scripts/python.exe -I -B -X utf8 experiments/07-system/run_find.py            # the rules, ~10 s, no model
    .venv/Scripts/python.exe -I -B -X utf8 experiments/07-system/run_find.py --model    # also asks the model (Ollama, ~1.5 min)

docs/review-web.md §3.1 found that Ask named 16 of 90 people for 8 skills. Measured here on the 150
synthetic resumes, whose answer key says which skills each person used at work and which they only state:

  skills   "Who has used X at work?" for every skill in the pool, by rules
  review   the review's 8 skills, by rules and (--model) as the page answered them before
  dev      the Phase 4 dev questions that the rules take over (test questions are not opened)

The rules were written while looking at these same resumes, so this shows that nobody is left out
here; it does not promise the same for real resumes, which are written in more ways.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]

from hiresense.find import ask, search  # noqa: E402
from hiresense.pdf_text import extract  # noqa: E402
from hiresense.questions import load_corpus, read_jsonl  # noqa: E402
from hiresense.scenarios import pdf_path  # noqa: E402
from hiresense.screen import card  # noqa: E402
from hiresense.taxonomy import load_taxonomy  # noqa: E402

TAXONOMY = load_taxonomy()[1]
REVIEW = ["docker", "postgresql", "power_bi", "airflow", "react", "kubernetes", "tensorflow", "tableau"]


def count(found: set, key: set) -> dict:
    return {"right": len(found & key), "extra": len(found - key), "missed": len(key - found)}


def add(total: dict, one: dict) -> None:
    for k, v in one.items():
        total[k] = total.get(k, 0) + v


def with_rates(c: dict) -> dict:
    found, key = c["right"] + c["extra"], c["right"] + c["missed"]
    return c | {"recall": round(c["right"] / key, 3), "precision": round(c["right"] / found, 3) if found else None}


def by_model(skills: list[str], facts: dict) -> dict:
    """What Ask did before: the 10 closest passages, read by the model."""
    from hiresense.agent_tools import build_pool, load_jobs
    from hiresense.answer import answer
    from hiresense.api.app import DEFAULT_OLLAMA_URL
    from hiresense.api.engine import measured_models
    from hiresense.retrieve import Dense
    from hiresense.store_pg import DIM, EMBED
    from hiresense.vectorstore import SqliteVecStore

    models = measured_models(DEFAULT_OLLAMA_URL)

    def dense(index):
        index.add_vectors(EMBED, models.embedder, SqliteVecStore(DIM))
        return [Dense(index, EMBED, models.embedder)]
    pool = build_pool({rid: extract(pdf_path(rid)) for rid in facts}, load_jobs(), models.readers, TAXONOMY, dense=dense)
    out = {}
    for sid in skills:
        text = f"Who has used {TAXONOMY[sid]['canonical']} at work?"
        top = [pool.chunks[c] for c in pool.retriever.search(text, pool.k)]
        out[sid] = set(answer(models.readers.answer, f"find-{sid}", text, top, pool.resumes)[0].resumes)
    return out


def main() -> int:
    facts = {f.rid: f for f in load_corpus()}
    cards = {rid: card(extract(pdf_path(rid)), TAXONOMY) for rid in facts}
    private, skills = {r: c.private for r, c in cards.items()}, {r: c.skills for r, c in cards.items()}

    def places(sid: str) -> dict[str, str]:
        q = ask(f"Who has used {TAXONOMY[sid]['canonical']} at work?", TAXONOMY)
        assert q.complete, sid
        return {h.rid: h.place for h in search(q, private, skills)}

    report: dict = {"resumes": len(facts)}
    anywhere, work = {}, {}
    pool_skills = sorted({s for f in facts.values() for s in f.stated})
    for sid in pool_skills:
        got = places(sid)
        add(anywhere, count({r for r, p in got.items() if p != "learning"}, {r for r, f in facts.items() if sid in f.stated}))
        add(work, count({r for r, p in got.items() if p == "work"}, {r for r, f in facts.items() if sid in f.at_work}))
    report["skills"] = {"questions": len(pool_skills), "named_anywhere": with_rates(anywhere), "in_the_work_history": with_rates(work)}

    model = by_model(REVIEW, facts) if "--model" in sys.argv else None
    rules_total, model_total, rows = {}, {}, {}
    for sid in REVIEW:
        key = {r for r, f in facts.items() if sid in f.at_work}
        found = {r for r, p in places(sid).items() if p == "work"}
        rows[sid] = {"used_at_work": len(key), "words": count(found, key)}
        add(rules_total, count(found, key))
        if model:
            rows[sid]["model"] = count(model[sid], key)
            add(model_total, count(model[sid], key))
    report["review"] = {"skills": rows, "words": with_rates(rules_total)} | ({"model": with_rates(model_total)} if model else {})

    dev = [q for q in read_jsonl() if q.split == "dev"]
    taken = [(q, a) for q in dev if (a := ask(q.text, TAXONOMY)).complete]
    exact = sum({h.rid for h in search(a, private, skills) if h.place == "work" or (h.place == "other" and not a.at_work)}
                == set(q.answers) for q, a in taken)
    report["dev"] = {"questions": len(dev), "answered_by_words": len(taken), "exactly_right": exact}
    out = Path(__file__).resolve().parent / "output" / "find-dev.json"
    if model:
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
