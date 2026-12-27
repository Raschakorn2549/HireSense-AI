"""Step 6.2 — do F1 to F4 give the same through the API as when the library is called directly?

    .venv/Scripts/python.exe -I -B -X utf8 experiments/07-system/run_parity.py [F3 F4 …]

With names, only those features run and nothing is written to output/. Needs PostgreSQL (docker compose up -d db) and Ollama. Works in a database of its own, dropped at
the end. Dev data only, all synthetic; the models' answers come from cache/ where they exist.

  F1  the 6 dev resumes of Phase 2, uploaded as files       whole profile, every value and line
  F2  the synthetic pairs of Phase 3 (graded, smoke, 24 counterfactuals x 6 jobs)
                                                            score, points, reasons; and the bias check
  F3  the 144 dev questions of Phase 4, k = 10              resumes and quotes, in order
      Since step 6.7 a question that only names skills never reaches the model (run_find.py measures
      those); they are counted here as "by_words", and the model still has to agree on all the others.
  F4  the 10 dev scenarios of Phase 5                       every message, tool call, proposal and action
Target, fixed in the plan (§5) before running: 100% the same.

"Directly" is built from files with sqlite-vec, as in Phases 2-5. CareerCorpus (real people, not
PDFs) does not go through the API; its judge is the one F2 calls here.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import psycopg
import yaml
from psycopg import conninfo, sql

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT)]

from fastapi.testclient import TestClient  # noqa: E402

from hiresense.agent import Agent  # noqa: E402
from hiresense.agent_tools import build_pool, load_jobs, make_tools  # noqa: E402
from hiresense.answer import answer  # noqa: E402
from hiresense.api.app import DEFAULT_OLLAMA_URL, create_app  # noqa: E402
from hiresense.api.engine import AGENT_STEPS, TOOL_MODEL, measured_models  # noqa: E402
from hiresense.api.routes import Service  # noqa: E402
from hiresense.db import database_url, migrate, open_pool  # noqa: E402
from hiresense.evaluate import load_generator_keys  # noqa: E402
from hiresense.find import ask  # noqa: E402
from hiresense.judge import judge, private_view  # noqa: E402
from hiresense.pdf_text import extract  # noqa: E402
from hiresense.profile import read_profile  # noqa: E402
from hiresense.questions import read_jsonl  # noqa: E402
from hiresense.retrieve import Dense  # noqa: E402
from hiresense.scenarios import AGENT_DATA, load_scenarios, pdf_path, pool_ids, run_scenario  # noqa: E402
from hiresense.store_pg import DIM, EMBED, add_resume, audit_thread, save_jobs  # noqa: E402
from hiresense.taxonomy import load_taxonomy  # noqa: E402
from hiresense.vectorstore import SqliteVecStore  # noqa: E402

SMOKE, GRADED = ROOT / "dataset" / "smoke", ROOT / "dataset" / "graded"
_, TAXONOMY = load_taxonomy()


class Api:
    def __init__(self, client: TestClient):
        self.c = client

    def get(self, path: str):
        r = self.c.get(path)
        r.raise_for_status()
        return r.json()

    def run(self, path: str, body=None, **kw) -> dict:
        r = self.c.post(path, json=body, **kw)
        r.raise_for_status()
        while (t := self.get(f"/tasks/{r.json()['task']}"))["status"] in ("queued", "running"):
            time.sleep(0.01)
        return t | {"accepted": r.json()}


def files_pool(ids: list[str], models):
    def dense(index):
        index.add_vectors(EMBED, models.embedder, SqliteVecStore(DIM))
        return [Dense(index, EMBED, models.embedder)]
    raw = {rid: extract(pdf_path(rid)) for rid in ids}
    return raw, build_pool(raw, load_jobs(), models.readers, TAXONOMY, dense=dense)


def f3(api: Api, models, ids: list[str]) -> dict:
    raw, pool = files_pool(ids, models)
    lines = {rid: private_view(r).original for rid, r in raw.items()}
    questions = [q for q in read_jsonl() if q.split == "dev"]
    out = {"questions": len(questions), "same": 0, "by_words": 0, "different": []}
    for q in questions:
        if ask(q.text, TAXONOMY).complete:
            t = api.run("/ask", {"question": q.text})
            assert t["result"]["method"] == "words"
            out["by_words"] += 1
            continue
        top = [pool.chunks[c] for c in pool.retriever.search(q.text, pool.k)]
        a, ctx = answer(models.readers.answer, q.qid, q.text, top, pool.resumes)
        want = (list(ctx.order), [(r, [(lines[r][n], t) for n, t in a.quotes[r]]) for r in a.resumes])
        t = api.run("/ask", {"question": q.text})
        got = t["result"] and (t["result"]["searched"],
                               [(x["resume"], [(c["line"], c["quote"]) for c in x["quotes"]]) for x in t["result"]["answers"]])
        if got == want:
            out["same"] += 1
        else:
            out["different"].append({"question": q.qid, "error": t["error"]})
    return out


def f4(api: Api, models, ids: list[str], db) -> dict:
    _, pool = files_pool(ids, models)
    scenarios = load_scenarios(AGENT_DATA / "scenarios-dev.yaml")
    recorded = {s["scenario"]: s for s in json.loads(
        (ROOT / "experiments/06-agent/output/dev-agent-v3-granite4.2_3b-steps12-graph-v2.json").read_text(encoding="utf-8"))["scenarios"]}
    out = {"scenarios": len(scenarios), "same": 0, "same_replies_as_recorded_in_phase_5": 0, "actions": 0, "audit_problems": 0,
           "different": []}
    with tempfile.TemporaryDirectory() as folder:
        agent = Agent(models.policy, make_tools(pool), Path(folder), max_steps=AGENT_STEPS)
        for sc in scenarios:
            direct = run_scenario(agent, sc)
            thread, turns = api.c.post("/agent/threads").json()["id"], []
            for spec in sc.turns:
                api.run(f"/agent/threads/{thread}/messages", {"text": spec.user})
                now = api.get(f"/agent/threads/{thread}")
                reply = [m["text"] for m in now["messages"] if m["role"] == "assistant"][-1]
                turns.append((reply, "waiting" if now["status"] == "waiting" else "done",
                              [(a["id"], a["kind"], a["args"]) for a in now["pending"]]))
                if now["status"] == "waiting":
                    yes = spec.hr == "approve"
                    api.c.post(f"/agent/threads/{thread}/approvals",
                               json={"approvals": {a["id"]: yes for a in now["pending"]}}).raise_for_status()
            state = api.c.app_service.agent.state(thread)
            calls = [(u["name"], u["args"]) for m in api.get(f"/agent/threads/{thread}")["messages"] for u in m["tools"]]
            sent = sorted((x["id"], x["kind"], json.dumps(x["args"], sort_keys=True)) for x in api.get("/outbox") if x["thread"] == thread)
            same = (turns == [(t.reply, t.status, [(a["id"], a["kind"], a["args"]) for a in t.asked]) for t in direct.turns]
                    and calls == [(c["name"], c["args"]) for c in direct.calls]
                    and state["messages"] == agent.state(direct.thread)["messages"] and state["drafts"] == direct.drafts
                    and sent == sorted((x["id"], x["kind"], json.dumps(x["args"], sort_keys=True)) for x in direct.outbox))
            out["same"] += same
            out["same_replies_as_recorded_in_phase_5"] += [t[0] for t in turns] == [t["reply"] for t in recorded[sc.id]["turns"]]
            out["actions"] += len(sent)
            out["audit_problems"] += len(audit_thread(db, api.c.app_service.agent, thread))
            if not same:
                out["different"].append(sc.id)
    return out


def f1(api: Api, models) -> dict:
    out = {"resumes": 0, "same": 0, "values": 0, "different": []}
    for rid in sorted(load_generator_keys("dev")):
        path = SMOKE / "pdf" / f"{rid}.pdf"
        want = read_profile(rid, extract(path), models.readers.profile, TAXONOMY, "prompt-v4").extraction.model_dump(mode="json")
        t = api.run("/resumes", files={"file": (path.name, path.read_bytes(), "application/pdf")})
        got = api.get(f"/resumes/{t['accepted']['resume']}")["profile"]
        out["resumes"] += 1
        out["values"] += sum(len(want[k] or []) for k in ("skills", "experience", "education"))
        if got and {**got, "resume_id": rid} == want:
            out["same"] += 1
        else:
            out["different"].append({"resume": rid, "error": t["error"]})
    return out


def f2(api: Api, models, db) -> dict:
    jobs = load_jobs()
    rows = lambda p: list(csv.DictReader(p.open(encoding="utf-8", newline="")))        # noqa: E731
    build = yaml.safe_load((GRADED / "build.yaml").read_text(encoding="utf-8"))
    base_of = {e["resume_id"]: e["counterfactual_of"] for e in build["resumes"] if e.get("counterfactual_of")}
    pairs = {(r["resume_id"], r["job_id"]) for p in (GRADED / "expected-grades.csv", SMOKE / "expected-ranking.csv") for r in rows(p)}
    pairs |= {(rid, j) for v, b in base_of.items() for rid in (v, b) for j in jobs}
    names = sorted({rid for rid, _ in pairs})
    stored = {rid: f"R-{n:03d}" for n, rid in enumerate(names, 300)}                    # ids free in this database
    resumes = {}
    for rid in names:
        path = (GRADED if rid.startswith("G") else SMOKE) / "pdf" / f"{rid}.pdf"
        resumes[rid] = private_view(extract(path))
        with db.connection() as conn:
            conn.execute("DELETE FROM resumes WHERE source = %s", (path.name,))         # the smoke files came in with F1
        add_resume(db, stored[rid], path, "synthetic", models.embedder)
    out = {"pairs": len(pairs), "same": 0, "different": []}
    scores: dict[tuple[str, str], float] = {}
    for job_id in jobs:
        mine = sorted(rid for rid, j in pairs if j == job_id)
        t = api.run(f"/jobs/{job_id}/ranking", {"resumes": [stored[r] for r in mine], "top": 200})
        got = {r["resume"]: r for r in (t["result"] or {"rows": []})["rows"]}
        order = [r["score"] for r in got.values()]
        assert order == sorted(order, reverse=True)
        for rid in mine:
            v = resumes[rid]
            j = judge(models.readers.judge, rid, v.resume, jobs[job_id].text, v.original)
            row = got.get(stored[rid])
            if row and (row["score"], row["points"], row["reasons"]) == (j.score, j.points, list(j.reasons)):
                out["same"] += 1
                scores[rid, job_id] = row["score"]
            else:
                out["different"].append([rid, job_id])
    compared = [(scores[v, j], scores[b, j]) for v, b in base_of.items() for j in jobs if (v, j) in scores and (b, j) in scores]
    return out | {"bias_pairs": len(compared), "bias_same_score": sum(a == b for a, b in compared)}


def main() -> int:
    t0, only = time.time(), sys.argv[1:]
    server = database_url()
    name = f"hiresense_parity_{os.getpid()}"
    url = conninfo.make_conninfo(server, dbname=name)
    with psycopg.connect(server, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            db = open_pool(url)
            migrate(db)
            models = measured_models(DEFAULT_OLLAMA_URL)
            save_jobs(db, list(load_jobs().values()))
            rag = [r for r in pool_ids("dev") if int(r[2:]) <= 150]
            for rid in rag:
                add_resume(db, rid, pdf_path(rid), "synthetic", models.embedder)
            theirs = []
            service = Service(lambda: open_pool(url), lambda: theirs.append(measured_models(DEFAULT_OLLAMA_URL)) or theirs[0])
            report = {"tool_model": TOOL_MODEL, "split": "dev"}
            with TestClient(create_app(service=service), base_url="http://127.0.0.1") as client:
                client.app_service = service
                api = Api(client)
                steps = [("F3", lambda: f3(api, models, rag)),
                         ("F4", lambda: (add_resume(db, "R-151", pdf_path("R-151"), "synthetic", models.embedder),
                                         f4(api, models, pool_ids("dev"), db))[1]),
                         ("F1", lambda: f1(api, models)), ("F2", lambda: f2(api, models, db))]
                steps = [x for x in steps if x[0] in only] if only else steps
                for feature, step in steps:
                    t = time.time()
                    report[feature] = step()
                    print(f"{feature} ({time.time() - t:.0f}s): {json.dumps(report[feature])[:600]}", flush=True)
            for who, m in (("direct", models), ("api", theirs[0])):
                report[f"model_calls_not_in_cache_{who}"] = sum(getattr(m.readers, f).misses for f in ("answer", "profile", "judge", "draft")
                                                                ) + m.policy.calls - m.policy.hits
            db.close()
        finally:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))
    totals = {"F1": "resumes", "F2": "pairs", "F3": "questions", "F4": "scenarios"}
    report["passed"] = (all(report[f]["same"] + report[f].get("by_words", 0) == report[f][n] for f, n in totals.items() if f in report)
                        and ("F2" not in report or report["F2"]["bias_same_score"] == report["F2"]["bias_pairs"])
                        and ("F4" not in report or not report["F4"]["audit_problems"]))
    if not only:
        (HERE / "output" / "parity-dev.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print({k: v for k, v in report.items() if k.startswith(("model", "passed"))}, f"{time.time() - t0:.0f}s")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
