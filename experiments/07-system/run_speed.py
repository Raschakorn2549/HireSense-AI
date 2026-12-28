"""Step 6.5 — how long does the user wait? Through nginx, the API, the queue and the real models.

    docker compose up --build --wait                                     (with stack.yml: empty caches)
    .venv/Scripts/python.exe -I -B -X utf8 experiments/07-system/run_speed.py

Dev data only, all synthetic. Each request is sent twice: first the models answer, then the cache.
"Seconds" are from the click to the finished answer, one request at a time, on an otherwise idle
machine. Nothing is thrown away: a failed task is counted and its time is kept apart.
The first run was made while a game used the same graphics card, and everything took about twice as
long. So the card must be idle before this starts, and its state during the run is reported.

  start   the first question when Ollama has no model in memory
  F3      20 dev questions of Phase 4 that go to the model (every 3rd of them)
  words   20 dev questions that name skills: since step 6.7 these are searched without a model
  near    10 questions, "show the closest passages" (search by meaning, no answer written)
  F1      10 resumes (every 15th)
  F2      the 6 jobs, 10 resumes each
  F4      every message of the 10 dev scenarios of Phase 5, approved or rejected as they say
  queue   5 new questions for the model at once; meanwhile, how fast the rest of the API answers
The first measurement (2026-12-26) sent every question to the model, so its F3 used other questions.
There is no target: the plan (§5) asks for the numbers.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(HERE)]

from live import call, new_thread, ok, wait  # noqa: E402

from hiresense.api.app import MODELS  # noqa: E402
from hiresense.find import ask  # noqa: E402
from hiresense.questions import read_jsonl  # noqa: E402
from hiresense.scenarios import AGENT_DATA, load_scenarios  # noqa: E402
from hiresense.taxonomy import load_taxonomy  # noqa: E402


def spread(values: list[float]) -> dict:
    """Nearest rank: p95 is a time that was really measured (with 20 values, the second longest)."""
    v = sorted(values)
    at = lambda p: round(v[max(0, math.ceil(p * len(v)) - 1)], 2)        # noqa: E731
    return {"n": len(v), "p50": at(.5), "p95": at(.95), "max": round(v[-1], 2)} if v else {"n": 0}


class Timer:
    def __init__(self):
        self.seconds: list[float] = []
        self.accept_ms: list[float] = []
        self.failed: list[dict] = []

    def run(self, path: str, body=None) -> dict:
        t = time.perf_counter()
        task = ok(path, body, "POST")["task"]
        self.accept_ms.append(1000 * (time.perf_counter() - t))
        done = wait(task)
        s = time.perf_counter() - t
        if done["status"] == "done":
            self.seconds.append(s)
        else:
            self.failed.append({"path": path, "error": done["error"], "seconds": round(s, 1)})
        return done

    def report(self) -> dict:
        return spread(self.seconds) | {"failed": self.failed, "accept_ms": spread(self.accept_ms)}


def card() -> dict:
    line = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,clocks.sm,temperature.gpu", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, check=True).stdout
    return dict(zip(("busy_percent", "mhz", "celsius"), map(int, line.split(","))))


def must_be_idle() -> None:
    """Something else on the card would be measured too."""
    seen = []
    for _ in range(10):
        seen.append(card()["busy_percent"])
        time.sleep(0.5)
    if sorted(seen)[5] > 10:
        raise SystemExit(f"another program is using the graphics card ({seen} % busy): close it first")


def f4(t: Timer) -> None:
    for sc in load_scenarios(AGENT_DATA / "scenarios-dev.yaml"):
        thread = new_thread()
        for turn in sc.turns:
            t.run(f"/agent/threads/{thread}/messages", {"text": turn.user})
            now = ok(f"/agent/threads/{thread}")
            if now["status"] == "waiting":
                ok(f"/agent/threads/{thread}/approvals", {"approvals": {a["id"]: turn.hr == "approve" for a in now["pending"]}})


def queue(questions: list[str]) -> dict:
    """All at once. The page keeps working while the one worker is busy: that is measured too."""
    stop, light = threading.Event(), {"/health": [], "/resumes": [], "/resumes/R-012": [], "/jobs/job-001/candidates": []}

    def browse():
        while not stop.is_set():
            for path, ms in light.items():
                t = time.perf_counter()
                ok(path)
                ms.append(1000 * (time.perf_counter() - t))
            time.sleep(0.2)
    browser = threading.Thread(target=browse)
    browser.start()
    t = time.perf_counter()
    tasks = [ok("/ask", {"question": q})["task"] for q in questions]
    ahead = [ok(f"/tasks/{i}")["ahead"] for i in tasks]
    waited = []
    for i in tasks:
        assert wait(i)["status"] == "done"
        waited.append(round(time.perf_counter() - t, 1))
    stop.set()
    browser.join()
    return {"asked_at_once": len(questions), "ahead_when_asked": ahead, "answered_after_seconds": waited,
            "meanwhile_ms": {k: spread(v) for k, v in light.items()}}


def main() -> int:
    began = time.time()
    status, answer = call("/health")
    if status != 200 or answer["status"] != "ok":
        raise SystemExit(f"the copy of the system is not ready: {answer}")
    taxonomy = load_taxonomy()[1]
    questions = [q.text for q in read_jsonl() if q.split == "dev"]
    by_words = [q for q in questions if ask(q, taxonomy).complete]
    by_model = [q for q in questions if q not in by_words]
    asked, extra = by_model[::3][:20], by_model[1::3][:6]
    assert not set(asked) & set(extra)
    for m in MODELS:
        subprocess.run(["ollama", "stop", m], capture_output=True, check=False)      # out of memory, not deleted
    time.sleep(3)
    must_be_idle()
    watched, done = [], threading.Event()

    def watch():
        while not done.wait(5):
            watched.append(card())
    threading.Thread(target=watch, daemon=True).start()
    cold = Timer()
    cold.run("/ask", {"question": extra[0]})
    out = {"machine": "Windows 11, RTX 3060 6 GB, Docker Desktop (WSL 4 GB)", "split": "dev",
           "first_question_no_model_in_memory": cold.report()}
    if cold.failed or cold.seconds[0] < 1:
        raise SystemExit("the first answer came from a cache: start with empty volumes")
    steps = {
        "F3": lambda t: [t.run("/ask", {"question": q}) for q in asked],
        "words": lambda t: [t.run("/ask", {"question": q}) for q in by_words[::3][:20]],
        "near": lambda t: [t.run("/ask", {"question": q, "nearby": True}) for q in by_words[1::6][:10]],
        "F1": lambda t: [t.run(f"/resumes/R-{n:03d}/profile") for n in range(5, 155, 15)],
        "F2": lambda t: [t.run(f"/jobs/job-00{n}/ranking", {"top": 10}) for n in range(1, 7)],
        "F4": f4,
    }
    for name, step in steps.items():
        out[name] = {}
        for kind in ("model", "cache"):
            t = Timer()
            step(t)
            out[name][kind] = t.report()
        print(name, json.dumps(out[name]), f"{time.time() - began:.0f}s", flush=True)
        if name == "F3":
            out["queue"] = queue(extra[1:])
            print("queue", json.dumps(out["queue"]), flush=True)
    done.set()
    out["graphics_card"] = {k: spread([w[k] for w in watched]) for k in ("busy_percent", "mhz", "celsius")}
    out["minutes"] = round((time.time() - began) / 60, 1)
    (HERE / "output" / "speed.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
