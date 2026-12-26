"""Step 6.5 — talks to the running copy of the system (stack.yml) the way the page does."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:18080/api"


def call(path: str, body=None, method: str | None = None, headers: dict | None = None) -> tuple[int, object]:
    """(status, answer). A body makes it a POST."""
    data = None if body is None and method != "POST" else json.dumps(body).encode()
    request = urllib.request.Request(BASE + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"} | (headers or {}))
    try:
        with urllib.request.urlopen(request, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        text = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(text)
        except ValueError:
            return e.code, text


def ok(path: str, body=None, method: str | None = None):
    status, answer = call(path, body, method)
    if status >= 300:
        raise RuntimeError(f"{path}: {status} {answer}")
    return answer


def wait(task: int, seconds: float = 600) -> dict:
    end = time.time() + seconds
    while time.time() < end:
        t = ok(f"/tasks/{task}")
        if t["status"] in ("done", "failed"):
            return t
        time.sleep(0.05)
    raise TimeoutError(f"task {task} is still {t['status']}")


def say(thread: str, text: str) -> dict:
    """One message, answered. The finished task."""
    return wait(ok(f"/agent/threads/{thread}/messages", {"text": text})["task"])


def new_thread() -> str:
    return ok("/agent/threads", method="POST")["id"]
