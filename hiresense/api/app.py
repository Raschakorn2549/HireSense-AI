"""The API (steps 6.0 and 6.2): F1 to F4 over HTTP. Slow work is a task; see api/tasks.py.

    .venv/Scripts/python.exe -X utf8 -m uvicorn hiresense.api.app:main --factory --host 127.0.0.1 --port 8000

There is no login (one user, one machine), so nobody else may reach the API:
  - compose binds every port to 127.0.0.1;
  - TrustedHostMiddleware refuses other host names (a site that points its own name at 127.0.0.1);
  - a request that changes something is refused when another site's page sent it (Origin).

POST /agent/threads/{id}/approvals is the only way an action can happen, and it can only answer
what the agent's graph is waiting for. No endpoint runs an action, or takes one's content.

/health always answers 200 while the API itself runs; `status` says when a part is missing.
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable
from contextlib import asynccontextmanager

import psycopg
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from psycopg import errors
from starlette.middleware.trustedhost import TrustedHostMiddleware
from urllib.parse import urlsplit

from hiresense.api.engine import AGENT_MODEL, TOOL_MODEL, measured_models
from hiresense.api.routes import Service, make_router
from hiresense.api.schemas import Health, Part
from hiresense.api.tasks import DB_DOWN
from hiresense.db import database_url, open_pool

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
ALLOWED_HOSTS = ["127.0.0.1", "localhost", "api"]        # "api": the service name inside compose
MODELS = (TOOL_MODEL, AGENT_MODEL, "bge-m3:latest")      # what F1–F4 were measured with
TIMEOUT = 3                                               # seconds, per part


def check_db() -> Part:
    try:
        url = database_url()
    except RuntimeError:
        return Part(ok=False, detail="DATABASE_URL is not set")
    try:
        with psycopg.connect(url, connect_timeout=TIMEOUT) as conn:
            row = conn.execute("SELECT default_version FROM pg_available_extensions WHERE name = 'vector'").fetchone()
    except psycopg.Error as e:
        return Part(ok=False, detail=f"cannot connect ({type(e).__name__})")     # no URL: it holds the password
    if row is None:
        return Part(ok=False, detail="connected, but pgvector is not available")
    return Part(ok=True, detail=f"PostgreSQL, pgvector {row[0]}")


def ollama_url() -> str:
    return os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL)


def check_ollama() -> Part:
    try:
        with urllib.request.urlopen(f"{ollama_url()}/api/tags", timeout=TIMEOUT) as r:
            names = {m["name"] for m in json.load(r)["models"]}
    except (OSError, ValueError, KeyError) as e:
        return Part(ok=False, detail=f"cannot reach Ollama ({type(e).__name__})")
    missing = [m for m in MODELS if m not in names]
    if missing:
        return Part(ok=False, detail=f"missing models: {', '.join(missing)}")
    return Part(ok=True, detail=f"{len(MODELS)} models ready")


def create_app(db: Callable[[], Part] = check_db, ollama: Callable[[], Part] = check_ollama,
               service: Service | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if service:
            service.start()
        yield
        if service:
            service.stop()

    # No /docs page: it loads its scripts from the internet. The schema itself is at /openapi.json.
    app = FastAPI(title="HireSense AI", version="0.6.4", lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def same_site_only(request: Request, call_next):
        origin = request.headers.get("origin")
        if (request.method not in ("GET", "HEAD") and origin is not None
                and urlsplit(origin).netloc != request.headers.get("host")):
            return JSONResponse({"detail": "this request came from another site"}, 403)
        return await call_next(request)

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)

    async def database_down(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": "the database is not ready, try again in a moment"}, 503)

    for kind in (*DB_DOWN, errors.UndefinedTable):        # UndefinedTable: the first start, before migrate
        app.add_exception_handler(kind, database_down)

    @app.get("/health")
    def health() -> Health:
        parts = {"db": db(), "ollama": ollama()}
        return Health(status="ok" if all(p.ok for p in parts.values()) else "degraded", **parts)

    if service:
        app.include_router(make_router(service))
    return app


def main() -> FastAPI:
    return create_app(service=Service(lambda: open_pool(database_url(), wait=False),
                                      lambda: measured_models(ollama_url())))
