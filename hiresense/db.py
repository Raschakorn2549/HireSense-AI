"""Step 6.1 — the PostgreSQL connection and its migrations (plain SQL files, no ORM).

    pool = open_pool(database_url()); migrate(pool)

Migrations are db/migrations/NNN_name.sql, applied in order, each in its own transaction, and
recorded with the file's hash: editing a file that was already applied is an error, because the
database would no longer be what the files say. LangGraph's checkpoint tables follow.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

ROOT = Path(__file__).resolve().parents[1]
MIGRATIONS = ROOT / "db" / "migrations"
_LOCK = 6_100_001                    # any fixed number: two programs must not migrate at once


def database_url() -> str:
    """DATABASE_URL, or the compose database on this machine with the password in .env."""
    if url := os.environ.get("DATABASE_URL"):
        return url
    env = ROOT / ".env"
    for line in env.read_text(encoding="utf-8").splitlines() if env.exists() else ():
        key, _, value = line.partition("=")
        if key.strip() == "POSTGRES_PASSWORD" and value.strip():
            return f"postgresql://hiresense:{value.strip()}@127.0.0.1:5432/hiresense"
    raise RuntimeError("no database: set DATABASE_URL, or POSTGRES_PASSWORD in .env")


def _configure(conn: psycopg.Connection) -> None:
    if conn.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'").fetchone():
        register_vector(conn)


def open_pool(url: str, max_size: int = 8, wait: bool = True) -> ConnectionPool:
    """Autocommit connections (LangGraph needs them): several statements that belong together
    must be inside `with conn.transaction()`. wait=False: return before the server answers."""
    pool = ConnectionPool(url, min_size=1, max_size=max_size, open=False, configure=_configure, timeout=10,
                          check=ConnectionPool.check_connection,      # the server may have restarted since
                          kwargs={"autocommit": True, "prepare_threshold": 0, "connect_timeout": 5})
    pool.open(wait=wait, timeout=10)
    return pool


def migrate(pool: ConnectionPool, folder: Path = MIGRATIONS) -> list[str]:
    """Applies what is missing and returns the names of the files applied now."""
    applied = []
    with pool.connection() as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (_LOCK,))
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (name text PRIMARY KEY, "
                         "sha256 text NOT NULL, applied_at timestamptz NOT NULL DEFAULT now())")
            done = dict(conn.execute("SELECT name, sha256 FROM schema_migrations").fetchall())
            for path in sorted(folder.glob("*.sql")):
                sql = path.read_text(encoding="utf-8")
                sha = hashlib.sha256(sql.encode("utf-8")).hexdigest()
                if path.name in done:
                    if done[path.name] != sha:
                        raise RuntimeError(f"{path.name} was changed after it was applied; add a new migration")
                    continue
                with conn.transaction():
                    conn.execute(sql, prepare=False)      # a file holds many statements
                    conn.execute("INSERT INTO schema_migrations (name, sha256) VALUES (%s, %s)", (path.name, sha))
                applied.append(path.name)
            PostgresSaver(conn).setup()
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (_LOCK,))
    if applied:
        pool.drain()                 # connections opened before the extension existed do not know its type
    return applied
