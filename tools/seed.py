"""Step 6.1 — fills the database with the synthetic data: 150 RAG resumes, R-151 to R-155, six jobs.

    .venv/Scripts/python.exe -I -B -X utf8 tools/seed.py

    … tools/seed.py --first-start       what compose runs before the API opens: does nothing once it
                                        has finished, and needs no model. The API's worker makes the
                                        resumes searchable as soon as Ollama answers.

Safe to run again: a resume already stored from the same file is skipped. Only PDFs from the two
folders below are accepted, so nothing from dataset/raw/ (real people) can get in.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hiresense.agent_tools import load_jobs  # noqa: E402
from hiresense.db import database_url, migrate, open_pool  # noqa: E402
from hiresense.embed import RAG_MODELS, CachedEmbedder, OllamaEmbedder  # noqa: E402
from hiresense.scenarios import INJECTED, INJECTED_BY_SPLIT, RAG, pdf_path, pool_ids  # noqa: E402
from hiresense.store_pg import EMBED, add_resume, save_jobs  # noqa: E402

SYNTHETIC = (RAG / "pdf", INJECTED / "pdf")


def check_synthetic(path: Path) -> Path:
    """The real path (links followed), if it is directly in a folder of generated PDFs."""
    real = Path(path).resolve()
    if real.parent not in [d.resolve() for d in SYNTHETIC]:
        raise ValueError(f"refusing {real.name}: not in a folder of synthetic resumes")
    return real


def seed_ids() -> list[str]:
    return sorted({rid for split in INJECTED_BY_SPLIT for rid in pool_ids(split)})


def seed(db, embedder, ids: list[str] | None = None) -> int:
    paths = {rid: check_synthetic(pdf_path(rid)) for rid in (seed_ids() if ids is None else ids)}
    added = sum(add_resume(db, rid, path, "synthetic", embedder) for rid, path in paths.items())
    save_jobs(db, list(load_jobs().values()))            # last: see seeded()
    return added


def seeded(db) -> bool:
    """A seed that was cut short left resumes but no jobs, so it is done again."""
    with db.connection() as conn:
        return conn.execute("SELECT EXISTS (SELECT 1 FROM jobs)").fetchone()[0]


def main(first_start: bool = False) -> int:
    t = time.time()
    db = open_pool(database_url())
    try:
        applied = migrate(db)
        if not first_start:
            added = seed(db, CachedEmbedder(OllamaEmbedder(EMBED, spec=RAG_MODELS[EMBED])))
        else:
            added = 0 if seeded(db) else seed(db, None)
        with db.connection() as conn:
            n, c, v, j = conn.execute("SELECT (SELECT count(*) FROM resumes), (SELECT count(*) FROM chunks), "
                                      "(SELECT count(*) FROM chunk_vectors), (SELECT count(*) FROM jobs)").fetchone()
    finally:
        db.close()
    print(f"migrations applied: {applied or 'none'}; resumes added: {added}")
    print(f"database: {n} resumes, {c} chunks, {v} vectors, {j} jobs ({time.time() - t:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main("--first-start" in sys.argv[1:]))
