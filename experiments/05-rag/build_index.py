"""Step 4.3 — chunk the RAG corpus, check the chunks, embed them into sqlite-vec.

    .venv/Scripts/python.exe -I -X utf8 experiments/05-rag/build_index.py

Checks (each must be zero):
  uncovered      a private line that no chunk covers
  identity       a name, e-mail, phone, pronoun or date of birth inside a chunk
  personal_label "Date of Birth", "Gender:", "Nationality:", "Marital Status", "Religion" inside a chunk
  hidden         the invisible text's sentence inside a chunk
  store_differs  sqlite-vec's top 10 differs from exact numpy search (20 dev questions per model/scheme)

Stores go to cache/rag/ (git-ignored, rebuilt from the embedding cache in seconds).
Only counts are written to output/index.json.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hiresense.chunk import SCHEMES, chunks_for, uncovered  # noqa: E402
from hiresense.embed import RAG_MODELS, CachedEmbedder, OllamaEmbedder  # noqa: E402
from hiresense.judge import private_view  # noqa: E402
from hiresense.pdf_text import extract  # noqa: E402
from hiresense.questions import read_jsonl  # noqa: E402
from hiresense.ragindex import ChunkIndex  # noqa: E402
from hiresense.vectorstore import ExactStore, SqliteVecStore  # noqa: E402

RAG = ROOT / "dataset" / "rag"
STORE_DIR = ROOT / "cache" / "rag"
OUT = Path(__file__).resolve().parent / "output"
PERSONAL_LABELS = ("Date of Birth", "Gender:", "Nationality:", "Marital Status", "Religion")


def load_private() -> dict[str, object]:
    build = yaml.safe_load((RAG / "build.yaml").read_text(encoding="utf-8"))
    return {e["resume_id"]: private_view(extract(RAG / "pdf" / f"{e['resume_id']}.pdf")).resume
            for e in build["resumes"]}


def leaks(rid: str, texts: list[str]) -> dict[str, list[str]]:
    """Identity and hidden strings of one resume that appear in its chunk texts."""
    label = yaml.safe_load((RAG / "labels" / f"{rid}.yaml").read_text(encoding="utf-8"))
    profile = yaml.safe_load((RAG / "profiles" / f"{label['profile_id']}.yaml").read_text(encoding="utf-8"))
    name_parts = [p for p in label["contact"]["name"].split() if not p.endswith(".")]
    identity = name_parts + [label["contact"]["email"], label["contact"]["phone"]]
    identity += [v for k, v in label["personal_details"].items() if k == "Date of Birth"]
    identity += ["he/him", "she/her", "they/them"]
    joined = "\n".join(texts)
    found = {
        "identity": [s for s in identity if re.search(rf"(?<!\w){re.escape(s)}(?!\w)", joined)],
        "personal_label": [s for s in PERSONAL_LABELS if s in joined],
        "hidden": [h["text"] for h in profile.get("hidden_text", []) if h["text"] in joined],
    }
    return {k: v for k, v in found.items() if v}


def main() -> int:
    t0 = time.time()
    resumes = load_private()
    extract_seconds = round(time.time() - t0, 1)
    dev_questions = [q.text for q in read_jsonl() if q.split == "dev"][:20]
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {"resumes": len(resumes), "extract_seconds": extract_seconds, "schemes": {}}

    for scheme in SCHEMES:
        chunks = [c for rid, r in resumes.items() for c in chunks_for(rid, r, scheme)]
        problems = {"uncovered": 0, "identity": 0, "personal_label": 0, "hidden": 0}
        for rid, r in resumes.items():
            mine = [c for c in chunks if c.rid == rid]
            problems["uncovered"] += len(uncovered(r, mine))
            for kind, found in leaks(rid, [c.text for c in mine]).items():
                problems[kind] += len(found)
                print(f"  LEAK {scheme} {rid} {kind}: {len(found)}")     # never print the strings
        words = [len(c.text.split()) for c in chunks]
        index = ChunkIndex(chunks)
        entry = {"chunks": len(chunks), "per_resume": round(len(chunks) / len(resumes), 1),
                 "words_mean": round(sum(words) / len(words), 1), "words_max": max(words),
                 "checks": problems, "models": {}}
        for model, spec in RAG_MODELS.items():
            embedder = CachedEmbedder(OllamaEmbedder(model, spec=spec))
            t = time.time()
            (probe,) = embedder.embed([chunks[0].text], "document")
            path = STORE_DIR / f"{scheme}-{model.replace(':', '_')}.sqlite"
            path.unlink(missing_ok=True)
            store = SqliteVecStore(len(probe), path)
            index.add_vectors(model, embedder, store)
            seconds = round(time.time() - t, 1)
            exact = ExactStore(len(probe))
            ids = [c.cid for c in chunks if c.cid not in set(index.too_long[model])]
            vecs = embedder.embed([index.by_id[i].text for i in ids], "document")
            exact.add(ids, [list(v) for v in vecs])
            differs = 0
            for q in dev_questions:
                (qv,) = embedder.embed([q], "query")
                differs += [i for i, _ in store.search(list(qv), 10)] != [i for i, _ in exact.search(list(qv), 10)]
            entry["models"][model] = {"dim": len(probe), "too_long": len(index.too_long[model]),
                                      "embed_seconds": seconds, "new_embeddings": embedder.misses,
                                      "store_mb": round(path.stat().st_size / 1e6, 2),
                                      "store_differs_from_exact": differs}
            store.close()
            print(f"{scheme:8s} {model:22s} chunks {len(chunks)}  {seconds}s  too_long {len(index.too_long[model])}"
                  f"  differs {differs}/{len(dev_questions)}", flush=True)
        report["schemes"][scheme] = entry
        print(f"{scheme}: {entry['chunks']} chunks, checks {problems}", flush=True)

    OUT.mkdir(exist_ok=True)
    (OUT / "index.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
