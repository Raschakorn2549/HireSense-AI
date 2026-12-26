"""The API skeleton (step 6.0). No database, no Ollama."""

import ast
import json
import re
import subprocess
import sys
import threading
from importlib import metadata
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from hiresense.api.app import MODELS, Part, check_db, check_ollama, create_app

ROOT = Path(__file__).resolve().parents[1]
OK = Part(ok=True, detail="fine")
DOWN = Part(ok=False, detail="cannot connect")


def client(db=OK, ollama=OK) -> TestClient:
    return TestClient(create_app(lambda: db, lambda: ollama), base_url="http://127.0.0.1")


def test_health_is_ok_only_when_every_part_is():
    assert client().get("/health").json()["status"] == "ok"
    for down in ({"db": DOWN}, {"ollama": DOWN}):
        r = client(**down).get("/health")
        assert r.status_code == 200 and r.json()["status"] == "degraded"
        assert r.json()[next(iter(down))] == {"ok": False, "detail": "cannot connect"}


def test_a_request_under_another_host_name_is_refused():
    assert client().get("/health", headers={"Host": "evil.example"}).status_code == 400


def test_a_dead_database_is_reported_without_its_password(monkeypatch):
    def unset():
        raise RuntimeError("no database")
    with monkeypatch.context() as m:
        m.setattr("hiresense.api.app.database_url", unset)
        assert check_db() == Part(ok=False, detail="DATABASE_URL is not set")
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:s3cret@127.0.0.1:1/x")
    part = check_db()
    assert not part.ok and "s3cret" not in part.detail


@pytest.fixture
def fake_ollama(monkeypatch):
    names: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"models": [{"name": n} for n in names]}).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_URL", f"http://127.0.0.1:{server.server_port}")
    yield names
    server.shutdown()
    server.server_close()


def test_ollama_needs_every_measured_model(fake_ollama, monkeypatch):
    fake_ollama.extend(MODELS[1:])
    assert check_ollama() == Part(ok=False, detail=f"missing models: {MODELS[0]}")
    fake_ollama.append(MODELS[0])
    assert check_ollama().ok
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:1")
    assert not check_ollama().ok


def test_compose_opens_ports_to_this_machine_only():
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    ports = [p for s in services.values() for p in s.get("ports", [])]
    assert ports and all(str(p).startswith("127.0.0.1:") for p in ports)


def test_compose_gives_containers_synthetic_folders_only():
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    folders = {name: [v for v in s.get("volumes", []) if str(v).startswith((".", "/"))] for name, s in services.items()}
    assert {n for n, f in folders.items() if f} == {"seed"}
    assert set(folders["seed"]) == {f"./dataset/{d}:/app/dataset/{d}:ro" for d in ("rag", "agent/injected", "jobs")}
    allowed = [x for x in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines() if x.startswith("!")]
    assert not any("raw" in x or "cache" in x or x in ("!dataset/", "!tools/") for x in allowed)


def test_the_image_installs_the_versions_we_test_with():
    def pins(path):
        return set(re.findall(r"^([\w.\-\[\]]+==[\w.]+)", (ROOT / path).read_text(encoding="utf-8"), re.M))
    api = pins("docker/requirements-api.txt")
    assert {"fastapi==0.168.4", "langgraph-sdk==0.4.14"} <= api
    for pin in api:                                       # every package, also those pulled in by others
        name, version = re.sub(r"\[.*?\]", "", pin).split("==")
        assert metadata.version(name) == version, pin
    text = (ROOT / "docker/api.Dockerfile").read_text(encoding="utf-8")
    assert "--no-deps" in text                            # nothing outside the list can come along


def test_the_image_has_every_package_the_code_imports():
    """The image once lacked Pillow, which pypdfium2 imports only when asked for a picture: the first
    resume with white text stopped the API. So: no import from outside the list, not even a hidden one."""
    listed = {re.sub(r"[-_.]+", "-", m).lower() for m in
              re.findall(r"^([\w.\-]+)", (ROOT / "docker/requirements-api.txt").read_text(encoding="utf-8"), re.M)}
    owners = metadata.packages_distributions()
    outside = set()
    for path in [*(ROOT / "hiresense").rglob("*.py"), ROOT / "tools/seed.py"]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) else []
            for top in {n.split(".")[0] for n in names} - sys.stdlib_module_names - {"hiresense"}:
                if not {re.sub(r"[-_.]+", "-", d).lower() for d in owners.get(top, [])} & listed:
                    outside.add(top)
    assert outside == {"sqlite_vec"}                      # a store that was only compared in Phase 4
    code = ("import sys; sys.modules['PIL'] = None; from pathlib import Path; from hiresense.pdf_text import extract; "
            "assert len(extract(Path('dataset/rag/pdf/R-001.pdf')).lines) > 20")
    subprocess.run([sys.executable, "-X", "utf8", "-c", code], cwd=ROOT, check=True)


def test_the_pages_types_are_the_apis():
    from tools.api_types import OUT, render
    assert OUT.read_text(encoding="utf-8") == render(), "run tools/api_types.py"
