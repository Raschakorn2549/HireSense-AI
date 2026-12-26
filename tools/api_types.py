"""Step 6.3 — writes web/src/api-types.ts from the API's own schema (OpenAPI), so the page and the
API cannot disagree. A test fails when the file is out of date.

    .venv/Scripts/python.exe -I -B -X utf8 tools/api_types.py

Small on purpose: it knows only what our schemas use, and stops at anything else. (The usual tool,
openapi-typescript, does not support the TypeScript version we have.)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hiresense.api.app import main as api  # noqa: E402

OUT = ROOT / "web" / "src" / "api-types.ts"
SKIP = {"HTTPValidationError", "ValidationError", "Body_upload_resume_resumes_post"}


def ts(s: dict) -> str:
    if "$ref" in s:
        return s["$ref"].rsplit("/", 1)[1]
    if "anyOf" in s:
        return " | ".join(dict.fromkeys(ts(x) for x in s["anyOf"]))
    if "enum" in s:
        return " | ".join(json.dumps(v) for v in s["enum"])
    if "const" in s:
        return json.dumps(s["const"])
    match s.get("type"):
        case "string": return "string"
        case "integer" | "number": return "number"
        case "boolean": return "boolean"
        case "null": return "null"
        case "array":
            inner = ts(s["items"])
            return f"({inner})[]" if " | " in inner else f"{inner}[]"
        case "object":
            extra = s.get("additionalProperties")
            return f"Record<string, {ts(extra) if isinstance(extra, dict) and extra else 'unknown'}>"
        case None if not set(s) - {"title", "description", "default"}: return "unknown"
    raise ValueError(f"tools/api_types.py does not know this schema: {s}")


def render() -> str:
    out = ["// Made by tools/api_types.py from the API's schema. Do not edit.\n"]
    for name, s in sorted(api().openapi()["components"]["schemas"].items()):
        if name in SKIP:
            continue
        need = set(s.get("required", []))
        asked = name.endswith("Request")              # in answers every field is always there
        rows = [f"  {k}{'' if k in need or not asked else '?'}: {ts(v)};" for k, v in s.get("properties", {}).items()]
        out.append(f"export type {name} = {{\n" + "\n".join(rows) + "\n};\n")
    return "\n".join(out)


if __name__ == "__main__":
    OUT.write_text(render(), encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
