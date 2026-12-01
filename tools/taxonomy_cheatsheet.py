"""Write dataset/taxonomy/skill-ids.md — a readable lookup table for annotators.

The YAML taxonomy is the source of truth; this file is GENERATED from it so the two
never drift apart. Re-run after every taxonomy change:

    .venv/Scripts/python.exe -I -X utf8 tools/taxonomy_cheatsheet.py
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dataset" / "taxonomy" / "skills.v0.yaml"
OUT = ROOT / "dataset" / "taxonomy" / "skill-ids.md"

CATEGORY_TITLES = {
    "language": "ภาษาโปรแกรม", "framework": "Framework", "library": "Library",
    "database": "ฐานข้อมูล", "platform": "Platform / Cloud", "tool": "เครื่องมือ",
    "concept": "แนวคิด / ทักษะเชิงวิธีการ", "soft": "Soft skills",
}


def main() -> None:
    data = yaml.safe_load(SRC.read_text(encoding="utf-8"))
    by_cat: dict[str, list[dict]] = {}
    for s in data["skills"]:
        by_cat.setdefault(s["category"], []).append(s)

    lines = [
        f"# รายการ skill id (taxonomy {data['taxonomy_version']})",
        "",
        "> ⚙️ ไฟล์นี้สร้างอัตโนมัติจาก `skills.v0.yaml` — **อย่าแก้ไฟล์นี้โดยตรง**",
        "> ใช้ในรอบที่ 2 ของการ label: หาทักษะที่จดไว้ แล้วคัดลอก **id** ไปใส่ในไฟล์ label",
        "> กด `Ctrl+F` เพื่อค้นหา · คอลัมน์ \"เขียนแบบอื่นได้\" คือคำที่นับเป็นทักษะเดียวกัน",
        "> ⚠️ = นับเป็นทักษะเฉพาะเมื่อบริบทชัด (อยู่ในหัวข้อ Skills หรือติดกับคำทางเทคนิค) — ถ้าไม่แน่ใจใส่ `skills_uncertain`",
        "",
    ]
    for cat in CATEGORY_TITLES:
        entries = sorted(by_cat.get(cat, []), key=lambda e: e["canonical"].lower())
        if not entries:
            continue
        lines += [f"## {CATEGORY_TITLES[cat]}", "", "| id | ชื่อ | เขียนแบบอื่นได้ |", "|---|---|---|"]
        for e in entries:
            if e["id"] == "js_abbrev":
                continue  # same skill as javascript; "JS" is listed there instead
            forms = list(e.get("aliases", []))
            forms += [f"{a} ⚠️" for a in e.get("context_aliases", [])]
            if e["id"] == "javascript":
                forms.append("JS ⚠️")
            flag = " ⚠️" if e.get("match", {}).get("requires_context") else ""
            lines.append(f"| `{e['id']}` | {e['canonical']}{flag} | {', '.join(forms)} |")
        lines.append("")
    OUT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({sum(len(v) for v in by_cat.values())} skills)")


if __name__ == "__main__":
    main()
