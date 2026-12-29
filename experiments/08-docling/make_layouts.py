"""Experiment 08 — 60 synthetic resumes in 10 layouts, with answer keys.

    .venv/Scripts/python.exe -I -X utf8 experiments/08-docling/make_layouts.py

The templates T1-T3 store their text in the order it is read. Real files often do not: they store a column
in pieces, dates at the end, or two columns row by row. Here every block is laid out by the browser, then
printed again at the same place but stored in another order.

48 resumes use career profiles of the Phase 4 corpus that no scorer of the reader has used (R-003, R-006, …);
12 are invented students with projects and no job. Of each layout, 2 resumes are for development ("dev")
and 4 are held out ("test").
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pypdfium2 as pdfium
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]

from tools.resumegen import (  # noqa: E402
    IDENTITIES_PATH,
    derive_label,
    display_name,
    email_for,
    load_taxonomy,
    load_yaml,
    month_label,
    normalize_pdf_timestamps,
    personal_details,
    validate_profile,
)

HERE = Path(__file__).resolve().parent
SIDE = ("personal", "skills", "education", "languages")
MAIN = ("summary", "experience", "projects", "certifications")
# name: (what it is, columns as (width, sections), how the file stores it, whose resumes)
LAYOUTS = {
    "A1": ("one column", [("100%", ("summary", "experience", "education", "skills", "certifications", "languages"))], "as read", "career"),
    "A2": ("one column, dates stored last", [("100%", ("summary", "experience", "education", "skills", "certifications", "languages"))], "dates last", "career"),
    "A3": ("one column, stored in pieces", [("100%", ("summary", "experience", "education", "skills", "certifications", "languages"))], "pieces", "career"),
    "B1": ("sidebar on the left", [("30%", SIDE), ("1fr", MAIN)], "as read", "career"),
    "B2": ("sidebar on the left, each column stored in pieces", [("30%", SIDE), ("1fr", MAIN)], "pieces", "career"),
    "B3": ("sidebar on the left, stored row by row", [("30%", SIDE), ("1fr", MAIN)], "rows", "career"),
    "B4": ("sidebar on the right, stored row by row", [("1fr", MAIN), ("32%", SIDE)], "rows", "career"),
    "C1": ("three columns below the jobs, stored row by row", [("1fr", ("skills",)), ("1fr", ("education",)), ("1fr", ("languages", "certifications"))], "rows", "career"),
    "C2": ("student, two equal columns, narrow gutter, in pieces", [("1fr", SIDE), ("1fr", MAIN)], "pieces", "student"),
    "D1": ("student, sidebar on the left, in pieces, transcript behind it", [("30%", SIDE), ("1fr", MAIN)], "pieces", "student"),
}
CSS = """@page{size:A4;margin:0} body{margin:0;font-family:"Segoe UI",Arial,sans-serif;font-size:9.3pt;line-height:1.32;color:#222}
#page{box-sizing:border-box;width:794px;padding:44px 48px} .cols{display:grid;margin-top:8px} .col>div,.full>div{margin-bottom:2px}
.name{font-size:19pt;font-weight:700} .h{font-size:10.5pt;font-weight:700;margin-top:9px;margin-bottom:4px!important}
.role{font-weight:700} .row{display:flex;justify-content:space-between} .b{padding-left:12px} .sub{color:#555}"""
FLATTEN = """(order) => {
  const all=[...document.querySelectorAll('[data-i]')].map(e=>{const r=e.getBoundingClientRect(),s=getComputedStyle(e);
    return {i:+e.dataset.i,t:e.textContent,x:r.left+parseFloat(s.paddingLeft),y:r.top,w:r.width-parseFloat(s.paddingLeft),
            css:`font-size:${s.fontSize};font-weight:${s.fontWeight};color:${s.color};line-height:${s.lineHeight}`}});
  const by=Object.fromEntries(all.map(a=>[a.i,a])), bottom=Math.max(...[...document.querySelectorAll('[data-i]')].map(e=>e.getBoundingClientRect().bottom));
  if(order==='rows') order=all.sort((a,b)=>Math.abs(a.y-b.y)>3?a.y-b.y:a.x-b.x).map(a=>a.i);
  document.body.innerHTML=order.map(i=>{const a=by[i],d=document.createElement('div');d.textContent=a.t;
    return `<div style="position:absolute;left:${a.x}px;top:${a.y}px;width:${a.w+1}px;${a.css}">${d.innerHTML}</div>`}).join('');
  return bottom}"""

UNIVERSITIES = ["Lakeside Example University", "Northern Example Institute of Technology", "Harbour Example University"]
SCHOOLS = ["Riverside Example High School", "Hilltop Example High School", "Green Valley Example High School"]
FIELDS = ["Computer Engineering", "Information Technology", "Software Engineering", "Computer Science"]
PROJECTS = [("Plant Watering Helper", "Backend Developer", "Wrote the FastAPI service that decides when to water ten plants.", ["fastapi"]),
            ("Bus Stop Finder", "Data Science", "Predicted the next bus from two months of trips with Pandas.", ["pandas"]),
            ("Recipe Box", "Full-Stack Developer", "Built the pages in React and kept the recipes in PostgreSQL.", ["react", "postgresql"]),
            ("Desk Booking", "Frontend Developer", "Drew the floor plan in React and tested it with thirty people.", ["react"]),
            ("Leaf Classifier", "Model Development", "Trained a small PyTorch model on photos of twelve kinds of leaves.", ["pytorch"]),
            ("Club Budget", "Backend Developer", "Kept the spending of a student club in MySQL and drew monthly reports.", ["mysql"]),
            ("Parking Counter", "Computer Vision Developer", "Counted free places on camera pictures with OpenCV.", ["opencv"])]
STUDENT_SKILLS = [("python", "Python"), ("git", "Git"), ("docker", "Docker"), ("javascript", "JavaScript"), ("java", "Java"), ("sql", "SQL")]
COURSES = ["COMPUTER PROGRAMMING", "PHYSICS LABORATORY", "ENGINEERING STATISTICS", "LINEAR ALGEBRA", "DATA STRUCTURES", "TECHNICAL ENGLISH",
           "DIGITAL CIRCUITS", "OPERATING SYSTEMS", "TEAM PROJECT", "NETWORK LABORATORY", "SOFTWARE DESIGN", "DATABASE SYSTEMS"]


def student(n: int, draw: random.Random) -> dict:
    start, projects = draw.choice([2022, 2023, 2024]), draw.sample(PROJECTS, 3)
    return {"profile_id": f"P-X{n:03d}", "location": "Bangkok, Thailand", "phone": f"080-900-{n:04d}",
            "summary": "A student who likes to take a small service from the first sketch to the page people use.",
            "skills": [{"id": i, "text": t} for i, t in draw.sample(STUDENT_SKILLS, 4)],
            "projects": [{"name": name, "role": role, "year": draw.choice([2025, 2026]), "text": text, "skills": ids} for name, role, text, ids in projects],
            "education": [{"degree": "bachelor", "degree_text": f"B.Eng. {(f := draw.choice(FIELDS))}", "field": f, "institution": draw.choice(UNIVERSITIES),
                           "end_year": None, "dates": f"{start} - Present"},
                          {"degree": "high_school", "degree_text": "", "field": None, "institution": draw.choice(SCHOOLS), "end_year": start,
                           "dates": f"{start - 6} - {start}"}],
            "languages": [{"language": "Thai", "level": "Native"}, {"language": "English", "level": "Good"}]}


def blocks(p: dict, who: dict) -> dict[str, list[tuple[str, list[str]]]]:
    """section -> [(style, texts)]; two texts stand at both ends of one row."""
    dash = lambda *x: " — ".join(str(v) for v in x if v)  # noqa: E731
    out = {"summary": [("", [p["summary"]])] + [("", [g["text"]]) for g in p.get("learning", [])],
           "skills": [("", [s["text"]]) for s in p["skills"]],
           "experience": [], "projects": [], "education": [],
           "certifications": [("", [dash(c["name"], c.get("year"))]) for c in p.get("certifications", [])],
           "languages": [("", [dash(x["language"], x.get("level"))]) for x in p.get("languages", [])],
           "personal": [("", [f"{k}: {v}"]) for k, v in personal_details(who)]}
    for j in p.get("experience", []):
        out["experience"] += [("role", [j["title"], f"{month_label(j['start'])} – {month_label(j['end'])}"]), ("sub", [j["employer"]])]
        out["experience"] += [("b", [b["text"]]) for b in j["bullets"]]
    for x in p.get("projects", []):
        out["projects"] += [("role", [x["name"]]), ("sub", [f"Role: {x['role']} | {x['year']}" if "role" in x else ""]), ("b", [x["text"]])]
    for e in p["education"]:
        lines = [e["degree_text"], e["institution"], str(e.get("dates") or e["end_year"])]
        out["education"] += [("role" if n == 0 else "", [t]) for n, t in enumerate(lines) if t]
    return {k: [(s, t) for s, t in v if any(t)] for k, v in out.items() if v}


HEADINGS = {"summary": "PROFILE", "personal": "PERSONAL DETAILS", "projects": "PROJECT EXPERIENCE"}


def compose(layout: str, p: dict, who: dict, draw: random.Random) -> tuple[str, object, list[dict]]:
    """The page, the order to store it in, and the lines in the order a person reads them."""
    _, columns, storage, _ = LAYOUTS[layout]
    content, truth, groups = blocks(p, who), [], []

    def add(section: str, style: str, texts: list[str], group: int) -> str:
        cells = []
        for t in texts:
            i = len(truth)
            truth.append({"section": section, "text": t})
            groups.append((group, len(cells) == 1))
            cells.append(f'<span class="{style.split()[0] if style else ""}" data-i="{i}" style="display:block">{t.replace("&", "&amp;")}</span>')
        return f'<div class="{"row " if len(cells) == 2 else ""}{style if style == "h" else ""}">{"".join(cells)}</div>'

    def column(sections, group: int) -> str:
        return "".join(add(s, "h", [HEADINGS.get(s, s.upper())], group) + "".join(add(s, a, t, group) for a, t in content[s]) for s in sections if s in content)

    html = add("header", "name", [display_name(who)], 0) + add("header", "", [f"{email_for(who)} · {p['phone']}"], 0)
    if layout.startswith("A") or layout == "C1":
        html += "".join(add("header", "", t, 0) for _, t in content.get("personal", []))
    if layout == "C1":
        html += column(("summary", "experience"), 0)
    gap = 14 if layout == "C2" else 26
    html = f'<div class="full">{html}</div><div class="cols" style="grid-template-columns:{" ".join(w for w, _ in columns)};column-gap:{gap}px">'
    html += "".join(f'<div class="col">{column(s, n)}</div>' for n, (_, s) in enumerate(columns, 1)) + "</div>"

    ids = list(range(len(truth)))
    if storage == "rows":
        order: object = "rows"
    elif storage == "dates last":
        order = [i for i in ids if not groups[i][1]] + [i for i in ids if groups[i][1]]
    elif storage == "pieces":
        order = []
        for g in sorted({g for g, _ in groups}):
            mine, pieces = [i for i in ids if groups[i][0] == g], []
            while mine:
                n = draw.randint(3, 9)
                pieces.append(mine[:n])
                mine = mine[n:]
            draw.shuffle(pieces)
            order += [i for piece in pieces for i in piece]
    else:
        order = ids
    return f'<meta charset="utf-8"><style>{CSS}</style><div id="page">{html}</div>', order, truth


def transcript(who: dict, p: dict, draw: random.Random) -> tuple[str, list[str], str]:
    sid = f"99{draw.randint(100000, 999999)}"
    born = dict(personal_details(who)).get("Date of Birth", "13 March 2004")
    rows = ["( Unofficial Transcript )", f"Name {display_name(who)} Student ID {sid}", f"Date of Birth {born} Date of Admission 2024",
            "Degree Bachelor of Engineering Date of Graduation N/A", f"Program {p['education'][0]['field']}", "COURSE TITLE CREDIT GRADE"]
    for c in COURSES:
        rows.append(f"0{draw.randint(1000000, 9999999)} {c} {draw.choice([1, 3])} {draw.choice(['A', 'B', 'B+', 'C', 'C+'])}")
    rows += ["9 0 6 4 T E A M - P R O J E C T 1 S", "GPS : 2.90 GPA : 2.90"]
    return f'<meta charset="utf-8"><style>{CSS}</style><div id="page">{"".join(f"<div>{r}</div>" for r in rows)}</div>', rows, sid


def main() -> int:
    version, taxonomy = load_taxonomy()
    identities = {i["identity_id"]: i for i in load_yaml(IDENTITIES_PATH)["identities"]}
    career, n_student, keys = iter(range(3, 151, 3)), 0, {}
    (HERE / "pdf").mkdir(exist_ok=True)
    with sync_playwright() as pw:
        page = pw.chromium.launch(channel="msedge", headless=True).new_page(viewport={"width": 794, "height": 1123})
        for layout, (_, _, _, whose) in LAYOUTS.items():
            for k in range(6):
                rid, draw = f"X-{layout}-{k + 1}", random.Random(f"{layout}-{k}")
                if whose == "student":
                    n_student += 1
                    profile, who = student(n_student, draw), identities[f"I-R{n_student:03d}"]
                else:
                    n = next(career)
                    profile, who = load_yaml(ROOT / f"dataset/rag/profiles/P-R{n:03d}.yaml"), identities[f"I-R{n:03d}"]
                    profile.pop("hidden_text", None)
                validate_profile(profile, taxonomy)
                html, order, truth = compose(layout, profile, who, draw)
                page.set_content(html)
                bottom, out = page.evaluate(FLATTEN, order), HERE / "pdf" / f"{rid}.pdf"
                if bottom > 1110:
                    raise SystemExit(f"{rid}: {bottom:.0f} px is more than one page")
                page.pdf(path=str(out), width="794px", height="1123px", print_background=True)
                key = derive_label(rid, profile, who, version) | {"layout": layout, "split": "dev" if k < 2 else "test", "lines": truth}
                key["private"] = [who["given_name"], who["family_name"], email_for(who), profile["phone"], *dict(personal_details(who)).values()][:5]
                if layout == "D1":
                    html, rows, sid = transcript(who, profile, draw)
                    page.set_content(html)
                    second = HERE / "pdf" / "second.pdf"
                    page.pdf(path=str(second), width="794px", height="1123px")
                    with pdfium.PdfDocument(out) as a, pdfium.PdfDocument(second) as b:
                        both = pdfium.PdfDocument.new()
                        both.import_pages(a)
                        both.import_pages(b)
                        both.save(HERE / "pdf" / "both.pdf")
                    second.unlink()
                    (HERE / "pdf" / "both.pdf").replace(out)
                    key["private"].append(sid)
                    key["lines"] += [{"section": "education" if r.startswith(("Degree", "Program")) else "transcript", "text": r} for r in rows]
                else:
                    normalize_pdf_timestamps(out)
                keys[rid] = key
    (HERE / "keys.json").write_text(json.dumps(keys, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(len(keys), "resumes,", sum(k["split"] == "test" for k in keys.values()), "held out")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
