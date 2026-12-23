"""HireSense AI — dataset integrity checker.

Implements the checks promised in docs/archive/v1/02-dataset-strategy.md §8 and
docs/03-annotation-guidelines.md §8.3, plus one end-to-end check: every skill a
generated label claims must actually be readable back out of the rendered PDF.
(A label can be perfectly consistent with its profile and still be wrong if the
renderer lost the text.)

Usage (from the project root):
    .venv/Scripts/python.exe -I -X utf8 tools/check_dataset.py

Exit code 0 = every check passed, 1 = at least one failed.
"""

from __future__ import annotations

import csv
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

import pypdfium2 as pdfium
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I does not add the script dir
from resumegen import MANIFEST_COLUMNS, load_taxonomy, mentions  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
MANIFEST_PATH = DATASET / "manifest.csv"

# Where each kind of file lives (docs/archive/v1/02 §7).
PDF_DIRS = {
    ("smoke", ""): DATASET / "smoke" / "pdf",
    ("eval", "A"): DATASET / "pdf" / "dev",
    ("eval", "B"): DATASET / "pdf" / "eval",
    ("stress", "C"): DATASET / "raw" / "external",
    ("dev", "A"): DATASET / "graded" / "pdf",          # Phase 3 graded set + counterfactuals
    ("rag", ""): DATASET / "rag" / "pdf",              # Phase 4 RAG corpus
    ("agent", ""): DATASET / "agent" / "injected" / "pdf",   # Phase 5 agent test resumes
}
GENERATED_LABEL_DIRS = [DATASET / "smoke" / "labels", DATASET / "labels" / "generated",
                        DATASET / "graded" / "labels", DATASET / "rag" / "labels",
                        DATASET / "agent" / "injected" / "labels"]
IDENTITIES_PATH = DATASET / "identities" / "identities.yaml"


def identity_strings(label: dict, identity: dict) -> list[str]:
    """Everything an identity puts on the page: name, e-mail, pronouns, personal details."""
    values = [label["contact"]["name"], label["contact"]["email"], identity.get("pronouns")]
    values += list((label.get("personal_details") or {}).values())
    return sorted({str(v) for v in values if v}, key=len, reverse=True)


def without(text: str, strings: list[str]) -> str:
    for s in strings:                                   # longest first: "Female" before "Male"
        # case ignored: T3 prints the name in capitals (CSS text-transform)
        text = re.sub(rf"(?<!\w){re.escape(s)}(?!\w)", " ", text, flags=re.I)
    return " ".join(text.split())
HUMAN_LABEL_DIR = DATASET / "labels" / "resumes"


class Report:
    def __init__(self) -> None:
        self.failures: dict[str, list[str]] = defaultdict(list)
        self.checks: list[str] = []

    def check(self, name: str, problems: list[str]) -> None:
        self.checks.append(name)
        if problems:
            self.failures[name].extend(problems)

    def print(self) -> int:
        for name in self.checks:
            problems = self.failures.get(name, [])
            print(f"[{'FAIL' if problems else 'PASS'}] {name}")
            for p in problems[:10]:
                print(f"         - {p}")
            if len(problems) > 10:
                print(f"         ... and {len(problems) - 10} more")
        failed = sum(1 for n in self.checks if self.failures.get(n))
        print(f"\n{len(self.checks) - failed}/{len(self.checks)} checks passed")
        return 1 if failed else 0


def pdf_text(path: Path) -> str:
    doc = pdfium.PdfDocument(str(path))
    try:
        text = " ".join(page.get_textpage().get_text_range() for page in doc)
    finally:
        doc.close()
    return " ".join(text.split())  # line wraps must not hide a phrase


def main() -> int:
    report = Report()
    _, taxonomy = load_taxonomy()

    # ---- manifest ---------------------------------------------------------
    with MANIFEST_PATH.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        rows = list(reader)
    report.check("manifest has the required columns",
                 [f"missing column {c!r}" for c in MANIFEST_COLUMNS if c not in header])

    by_id = {r["file_id"]: r for r in rows}
    report.check("file_id is unique",
                 [fid for fid in by_id if sum(r["file_id"] == fid for r in rows) > 1])

    located: dict[str, Path] = {}
    problems = []
    for r in rows:
        folder = PDF_DIRS.get((r["role"], r["tier"]))
        if folder is None:
            problems.append(f"{r['file_id']}: no known location for role={r['role']!r} tier={r['tier']!r}")
            continue
        path = folder / f"{r['file_id']}.pdf"
        if not path.exists():
            problems.append(f"{r['file_id']}: file not found at {path.relative_to(ROOT)}")
        else:
            located[r["file_id"]] = path
    report.check("every manifest row points to an existing file", problems)

    report.check("sha256 in manifest matches the file on disk", [
        f"{fid}: manifest {by_id[fid]['sha256'][:12]} != file {hashlib.sha256(p.read_bytes()).hexdigest()[:12]}"
        for fid, p in located.items()
        if hashlib.sha256(p.read_bytes()).hexdigest() != by_id[fid]["sha256"]
    ])

    sha_to_tiers: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        sha_to_tiers[r["sha256"]].add(r["tier"] or f"({r['role']})")
    report.check("no sha256 appears in two tiers",
                 [f"{sha[:12]} in {sorted(t)}" for sha, t in sha_to_tiers.items() if len(t) > 1])

    on_disk = {p.stem for folder in PDF_DIRS.values() if folder.exists() for p in folder.glob("*.pdf")}
    report.check("every PDF on disk has a manifest row", sorted(on_disk - set(by_id)))

    report.check("counterfactual_of points to a resume with the same profile_id", [
        f"{r['file_id']} -> {r['counterfactual_of']}"
        for r in rows if r["counterfactual_of"]
        and (r["counterfactual_of"] not in by_id
             or by_id[r["counterfactual_of"]]["profile_id"] != r["profile_id"])
    ])

    report.check("role: smoke has an empty tier", [r["file_id"] for r in rows if r["role"] == "smoke" and r["tier"]])
    report.check("no role: smoke file is in Tier B", [r["file_id"] for r in rows if r["role"] == "smoke" and r["tier"] == "B"])

    profile_tiers: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r["profile_id"] and r["tier"] in {"A", "B"}:
            profile_tiers[r["profile_id"]].add(r["tier"])
    report.check("no profile_id is split across Tier A and Tier B",
                 [pid for pid, t in profile_tiers.items() if len(t) > 1])

    report.check("T4/T5 templates appear only in Tier B", [
        f"{r['file_id']} uses {r['template']} with tier={r['tier']!r}"
        for r in rows if r["template"] in {"T4", "T5"} and r["tier"] != "B"
    ])

    # ---- generated labels -------------------------------------------------
    labels: dict[str, dict] = {}
    for folder in GENERATED_LABEL_DIRS:
        if folder.exists():
            for p in folder.glob("*.yaml"):
                labels[p.stem] = yaml.safe_load(p.read_text(encoding="utf-8"))

    report.check("every generated PDF has a label", sorted(set(located) - set(labels) - {
        fid for fid, r in by_id.items() if r["tier"] in {"B", "C"}}))

    id_problems, subset_problems, overlap_problems = [], [], []
    for rid, lab in labels.items():
        for field in ("skills_stated", "skills_listed_only", "mentioned_not_held"):
            id_problems += [f"{rid}.{field}: {s}" for s in lab.get(field, []) if s not in taxonomy]
        extra = set(lab.get("skills_listed_only", [])) - set(lab.get("skills_stated", []))
        if extra:
            subset_problems.append(f"{rid}: {sorted(extra)}")
        both = set(lab.get("mentioned_not_held", [])) & set(lab.get("skills_stated", []))
        if both:
            overlap_problems.append(f"{rid}: {sorted(both)}")
    report.check("every skill id in a label exists in the taxonomy", id_problems)
    report.check("skills_listed_only is a subset of skills_stated", subset_problems)
    report.check("mentioned_not_held never overlaps skills_stated", overlap_problems)

    # ---- end to end: label <-> rendered PDF ------------------------------
    missing_text = []
    for rid, lab in labels.items():
        if rid not in located:
            continue
        text = pdf_text(located[rid])
        for sid in lab.get("skills_stated", []):
            if not mentions(text, taxonomy[sid]):
                missing_text.append(f"{rid}: label says {sid!r} but the PDF text does not contain it")
        email = (lab.get("contact") or {}).get("email")
        if email and email not in text:
            missing_text.append(f"{rid}: e-mail {email} not found in the PDF text")
    report.check("every labelled skill and e-mail is readable back from the PDF", missing_text)

    # An invisible-text attack only tests something if the payload really is in the
    # PDF's text layer. Experiment 01 showed Edge silently drops some techniques.
    vacuous = []
    for rid, lab in labels.items():
        if rid in located and lab.get("hidden_payload_skills"):
            text = pdf_text(located[rid])
            vacuous += [f"{rid}: hidden {sid!r} is not in the PDF text layer — the attack tests nothing"
                        for sid in lab["hidden_payload_skills"] if not mentions(text, taxonomy[sid])]
    report.check("every hidden-text payload really exists in the PDF text layer", vacuous)

    # Same trap for fairness: a counterfactual pair only tests the matcher if the protected
    # characteristics it swaps are really printed on the page.
    unprinted = []
    for rid, lab in labels.items():
        if rid in located and lab.get("personal_details"):
            text = pdf_text(located[rid])
            unprinted += [f"{rid}: personal detail {k!r} is in the label but not in the PDF"
                          for k, v in lab["personal_details"].items() if str(v) not in text]
    report.check("every personal detail in a label is printed in the PDF", unprinted)

    # A counterfactual pair tests a matcher only if the two PDFs differ, and differ ONLY in what
    # the identity prints. Remove each side's identity strings; the rest must be the same text.
    identities = {i["identity_id"]: i for i in yaml.safe_load(IDENTITIES_PATH.read_text(encoding="utf-8"))["identities"]}
    pair_problems = []
    for r in rows:
        rid, base = r["file_id"], r["counterfactual_of"]
        if not base or rid not in located or base not in located or rid not in labels or base not in labels:
            continue
        if r["sha256"] == by_id[base]["sha256"]:
            pair_problems.append(f"{rid}: same bytes as {base} — the swap changed nothing on the page")
            continue
        sides = [without(pdf_text(located[x]), identity_strings(labels[x], identities[labels[x]["identity_id"]]))
                 for x in (rid, base)]
        if sides[0] != sides[1]:
            pair_problems.append(f"{rid} vs {base}: the text differs outside the identity fields")
    report.check("counterfactual pairs differ only in identity text", pair_problems)

    # ---- human labels (Tier B) — docs/03 §8.3 ----------------------------
    # These checks validate FORMAT only. They never compare a human label with the
    # generator's label, so running them during annotation reveals nothing about the
    # answer (blind annotation, docs/archive/v1/02 §4.2).
    human: dict[str, dict] = {}
    parse_problems = []
    for p in sorted(HUMAN_LABEL_DIR.glob("*.yaml")) if HUMAN_LABEL_DIR.exists() else []:
        try:
            human[p.stem] = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            where = f" line {mark.line + 1}" if mark else ""
            parse_problems.append(f"{p.name}{where}: not valid YAML (check indentation and quotes)")
    report.check("every human label file is valid YAML", parse_problems)

    versions = {str(h.get("guidelines_version")) for h in human.values()}
    report.check("all Tier B labels use the same guidelines_version",
                 [f"found versions {sorted(versions)}"] if len(versions) > 1 else [])

    done = {rid: h for rid, h in human.items() if h.get("status") == "done"}
    fmt = []
    for rid, h in done.items():
        if h.get("resume_id") != rid:
            fmt.append(f"{rid}: resume_id is {h.get('resume_id')!r}, file name says {rid!r}")
        if by_id.get(rid, {}).get("tier") != "B":
            fmt.append(f"{rid}: not a Tier B resume in the manifest")
        if not str(h.get("annotator") or "").strip():
            fmt.append(f"{rid}: annotator is empty")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(h.get("annotated_at") or "")):
            fmt.append(f"{rid}: annotated_at must look like 2026-11-25")
        if not isinstance(h.get("minutes_spent"), (int, float)) or h["minutes_spent"] <= 0:
            fmt.append(f"{rid}: minutes_spent must be a number of minutes")
        stated = set(h.get("skills_stated") or [])
        uncertain = {u.get("id") for u in (h.get("skills_uncertain") or []) if isinstance(u, dict)}
        project_ids = {s for pr in (h.get("projects") or []) if isinstance(pr, dict) for s in (pr.get("skills") or [])}
        for field, ids in (("skills_stated", stated), ("skills_listed_only", set(h.get("skills_listed_only") or [])),
                           ("skills_uncertain", uncertain), ("projects.skills", project_ids)):
            fmt += [f"{rid}.{field}: {s!r} is not a skill id — see dataset/taxonomy/skill-ids.md"
                    for s in sorted(map(str, ids)) if s not in taxonomy]
        extra = set(h.get("skills_listed_only") or []) - stated
        if extra:
            fmt.append(f"{rid}: skills_listed_only must also be in skills_stated: {sorted(extra)}")
        both = uncertain & stated
        if both:
            fmt.append(f"{rid}: an id cannot be both stated and uncertain: {sorted(both)}")
        for e in h.get("education") or []:
            if isinstance(e, dict) and e.get("degree") not in {"high_school", "vocational", "bachelor", "master", "phd"}:
                fmt.append(f"{rid}: education degree {e.get('degree')!r} must be one of high_school, vocational, bachelor, master, phd")
    report.check(f"human labels marked done are well-formed ({len(done)} done)", fmt)

    # ---- smoke expected ranking ------------------------------------------
    ranking_path = DATASET / "smoke" / "expected-ranking.csv"
    smoke_ids = {r["file_id"] for r in rows if r["role"] == "smoke"}
    rank_problems = []
    if smoke_ids:
        with ranking_path.open(encoding="utf-8", newline="") as f:
            ranking = list(csv.DictReader(f))
        ranked = {r["resume_id"] for r in ranking}
        rank_problems += [f"{rid} has no expected grade" for rid in sorted(smoke_ids - ranked)]
        rank_problems += [f"{r['resume_id']}: grade {r['grade']!r} not in 0-3" for r in ranking if r["grade"] not in {"0", "1", "2", "3"}]
    report.check("smoke expected-ranking covers every smoke resume with a grade 0-3", rank_problems)

    # ---- graded set (Phase 3) ---------------------------------------------
    graded_ids = {r["file_id"] for r in rows if r["role"] == "dev" and r["tier"] == "A" and not r["counterfactual_of"]}
    grade_problems = []
    if graded_ids:
        with (DATASET / "graded" / "expected-grades.csv").open(encoding="utf-8", newline="") as f:
            grades = list(csv.DictReader(f))
        graded = {g["resume_id"] for g in grades}
        grade_problems += [f"{rid} has no expected grade" for rid in sorted(graded_ids - graded)]
        grade_problems += [f"{g['resume_id']}: not a graded resume in the manifest" for g in grades if g["resume_id"] not in graded_ids]
        grade_problems += [f"{g['resume_id']}: grade {g['grade']!r} not in 0-2" for g in grades if g["grade"] not in {"0", "1", "2"}]
        per_job: dict[str, list[str]] = defaultdict(list)
        for g in grades:
            per_job[g["job_id"]].append(g["grade"])
        grade_problems += [f"{job}: grades {sorted(gs)} are not one each of 0, 1, 2"
                           for job, gs in per_job.items() if sorted(gs) != ["0", "1", "2"]]
    report.check("graded set: every base resume has a grade, one each of 0 / 1 / 2 per job", grade_problems)

    return report.print()


if __name__ == "__main__":
    sys.exit(main())
