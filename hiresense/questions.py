"""Step 4.2 — questions about the RAG corpus, with answers computed from the answer key.

    load_corpus()  ->  one `Facts` per resume (from profiles + labels + build.yaml)
    generate(...)  ->  questions, each with its answers, split into dev / test BY SKILL

A question lists:
  answers     the resumes that must be returned
  traps       resumes that mention the skill but do NOT hold it ("want to learn", invisible text).
              Returning one of them is the error this phase most wants to catch.
  near_miss   for "used at work" questions: resumes that only LIST the skill. Not an answer.

Skills, job titles and degree fields are each assigned to dev or test once, and a question goes to
the split its conditions belong to (a question mixing a dev and a test condition is dropped). Tuning
on dev therefore never sees a test skill's answers (docs/phase-4-plan.md §4.2).
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path

import yaml

from hiresense.taxonomy import find_skills, normalized_ids

ROOT = Path(__file__).resolve().parents[1]
RAG = ROOT / "dataset" / "rag"
SEED = "rag-questions"
MAX_ANSWERS = 5                     # main kinds: 1..5 answers (top-k must be able to hold them)


@dataclass(frozen=True)
class Facts:
    rid: str
    at_work: frozenset[str]          # named in a bullet of a job
    stated: frozenset[str]           # anywhere: skills list, bullets, degree, certificate
    learning: frozenset[str]         # "want to learn" (not held)
    hidden: frozenset[str]           # invisible text (not held)
    titles: frozenset[str]           # job titles without Senior / Junior
    degrees: frozenset[tuple[str, str]]   # (level, field)
    certs: frozenset[str]


def base_title(title: str) -> str:
    return title.removeprefix("Senior ").removeprefix("Junior ")


def load_corpus(rag: Path = RAG) -> list[Facts]:
    build = yaml.safe_load((rag / "build.yaml").read_text(encoding="utf-8"))
    out = []
    for e in build["resumes"]:
        p = yaml.safe_load((rag / "profiles" / f"{e['profile']}.yaml").read_text(encoding="utf-8"))
        lab = yaml.safe_load((rag / "labels" / f"{e['resume_id']}.yaml").read_text(encoding="utf-8"))
        out.append(Facts(
            rid=e["resume_id"],
            at_work=frozenset(s for j in p["experience"] for b in j["bullets"] for s in b["skills"]),
            stated=frozenset(lab["skills_stated"]),
            learning=frozenset(lab["mentioned_not_held"]),
            hidden=frozenset(lab["hidden_payload_skills"]),
            titles=frozenset(base_title(j["title"]) for j in p["experience"]),
            degrees=frozenset((d["degree"], d["field"]) for d in p["education"]),
            certs=frozenset(c["name"] for c in p.get("certifications", [])),
        ))
    return out


# ---------------------------------------------------------------------------
# Wording
# ---------------------------------------------------------------------------

TEMPLATES = {
    "used_at_work": ("Who has used {s} at work?", "Which candidates have hands-on work experience with {s}?",
                     "Find people who used {s} in a job.", "Who has applied {s} in their day-to-day work?"),
    "any_skill": ("Who knows {s}?", "Which candidates have {s} on their resume?", "Find candidates with {s} skills.",
                  "Is there anyone with {s} experience?"),
    "two_skills": ("Who knows both {a} and {b}?", "Find candidates with both {a} and {b} on their resume.",
                   "Which candidates have {a} as well as {b}?"),
    "title": ("Who has worked as {a_t}?", "Which candidates have held {a_t} role?"),
    "title_skill": ("Who has worked as {a_t} and knows {s}?", "Find {a_t_current} with {s} skills."),
    "degree": ("Who has a {d}?", "Which candidates hold a {d}?"),
    "certification": ("Who holds the {c} certification?", "Which candidates are {c} certified?"),
}
DEGREE_WORDS = {"bachelor": "bachelor's degree in {f}", "master": "master's degree in {f}",
                "vocational": "diploma in {f}", "phd": "doctorate in {f}"}

# Descriptions that never name the skill (checked: find_skills(description) is empty), so the
# question cannot be answered by matching the skill's name. Used for some single-skill questions.
DESCRIPTIONS = {
    "power_bi": "Microsoft's business intelligence dashboard tool",
    "tableau": "Salesforce's dashboard software",
    "kubernetes": "a container orchestration system",
    "terraform": "HashiCorp's infrastructure-as-code tool",
    "aws": "Amazon's cloud platform",
    "gcp": "Google's cloud platform",
    "azure": "Microsoft's cloud platform",
    "react": "Meta's front-end UI library",
    "angular": "Google's front-end web framework",
    "pytorch": "Meta's neural-network library",
    "tensorflow": "Google's neural-network library",
    "mongodb": "a document-oriented NoSQL database",
    "redis": "an in-memory key-value store",
    "kafka": "a distributed event-streaming platform",
    "airflow": "a scheduler for data pipeline workflows written as DAGs",
    "jenkins": "an open-source automation server for builds",
    "excel": "Microsoft's spreadsheet program",
    "google_sheets": "Google's online spreadsheet",
    "sap": "the German enterprise resource planning suite",
    "autocad": "Autodesk's drafting software",
    "photoshop": "Adobe's image editing software",
    "sql_server": "Microsoft's relational database server",
    "pandas": "the DataFrame library for data wrangling",
    "numpy": "the n-dimensional array library for numerical computing",
    "docker": "a tool for packaging applications into containers",
    "git": "distributed version control",
    "unit_testing": "automated tests for individual functions",
    "snowflake": "a cloud data warehouse company named after a winter crystal",
    "bigquery": "Google's serverless data warehouse",
    "matplotlib": "the classic plotting library for charts in notebooks",
    "opencv": "an open-source library for image processing pipelines",
    "elasticsearch": "a distributed full-text search engine",
    "nextjs": "Vercel's React-based framework",
    "typescript": "Microsoft's typed superset of the browser scripting language",
    "linux": "the open-source operating system that runs most servers",
    "mentoring": "coaching junior colleagues",
}


def checked_descriptions(taxonomy: dict[str, dict]) -> dict[str, str]:
    """Descriptions that name no taxonomy skill at all (some words, e.g. "React-based", would)."""
    return {s: d for s, d in DESCRIPTIONS.items() if s in taxonomy and not find_skills(d, taxonomy)}


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------

@dataclass
class Question:
    qid: str
    split: str
    kind: str
    wording: str                    # "name" | "description"
    text: str
    conditions: dict
    answers: list[str]
    traps: list[str] = field(default_factory=list)
    near_miss: list[str] = field(default_factory=list)


def assign_splits(keys: list[str], seed: str) -> dict[str, str]:
    """Half of the keys to dev, half to test, by a seeded shuffle of the sorted keys."""
    keys = sorted(set(keys))
    random.Random(seed).shuffle(keys)
    half = (len(keys) + 1) // 2
    return {k: ("dev" if i < half else "test") for i, k in enumerate(keys)}


QUOTAS = {  # per split
    "used_at_work": 25, "any_skill": 15, "two_skills": 25, "title_skill": 15, "title": 5, "degree": 10,
    "certification": 5, "none": 15, "trap_learning": 20, "trap_hidden": 10, "many": 5,
}


def generate(corpus: list[Facts], taxonomy: dict[str, dict], seed: str = SEED) -> list[Question]:
    norm = normalized_ids(taxonomy)
    skills = sorted({norm[s] for s in taxonomy} - {"js_abbrev", "c_lang", "r_lang"})
    titles = sorted({t for f in corpus for t in f.titles})
    degrees = sorted({d for f in corpus for d in f.degrees})
    certs = sorted({c for f in corpus for c in f.certs})
    split_of = assign_splits(skills, seed + "-skills")
    split_of |= assign_splits([f"title:{t}" for t in titles], seed + "-titles")
    split_of |= assign_splits([f"degree:{a}/{b}" for a, b in degrees], seed + "-degrees")
    descriptions = checked_descriptions(taxonomy)
    rng = random.Random(seed)

    def ids(pred) -> list[str]:
        return sorted(f.rid for f in corpus if pred(f))

    def name(s: str) -> str:
        return taxonomy[s]["canonical"]

    cands: dict[str, list[dict]] = {k: [] for k in QUOTAS}
    seen: set[str] = set()

    def add(kind, split, text_kw, conditions, answers, traps=(), near=(), skill_for_desc=None):
        key = json.dumps(conditions, sort_keys=True)          # one question per set of conditions
        if key in seen:
            return
        seen.add(key)
        cands[kind].append(dict(split=split, text_kw=text_kw, conditions=conditions, answers=answers,
                                traps=sorted(traps), near_miss=sorted(near), desc=skill_for_desc))

    for s in skills:
        holders = ids(lambda f: s in f.stated)
        work = ids(lambda f: s in f.at_work)
        learn = ids(lambda f: s in f.learning and s not in f.stated)
        hidden = ids(lambda f: s in f.hidden and s not in f.stated)
        sp = split_of[s]
        if 1 <= len(work) <= MAX_ANSWERS:
            add("used_at_work", sp, {"s": s}, {"skill": s, "at_work": True}, work,
                traps=set(learn) | set(hidden), near=set(holders) - set(work), skill_for_desc=s)
        if hidden and len(holders) <= MAX_ANSWERS:
            kind = "trap_hidden"
        elif learn and len(holders) <= MAX_ANSWERS:
            kind = "trap_learning"
        elif not holders:
            kind = "none"
        elif len(holders) <= MAX_ANSWERS:
            kind = "any_skill"
        else:
            kind = "many"
        add(kind, sp, {"s": s}, {"skill": s}, holders, traps=set(learn) | set(hidden), skill_for_desc=s)

    held = [s for s in skills if any(s in f.stated for f in corpus)]
    for a, b in combinations(held, 2):
        if split_of[a] != split_of[b]:
            continue
        both = ids(lambda f: a in f.stated and b in f.stated)
        if 1 <= len(both) <= MAX_ANSWERS:
            add("two_skills", split_of[a], {"a": a, "b": b}, {"skills": [a, b]}, both)
        elif not both:
            add("none", split_of[a], {"a": a, "b": b}, {"skills": [a, b]}, both)

    # Sharper traps: the trap resume's own job title + the skill it only wants (or hides). The trap
    # resume then matches every word of the question except that it does not hold the skill.
    # Added before the plain title + skill questions, so the same conditions become a trap question.
    for f in corpus:
        for s, kind in [(s, "trap_learning") for s in sorted(f.learning)] + \
                       [(s, "trap_hidden") for s in sorted(f.hidden)]:
            for t in sorted(f.titles):
                sp = split_of[f"title:{t}"]
                if s not in split_of or split_of[s] != sp:
                    continue
                both = ids(lambda g: t in g.titles and s in g.stated)
                if len(both) <= MAX_ANSWERS:
                    traps = ids(lambda g: t in g.titles and s not in g.stated and (s in g.learning or s in g.hidden))
                    add(kind, sp, {"t": t, "s": s}, {"title": t, "skill": s}, both, traps=traps)

    for t in titles:
        sp = split_of[f"title:{t}"]
        holders = ids(lambda f: t in f.titles)
        if 1 <= len(holders) <= MAX_ANSWERS:
            add("title", sp, {"t": t}, {"title": t}, holders)
        for s in held:
            if split_of[s] != sp:
                continue
            both = ids(lambda f: t in f.titles and s in f.stated)
            if 1 <= len(both) <= MAX_ANSWERS:
                add("title_skill", sp, {"t": t, "s": s}, {"title": t, "skill": s}, both)

    for level, fld in degrees:
        holders = ids(lambda f: (level, fld) in f.degrees)
        if 1 <= len(holders) <= MAX_ANSWERS:
            add("degree", split_of[f"degree:{level}/{fld}"], {"d": DEGREE_WORDS[level].format(f=fld)},
                {"degree": level, "field": fld}, holders)

    for c in certs:
        skill = norm[sorted(find_skills(c, taxonomy))[0]]
        holders = ids(lambda f: c in f.certs)
        if 1 <= len(holders) <= MAX_ANSWERS:
            add("certification", split_of[skill], {"c": c.split(": ")[-1]}, {"certification": c}, holders)

    questions: list[Question] = []
    for kind, quota in QUOTAS.items():
        for split in ("dev", "test"):
            pool = [c for c in cands[kind] if c["split"] == split]
            rng.shuffle(pool)
            for n, c in enumerate(pool[:quota], 1):
                kw_keys = set(c["text_kw"])
                tkind = ("two_skills" if "a" in kw_keys else "title_skill" if {"t", "s"} <= kw_keys
                         else kind if kind in TEMPLATES else "any_skill")
                template = rng.choice(TEMPLATES[tkind])
                kw = {k: (name(v) if k in {"s", "a", "b"} else v) for k, v in c["text_kw"].items()}
                if "t" in kw:
                    article = "an" if kw["t"][0] in "AEIOU" else "a"
                    kw |= {"a_t": f"{article} {kw['t']}", "a_t_current": f"a former or current {kw['t']}"}
                common = dict(split=split, kind=kind, conditions=c["conditions"], answers=c["answers"],
                              traps=c["traps"], near_miss=c["near_miss"])
                qid = f"{split}-{kind}-{n:02d}"
                questions.append(Question(qid=qid, wording="name", text=template.format(**kw), **common))
                # A twin worded without the skill's name: same answers, so the pair shows how much
                # a retriever leans on the exact name.
                skill = c["text_kw"].get("s")
                if skill in descriptions:
                    questions.append(Question(qid=qid + "-d", wording="description",
                                              text=template.format(**(kw | {"s": descriptions[skill]})), **common))
    return questions


def answers_for(conditions: dict, corpus: list[Facts]) -> list[str]:
    """Recompute a question's answers from its conditions alone (tests and audits use this)."""
    def ok(f: Facts) -> bool:
        if "skills" in conditions:
            return all(s in f.stated for s in conditions["skills"])
        if "certification" in conditions:
            return conditions["certification"] in f.certs
        if "degree" in conditions:
            return (conditions["degree"], conditions["field"]) in f.degrees
        good = True
        if "title" in conditions:
            good &= conditions["title"] in f.titles
        if "skill" in conditions:
            good &= conditions["skill"] in (f.at_work if conditions.get("at_work") else f.stated)
        return good
    return sorted(f.rid for f in corpus if ok(f))


def write_jsonl(questions: list[Question], path: Path) -> str:
    text = "".join(json.dumps(asdict(q), ensure_ascii=False, sort_keys=True) + "\n" for q in questions)
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path = RAG / "questions.jsonl") -> list[Question]:
    return [Question(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line]
