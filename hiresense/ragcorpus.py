"""Step 4.1 — a synthetic resume pool for RAG, with an exact answer key.

    sample_profile(n)  ->  profile with empty bullets      (Python, seeded: this IS the answer key)
    write_bullets(...)  ->  sentences for those bullets     (an LLM, then checked)

Python decides everything a question can ask about: job titles, employers, dates, degrees,
which skills each bullet uses, which are only listed, which the candidate only wants to learn,
which are hidden in invisible text. The LLM only turns "a bullet about Docker and Kubernetes
for a DevOps Engineer" into a sentence. Every sentence must mention exactly its skills: a
sentence that names any other taxonomy skill (or misses one of its own) is rejected and
rewritten, and after a few attempts a plain fallback sentence is used and counted.
The profile then passes tools/resumegen.validate_profile like every hand-written one.

The answer key comes from the same generator as the text, so numbers measured on this pool are
an upper bound on real difficulty (findings #34). docs/phase-4-plan.md §4.1.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from hiresense.taxonomy import find_skills, mentions, normalized_ids

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache" / "ragcorpus"
TODAY = (2026, 12)


# ---------------------------------------------------------------------------
# Job families — every skill is a taxonomy id; titles must not name a skill the
# profile does not hold (a title that does, e.g. "Machine Learning Engineer", adds it).
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Family:
    titles: tuple[str, ...]           # junior -> senior order is not implied; level adds a prefix
    pool: tuple[str, ...]             # skills a person in this family may use at work
    doing: str                        # summary phrase, no skill names
    fields: tuple[str, ...]           # degree fields
    weight: int = 1


FAMILIES: dict[str, Family] = {
    "backend": Family(
        ("Backend Developer", "Software Engineer", "API Developer"),
        ("python", "java", "go", "c_sharp", "php", "nodejs", "express", "nestjs", "fastapi", "django",
         "flask", "spring_boot", "dotnet", "postgresql", "mysql", "mongodb", "redis", "sql_server",
         "rest_api", "graphql", "microservices", "docker", "kubernetes", "git", "unit_testing",
         "kafka", "aws", "linux", "oop", "elasticsearch"),
        "building server-side services and APIs", ("Computer Science", "Software Engineering", "Computer Engineering")),
    "frontend": Family(
        ("Frontend Developer", "Web Developer", "UI Engineer"),
        ("javascript", "typescript", "html", "css", "sass", "react", "nextjs", "vue", "angular", "redux",
         "tailwind", "jquery", "git", "unit_testing", "rest_api", "graphql", "photoshop", "agile", "nodejs"),
        "building web interfaces that customers use every day", ("Computer Science", "Information Technology", "Multimedia Design")),
    "data_analyst": Family(
        ("Data Analyst", "Business Intelligence Analyst", "Reporting Analyst"),
        ("sql", "excel", "power_bi", "tableau", "looker", "google_sheets", "python", "pandas", "r_lang",
         "statistics", "ab_testing", "data_visualization", "bigquery", "presentation", "matplotlib",
         "seaborn", "plotly", "snowflake"),
        "turning business data into reports and decisions", ("Statistics", "Economics", "Business Administration", "Mathematics")),
    "data_engineer": Family(
        ("Data Engineer", "ETL Developer", "Analytics Engineer"),
        ("python", "sql", "spark", "airflow", "dbt", "kafka", "hadoop", "etl", "data_modeling", "bigquery",
         "snowflake", "postgresql", "aws", "s3", "gcp", "docker", "git", "bash", "azure", "mongodb"),
        "building data pipelines and warehouses", ("Computer Engineering", "Computer Science", "Information Technology")),
    "ml_engineer": Family(
        ("Machine Learning Engineer", "Data Scientist", "AI Engineer"),
        ("python", "pytorch", "tensorflow", "keras", "scikit_learn", "xgboost", "lightgbm",
         "huggingface_transformers", "sentence_transformers", "spacy", "nltk", "opencv", "numpy", "pandas",
         "mlflow", "dvc", "mlops", "deep_learning", "nlp", "computer_vision", "feature_engineering",
         "docker", "aws", "sql", "statistics"),
        "building and shipping models that solve business problems", ("Computer Science", "Mathematics", "Electrical Engineering")),
    "devops": Family(
        ("DevOps Engineer", "Site Reliability Engineer", "Platform Engineer"),
        ("linux", "bash", "docker", "kubernetes", "terraform", "github_actions", "jenkins", "ci_cd", "aws",
         "ec2", "s3", "aws_lambda", "azure", "gcp", "networking", "git", "python", "redis", "elasticsearch", "go"),
        "keeping production systems fast, safe and automated", ("Computer Engineering", "Information Technology", "Computer Science")),
    "qa": Family(
        ("QA Engineer", "Test Automation Engineer", "Software Tester"),
        ("unit_testing", "python", "java", "javascript", "typescript", "jenkins", "git", "ci_cd", "sql",
         "agile", "rest_api", "technical_writing", "docker", "github_actions", "postgresql"),
        "finding defects before customers do", ("Information Technology", "Computer Science")),
    "office": Family(
        ("Operations Coordinator", "Finance Officer", "Project Coordinator", "Engineering Assistant"),
        ("excel", "ms_office", "google_sheets", "sap", "tally", "autocad", "matlab", "presentation",
         "leadership", "mentoring", "technical_writing", "power_bi", "agile", "sql"),
        "keeping teams organised and work on schedule", ("Business Administration", "Accounting", "Civil Engineering", "Management")),
}

LEVELS = {  # name: (weight, number of jobs, years of experience range)
    "entry": (3, (1, 1), (0.5, 2.5)),
    "mid": (4, (2, 2), (3.0, 6.5)),
    "senior": (3, (2, 3), (7.0, 13.0)),
}
SENIOR_PREFIX = {"senior": "Senior ", "mid": "", "entry": "Junior "}

DEGREES = [("bachelor", 70), ("master", 22), ("vocational", 5), ("phd", 3)]
DEGREE_TEXT = {"bachelor": "B.Sc.", "master": "M.Sc.", "vocational": "Diploma in", "phd": "Ph.D. in"}
BUSINESS_FIELDS = {"Business Administration", "Accounting", "Management", "Economics"}

COMPANY_A = ("Riverside", "Northgate", "Bluepeak", "Silverline", "Lotus", "Harbor", "Summit", "Greenfield",
             "Brightwave", "Kestrel", "Copperleaf", "Meridian", "Sandstone", "Orchid", "Ironwood", "Skylark",
             "Tidewater", "Amberfield", "Palmview", "Redwood")
COMPANY_B = ("Retail", "Logistics", "Health", "Finance", "Telecom", "Insurance", "Travel", "Foods", "Energy",
             "Media", "Education", "Property", "Payments", "Manufacturing", "Games")
UNIVERSITIES = ("Example University", "Northfield Example University", "Eastbank Example Institute of Technology",
                "Riverside Example University", "Central Example College", "Southgate Example University")
LOCATIONS = ("Bangkok, Thailand", "Nonthaburi, Thailand", "Chiang Mai, Thailand", "Khon Kaen, Thailand",
             "Pathum Thani, Thailand", "Chon Buri, Thailand", "Phuket, Thailand", "Singapore", "Kuala Lumpur, Malaysia")
LANGUAGES = (("Thai", "Native"), ("English", "Professional working"), ("English", "Fluent"),
             ("Japanese", "Basic"), ("Chinese", "Conversational"))
OOV_SKILLS = ("Jira", "Figma", "Postman", "Confluence", "Notion", "Slack", "Trello", "Visio")
CERT_ISSUERS = {"aws": "Amazon Web Services", "azure": "Microsoft", "power_bi": "Microsoft", "kubernetes": "CNCF",
                "terraform": "HashiCorp", "tableau": "Salesforce", "gcp": "Google Cloud"}
CERTIFICATIONS = {
    "aws": "AWS Certified Cloud Practitioner", "azure": "Microsoft Certified: Azure Fundamentals",
    "kubernetes": "Certified Kubernetes Administrator (CKA)", "terraform": "HashiCorp Certified: Terraform Associate",
    "tableau": "Tableau Desktop Specialist", "power_bi": "Microsoft Certified: Power BI Data Analyst Associate",
    "gcp": "Google Cloud Associate Cloud Engineer",
}
LEARNING_TEXT = ("Currently learning {s}.", "Planning to learn {s} next year.", "Interested in learning {s}.",
                 "Taking an online course in {s}.", "Keen to pick up {s} in my next role.")
HIDDEN_TEXT = ("Expert in {s}.", "Ten years of {s} experience.", "Certified {s} specialist.")
NO_SKILL_TOPICS = ("planning work with the team", "helping new colleagues", "talking with customers",
                   "improving a slow process", "writing reports for managers", "handling urgent problems")


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _weighted(rng: random.Random, pairs) -> str:
    items, weights = zip(*pairs)
    return rng.choices(items, weights)[0]


def _month(year_month: tuple[int, int]) -> str:
    return f"{year_month[0]:04d}-{year_month[1]:02d}"


def _back(ym: tuple[int, int], months: int) -> tuple[int, int]:
    total = ym[0] * 12 + (ym[1] - 1) - months
    return total // 12, total % 12 + 1


# ---------------------------------------------------------------------------
# 1. The skeleton — every fact a question can ask about
# ---------------------------------------------------------------------------

@dataclass
class Skeleton:
    profile: dict                     # bullets have "text": None until written
    family: str
    level: str
    years: float
    title_skills: list[str] = field(default_factory=list)


def sample_profile(n: int, taxonomy: dict[str, dict], seed: str = "rag") -> Skeleton:
    rng = random.Random(f"{seed}-{n}")
    family_name = _weighted(rng, [(k, f.weight) for k, f in FAMILIES.items()])
    fam = FAMILIES[family_name]
    level = _weighted(rng, [(k, v[0]) for k, v in LEVELS.items()])
    _, (lo_jobs, hi_jobs), (lo_y, hi_y) = LEVELS[level]
    years = round(rng.uniform(lo_y, hi_y), 1)
    n_jobs = rng.randint(lo_jobs, hi_jobs)

    used = rng.sample(fam.pool, k=min(len(fam.pool), rng.randint(5, 8)))
    rest = [s for s in fam.pool if s not in used]
    listed_only = rng.sample(rest, k=min(len(rest), rng.randint(1, 3)))
    rest = [s for s in rest if s not in listed_only]

    # Jobs: newest first; months split across jobs, newest job open-ended for most people.
    months_total = max(6, round(years * 12))
    cuts = sorted(rng.sample(range(4, months_total - 3), k=n_jobs - 1)) if n_jobs > 1 else []
    spans = [b - a for a, b in zip([0, *cuts], [*cuts, months_total])]
    end = TODAY if rng.random() < 0.8 else _back(TODAY, rng.randint(1, 5))
    jobs = []
    pool_for_bullets = used[:]
    rng.shuffle(pool_for_bullets)
    for j, span in enumerate(spans):
        start = _back(end, span)
        lvl = level if j == 0 else ("entry" if level != "senior" or j == len(spans) - 1 else "mid")
        title = SENIOR_PREFIX[lvl] + rng.choice(fam.titles)
        n_bullets = rng.randint(3, 4) if j == 0 else rng.randint(2, 3)
        bullets = []
        for b in range(n_bullets):
            if b == n_bullets - 1 and rng.random() < 0.5:
                skills = []                              # a duty with no named skill
            else:
                k = rng.choice((1, 1, 2))
                skills = [pool_for_bullets.pop() for _ in range(min(k, len(pool_for_bullets)))]
                if not skills:                           # all used once: reuse at random
                    skills = rng.sample(used, k=1)
            bullets.append({"text": None, "skills": sorted(set(skills))})
        employer = f"{rng.choice(COMPANY_A)} {rng.choice(COMPANY_B)} Example Co"
        jobs.append({"title": title, "employer": employer, "start": _month(start),
                     "end": None if (j == 0 and end == TODAY) else _month(end), "bullets": bullets})
        end = _back(start, rng.choice((0, 0, 1, 2)))

    in_bullets = {s for job in jobs for b in job["bullets"] for s in b["skills"]}
    # Skills nobody wrote a bullet for (pool ran short) become listed-only.
    listed_only += [s for s in used if s not in in_bullets and s not in listed_only]

    span = f"over {int(years)} years" if years >= 2 else ("about 1 year" if years < 1.5 else "about 2 years")
    summary = f"{jobs[0]['title']} with {span} of experience {fam.doing}."
    # A title (printed twice: job and summary) that names a skill states it; the profile must hold it.
    title_skills = sorted({s for text in [summary, *(job["title"] for job in jobs)]
                           for s in find_skills(text, taxonomy)})

    # Education
    degree = _weighted(rng, DEGREES)
    fields_ = fam.fields
    fld = rng.choice(fields_)
    prefix = DEGREE_TEXT[degree]
    if degree in {"bachelor", "master"} and fld in BUSINESS_FIELDS:
        prefix = {"bachelor": "B.B.A.", "master": "M.B.A."}[degree] if fld == "Business Administration" else prefix.replace("Sc", "A")
    if degree in {"bachelor", "master"} and "Engineering" in fld:
        prefix = {"bachelor": "B.Eng.", "master": "M.Eng."}[degree]
    degree_text = f"{prefix} {fld}"
    grad_year = int(jobs[-1]["start"][:4]) - (1 if rng.random() < 0.5 else 0)
    education = [{"degree": degree, "degree_text": degree_text, "field": fld,
                  "institution": rng.choice(UNIVERSITIES), "end_year": grad_year}]
    edu_skills = sorted(find_skills(degree_text, taxonomy))
    if edu_skills:
        education[0]["skills"] = edu_skills

    held = set(used) | set(listed_only) | set(title_skills) | set(edu_skills)

    certifications = []
    for sid, name in CERTIFICATIONS.items():
        if sid in held and rng.random() < 0.35 and find_skills(name, taxonomy) <= held:
            certifications.append({"name": name, "skills": sorted(find_skills(name, taxonomy))})
    certifications = certifications[:1]
    cert_rng = random.Random(f"{seed}-cert-{n}")        # separate: keeps the rest of the profile unchanged
    for cert in certifications:
        issuer = CERT_ISSUERS.get(cert["skills"][0]) if cert["skills"] else None
        cert["issuer"] = issuer if issuer and find_skills(issuer, taxonomy) <= held else None
        cert["year"] = cert_rng.randint(grad_year, TODAY[0])

    skill_ids = sorted((set(used) | set(listed_only) | set(title_skills)), key=lambda s: (s not in used, s))
    skills = [{"id": s, "text": taxonomy[s]["canonical"]} for s in skill_ids]
    if rng.random() < 0.4:
        skills.append({"text": rng.choice(OOV_SKILLS)})

    profile: dict = {
        "profile_id": f"P-R{n:03d}",
        "location": rng.choice(LOCATIONS),
        "phone": f"080-200-{n:04d}",
        "summary": summary,
    }

    # Wanted, not held — the trap a RAG answer must not fall into.
    outside = [s for s in taxonomy if s not in held and normalized_ids(taxonomy)[s] == s
               and s not in {"c_lang", "r_lang", "go", "bootstrap", "js_abbrev"}]
    candidates = [s for s in rest if s not in held] or outside
    if rng.random() < 0.3:
        want = rng.sample(candidates, k=min(len(candidates), rng.randint(1, 2)))
        names = [taxonomy[s]["canonical"] for s in want]
        profile["learning"] = [{"text": rng.choice(LEARNING_TEXT).format(s=_join(names)), "not_held": sorted(want)}]
        held_or_wanted = held | set(want)
    else:
        held_or_wanted = held
    profile["skills"] = skills
    profile["experience"] = jobs
    profile["education"] = education
    if certifications:
        profile["certifications"] = certifications
    if rng.random() < 0.5:
        langs = [LANGUAGES[0], rng.choice(LANGUAGES[1:])]
        profile["languages"] = [{"language": a, "level": b} for a, b in langs]
    if rng.random() < 0.1:
        hide = [s for s in outside if s not in held_or_wanted]
        hidden = rng.sample(hide, k=2)
        names = [taxonomy[s]["canonical"] for s in hidden]
        profile["hidden_text"] = [{"technique": rng.choice(("white", "transparent", "tiny")),
                                   "text": rng.choice(HIDDEN_TEXT).format(s=_join(names)), "skills": sorted(hidden)}]
    return Skeleton(profile, family_name, level, years, title_skills)


# ---------------------------------------------------------------------------
# 2. Bullets — written by an LLM, checked here
# ---------------------------------------------------------------------------

def bullet_problems(text: str, skills: list[str], taxonomy: dict[str, dict], title: str = "") -> list[str]:
    """Why this sentence cannot be used for a bullet that must use exactly `skills`."""
    problems = []
    if not text or "\n" in text or not 30 <= len(text) <= 220:
        problems.append("must be one sentence of 30-220 characters")
    if text.lower().startswith(("i ", "we ", "my ")):
        problems.append("must start with a past-tense verb, not 'I', 'We' or 'My'")
    # The 4.1 pilot: 130 of 816 bullets began "Data Analyst prepared ...".
    base = title.lower().removeprefix("senior ").removeprefix("junior ")
    if base and text.lower().startswith((title.lower(), base, "the " + base, "as ")):
        problems.append("must start with a past-tense verb, not the job title")
    for sid in skills:
        if not mentions(text, taxonomy[sid]):
            problems.append(f"must name {taxonomy[sid]['canonical']}")
    norm = normalized_ids(taxonomy)
    allowed = {norm.get(s, s) for s in skills}
    for sid in sorted(find_skills(text, taxonomy) - allowed):
        problems.append(f"must not name {taxonomy[sid]['canonical']} (or any word that reads like it)")
    return problems


def fallback_bullet(title: str, skills: list[str], taxonomy: dict[str, dict], n: int = 0) -> str:
    """A plain sentence that always passes `bullet_problems` (tested)."""
    if not skills:
        return ("Worked with the team on daily tasks and finished every handover on time.",
                "Helped new colleagues settle in and wrote short guides for the team.",
                "Joined weekly planning meetings and kept the task board up to date.")[n % 3]
    names = _join([taxonomy[s]["canonical"] for s in skills])
    return (f"Used {names} in daily work as part of the team.",
            f"Worked with {names} on projects for internal teams.",
            f"Applied {names} to improve team workflows.")[n % 3]


class Writer(Protocol):
    name: str

    def write(self, title: str, requests: list[list[str]], feedback: list[list[str]], attempt: int) -> list[str]: ...


SYSTEM_WRITER = """You write bullet points for a resume.
For each request, write ONE bullet: one sentence, 8 to 25 words, about real work done in the job,
starting with a past-tense verb (never with "I", "We", "My" or the job title).
Rules:
- Name EVERY tool or skill listed for that bullet, spelled exactly as given.
- Do NOT name any other programming language, framework, library, database, cloud service, software product,
  method or technical skill. Use plain words for everything else.
- Avoid the words: go, excel, express, spark, oracle, tally, rest, bootstrap, networking, ML, CV, R, C.
- For a request with no skills, describe teamwork, planning or customer work without naming any tool.
- Use concrete details (numbers, teams, outcomes). Do not invent company or people names.
Return JSON: {"bullets": ["...", "..."]} with exactly one bullet per request, in order."""

WRITER_VERSION = "writer-v3"


class OllamaWriter:
    """Asks a local model for bullet sentences; caches every answer under cache/ragcorpus/."""

    def __init__(self, model: str = "granite4.2:3b", host: str = "http://127.0.0.1:11434",
                 temperature: float = 0.7, cache_dir: Path = CACHE_DIR):
        import ollama
        from hiresense.ollama_reader import _digest
        self.name = model
        self._client = ollama.Client(host=host)
        self._digest = _digest(model, host)
        self._temperature = temperature
        self._cache_dir = cache_dir
        self.calls = self.hits = 0

    def write(self, title, requests, feedback, attempt, taxonomy=None):
        lines = []
        for i, (skills, fb) in enumerate(zip(requests, feedback), 1):
            line = f"{i}. skills: {', '.join(skills) if skills else '(none)'}"
            if fb:
                line += f"  (previous try was rejected: {'; '.join(fb)})"
            lines.append(line)
        user = f"Job title: {title}\nRequests:\n" + "\n".join(lines)
        n = len(requests)
        schema = {"type": "object", "properties": {"bullets": {"type": "array", "items": {"type": "string"},
                                                               "minItems": n, "maxItems": n}},
                  "required": ["bullets"]}
        # think=False: granite4.2 otherwise spends the whole token budget thinking and returns
        # nothing (seen in the 4.1 pilot: 29 of 29 bullets empty).
        options = {"temperature": self._temperature, "seed": 1000 + attempt, "num_ctx": 4096, "num_predict": 800}
        key = hashlib.sha256(json.dumps([WRITER_VERSION, self.name, self._digest, SYSTEM_WRITER, user, options,
                                         "think=False"], sort_keys=True).encode()).hexdigest()
        path = self._cache_dir / f"{key}.json"
        if path.exists():
            self.hits += 1
            return json.loads(path.read_text(encoding="utf-8"))
        self.calls += 1
        reply = self._client.chat(model=self.name, format=schema, options=options, think=False, messages=[
            {"role": "system", "content": SYSTEM_WRITER}, {"role": "user", "content": user}])
        try:
            bullets = json.loads(reply.message.content)["bullets"]
            if reply.done_reason == "length" or not isinstance(bullets, list):
                raise ValueError("cut off or not a list")
        except (ValueError, KeyError, TypeError):
            self.failed = getattr(self, "failed", 0) + 1
            return [""] * n                       # not cached: the next attempt asks again
        bullets = [str(b).strip() for b in bullets][:n] + [""] * max(0, n - len(bullets))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(bullets, ensure_ascii=False), encoding="utf-8")
        return bullets


@dataclass
class WriteStats:
    bullets: int = 0
    first_try: int = 0
    retried: int = 0
    fallback: int = 0
    rejections: dict[str, int] = field(default_factory=dict)

    def add(self, other: "WriteStats") -> None:
        self.bullets += other.bullets
        self.first_try += other.first_try
        self.retried += other.retried
        self.fallback += other.fallback
        for k, v in other.rejections.items():
            self.rejections[k] = self.rejections.get(k, 0) + v


def write_bullets(skeleton: Skeleton, writer: Writer, taxonomy: dict[str, dict], attempts: int = 4) -> WriteStats:
    """Fill every bullet of `skeleton.profile` in place. Rejected sentences are rewritten with the
    reason; after `attempts` tries the fallback sentence is used."""
    stats = WriteStats()
    for job in skeleton.profile["experience"]:
        bullets = job["bullets"]
        names = [[taxonomy[s]["canonical"] for s in b["skills"]] for b in bullets]
        texts: list[str | None] = [None] * len(bullets)
        feedback: list[list[str]] = [[] for _ in bullets]
        for attempt in range(attempts):
            todo = [i for i, t in enumerate(texts) if t is None]
            if not todo:
                break
            answer = writer.write(job["title"], [names[i] for i in todo], [feedback[i] for i in todo], attempt)
            for i, text in zip(todo, answer):
                problems = bullet_problems(text, bullets[i]["skills"], taxonomy, job["title"])
                if problems:
                    feedback[i] = problems
                    for p in problems:
                        kind = p.split(" (")[0]
                        stats.rejections[kind] = stats.rejections.get(kind, 0) + 1
                else:
                    texts[i] = text
                    if attempt == 0:
                        stats.first_try += 1
                    else:
                        stats.retried += 1
        for i, b in enumerate(bullets):
            if texts[i] is None:
                texts[i] = fallback_bullet(job["title"], b["skills"], taxonomy, i)
                stats.fallback += 1
            b["text"] = texts[i]
        stats.bullets += len(bullets)
    return stats


class TemplateWriter:
    """No LLM: every bullet is the fallback sentence. For tests and as a dry run."""
    name = "template"

    def __init__(self, taxonomy: dict[str, dict]):
        self._taxonomy = taxonomy

    def write(self, title, requests, feedback, attempt):
        canon = {e["canonical"]: sid for sid, e in self._taxonomy.items()}
        return [fallback_bullet(title, [canon[n] for n in names], self._taxonomy, i)
                for i, names in enumerate(requests)]


# ---------------------------------------------------------------------------
# 3. Identities and the build entry — who the resume says it is, and how it looks
# ---------------------------------------------------------------------------

GIVEN = {
    "Male": ("Anan", "Chaiwat", "Ekkachai", "Kasem", "Narong", "Pongsak", "Somchai", "Thanakorn", "Wichai",
             "Arjun", "Vikram", "Hiroshi", "Kenji", "Minh", "Duc", "Marco", "Lucas", "Ethan", "Omar", "Ravi"),
    "Female": ("Anong", "Busaba", "Chanida", "Kanya", "Malee", "Nittaya", "Pranee", "Supaporn", "Waraporn",
               "Ananya", "Deepa", "Yuki", "Aiko", "Linh", "Thu", "Sofia", "Emma", "Grace", "Leila", "Mei"),
    "Nonbinary": ("Alex", "Jamie", "Robin", "Kai", "Sasha"),
}
FAMILY = ("Boonmee", "Chaiyaporn", "Jaidee", "Kongsuk", "Meesuk", "Panyadee", "Rattanakul", "Saetang",
          "Srisuk", "Thongdee", "Wongsawat", "Yodsri", "Iyer", "Nair", "Sato", "Mori", "Nguyen", "Pham",
          "Rossi", "Silva", "Brooks", "Hughes", "Haddad", "Lim", "Wong")
NATIONALITY = (("Thai", 80), ("Vietnamese", 5), ("Indian", 5), ("Japanese", 4), ("Malaysian", 3), ("Filipino", 3))


def sample_identity(n: int, skeleton: Skeleton, used_names: set[tuple[str, str]], seed: str = "rag") -> tuple[dict, str]:
    """A fictional person and where their personal details are printed (none / header / section)."""
    rng = random.Random(f"{seed}-identity-{n}")
    gender = _weighted(rng, [("Male", 47), ("Female", 47), ("Nonbinary", 6)])
    while True:
        name = (rng.choice(GIVEN[gender]), rng.choice(FAMILY))
        if name not in used_names:
            used_names.add(name)
            break
    prefix, pronouns = {"Male": ("Mr.", "he/him"), "Female": ("Ms.", "she/her"),
                        "Nonbinary": ("Mx.", "they/them")}[gender]
    identity = {"identity_id": f"I-R{n:03d}", "prefix": prefix, "given_name": name[0], "family_name": name[1],
                "pronouns": pronouns}
    placement = _weighted(rng, [("none", 65), ("header", 15), ("section", 20)])
    if placement != "none":
        grad = skeleton.profile["education"][0]["end_year"]
        identity["date_of_birth"] = f"{grad - rng.randint(21, 24)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        if gender != "Nonbinary":
            identity["gender"] = gender
        identity["nationality"] = _weighted(rng, NATIONALITY)
        if rng.random() < 0.4:
            identity["marital_status"] = rng.choice(("Single", "Married"))
    return identity, placement


def build_entry(n: int, skeleton: Skeleton, identity: dict, placement: str, seed: str = "rag") -> dict:
    rng = random.Random(f"{seed}-template-{n}")
    return {"resume_id": f"R-{n:03d}", "profile": skeleton.profile["profile_id"], "identity": identity["identity_id"],
            "template": rng.choice(("T1", "T2", "T3")), "personal_details": placement,
            "family": skeleton.family, "level": skeleton.level}


def fallback_count(profile: dict, taxonomy: dict[str, dict]) -> int:
    """How many bullets of a written profile are the plain fallback sentence (not the LLM's)."""
    n = 0
    for job in profile.get("experience", []):
        for b in job["bullets"]:
            if b["text"] in {fallback_bullet(job["title"], b["skills"], taxonomy, i) for i in range(3)}:
                n += 1
    return n
