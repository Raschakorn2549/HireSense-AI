"""Step 6.8 — a resume whose file stores its lines out of order, and a model that cites badly.
Every resume here is invented."""

from __future__ import annotations

import pytest

from hiresense.llm import read_resume
from hiresense.pdf_text import Line, ResumeText, extract
from hiresense.profile import read_profile
from hiresense.schema import Evidence, LLMEducation, LLMJob, LLMStructure
from hiresense.taxonomy import all_mentions, load_taxonomy

TAXONOMY = load_taxonomy()[1]


def pdf(path, rows):
    """A one-page PDF that stores `rows` of (x, y, text) in the order given."""
    body = "".join(f"BT /F1 10 Tf {x} {y} Td ({t}) Tj ET\n" for x, y, t in rows).encode("latin-1")
    parts = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
             b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 600 800]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
             b"<</Length %d>>stream\n%sendstream" % (len(body), body),
             b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    out, at = b"%PDF-1.4\n", []
    for n, part in enumerate(parts, 1):
        at.append(len(out))
        out += b"%d 0 obj" % n + part + b"endobj\n"
    xref = len(out)
    out += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % a for a in at)
    path.write_bytes(out + b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % xref)
    return path


PAGE = [(250, 760, "NOK EXAMPLE"), (250, 740, "nok@example.com"), (40, 700, "SUMMARY"),
        (40, 680, "Builds small web services and the tests around them"), (40, 640, "EXPERIENCE"),
        (40, 620, "Backend Intern | Fictional Apps | 2025"), (40, 600, "Wrote a FastAPI service for bookings"),
        (40, 560, "EXTRACURRICULAR ACTIVITIES & ACHIEVEMENTS"), (40, 540, "Member of the robot club")]


def test_one_column_is_read_as_it_is_printed(tmp_path):
    late = [PAGE[i] for i in (2, 3, 4, 6, 5, 7, 8, 0, 1)]      # title after its description, name last
    r = extract(pdf(tmp_path / "a.pdf", late))
    assert [x.text for x in r.lines] == [t for _, _, t in PAGE]
    assert [x.section for x in r.lines[:2]] == ["header", "header"]        # so no model is shown them
    assert r.lines[-1].section == "achievements"


def test_columns_are_left_as_the_file_stores_them(tmp_path):
    left = [(40, 760 - 20 * i, f"left {i}") for i in range(6)]
    right = [(300, 760 - 20 * i, f"right {i}") for i in range(6)]
    texts = [x.text for x in extract(pdf(tmp_path / "b.pdf", left + right)).lines]
    # PDFium joins text on one row only when it is stored together; here each column stays whole.
    assert texts == [t for _, _, t in left + right]


RESUME = ResumeText("x", tuple(Line(n, 1, t, s) for n, (t, s) in enumerate([
    ("EXPERIENCE", "experience"), ("Backend Intern | Fictional Apps | 2025", "experience"),
    ("EDUCATION", "education"), ("Example Institute of Technology | Bangkok | 2022 - Current", "education"),
    ("B.Eng. in Computer Engineering | GPA : 3.10", "education")], start=1)))


class Says:
    name = "says"

    def __init__(self, experience=(), education=()):
        self.answer = LLMStructure(experience=list(experience), education=list(education))

    def read(self, resume_id, resume, prompt):
        return self.answer


def job(line, end_line, quote):
    return LLMJob(evidence=[Evidence(line=line, end_line=end_line, quote=quote)], title="Backend Intern",
                  employer="Fictional Apps", start="2025", end=None, current=False)


def test_a_quote_that_ends_before_it_starts_is_kept_if_the_words_are_there():
    reader = Says([job(2, 1, RESUME.lines[1].text)])
    assert read_resume("R", RESUME, reader, TAXONOMY, "prompt-v4").extraction.experience == []   # as measured
    (kept,) = read_profile("R", RESUME, reader, TAXONOMY, "prompt-v4").extraction.experience
    assert (kept.title, kept.employer, kept.start, kept.lines) == ("Backend Intern", "Fictional Apps", "2025", [2])
    assert reader.answer.experience[0].evidence[0].end_line == 1                                 # the cached answer is untouched


@pytest.mark.parametrize("bad", [job(2, 1, "Backend Lead | Fictional Apps"), job(1, 0, RESUME.lines[1].text), job(2, 9, RESUME.lines[1].text)])
def test_the_repair_does_not_let_a_wrong_quote_through(bad):
    assert read_profile("R", RESUME, Says([bad]), TAXONOMY, "prompt-v4").extraction.experience == []


def test_the_rules_fill_in_a_degree_the_model_lost():
    (e,) = read_profile("R", RESUME, Says(), TAXONOMY, "prompt-v4").extraction.education
    assert (e.degree, e.field, e.institution, e.end_year, e.lines) == (
        "bachelor", "Computer Engineering", "Example Institute of Technology", None, [4, 5])


def test_the_models_own_degree_is_not_replaced():
    mine = LLMEducation(evidence=[Evidence(line=5, quote="B.Eng. in Computer Engineering")], degree="bachelor",
                        field="Computer Engineering", institution=None, end_year=None, expected=False)
    (e,) = read_profile("R", RESUME, Says(education=[mine]), TAXONOMY, "prompt-v4").extraction.education
    assert e.institution is None and e.lines == [5]


def test_node_red_is_not_nodejs():
    def ids(text):
        return {m.skill for m in all_mentions(text, TAXONOMY)}
    assert "nodejs" not in ids("Dashboards in Node-RED") | ids("Node RED flows")
    assert "nodejs" in ids("Node.js and Node-RED") and "nodejs" in ids("Node, React")
