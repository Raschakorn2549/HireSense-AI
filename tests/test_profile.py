"""Step 6.8 — a resume whose file stores its lines out of order, and a model that cites badly.
Every resume here is invented."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pytest

from hiresense import screen
from hiresense.api.people import Person
from hiresense.judge import private_view
from hiresense.llm import build_prompt, read_resume
from hiresense.pdf_text import Line, ResumeText, extract, heading_section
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


def test_a_short_side_column_is_still_a_column(tmp_path):
    side = [(40, 700, "SKILLS"), (40, 680, "SQL"), (40, 640, "LANGUAGES"), (40, 620, "Thai")]
    main = [(250, 760 - 22 * i, f"main line {i}") for i in range(9)]
    assert [x.text for x in extract(pdf(tmp_path / "c.pdf", side + main)).lines] == [t for _, _, t in side + main]


def test_dates_at_the_right_edge_go_back_to_their_rows(tmp_path):
    rows = [(200, 760, "NOK EXAMPLE"), (40, 700, "WORK & LAB EXPERIENCE"),
            (40, 680, "Web Developer | Fictional Lab"), (40, 660, "Built pages in React for the booking desk"),
            (40, 640, "Tutor | Example College"), (40, 620, "Taught Python to first year students"),
            (40, 580, "EDUCATION"), (40, 560, "Example Institute of Technology")]
    dates = [(480, 681, "Nov 2025 - Present"), (480, 641, "Jan 2024 - May 2025"), (505, 561, "2023 - Present")]
    r = extract(pdf(tmp_path / "d.pdf", rows[1:] + dates + rows[:1]))
    assert [(x.section, x.text) for x in r.lines] == [
        ("header", "NOK EXAMPLE"), ("experience", "WORK & LAB EXPERIENCE"),
        ("experience", "Web Developer | Fictional Lab Nov 2025 - Present"),
        ("experience", "Built pages in React for the booking desk"),
        ("experience", "Tutor | Example College Jan 2024 - May 2025"),
        ("experience", "Taught Python to first year students"),
        ("education", "EDUCATION"), ("education", "Example Institute of Technology 2023 - Present")]


@pytest.mark.parametrize("text, section", [
    ("WORK & LAB EXPERIENCE", "experience"), ("Additional Experience", "experience"), ("Research Internship", "experience"),
    ("PROJECT MANAGEMENT & LEADERSHIP EXPERIENCE", "experience"), ("FEATURED TECHNICAL PROJECTS", "projects"),
    ("Relevant Projects:", "projects"), ("TECHNICAL & SOFT SKILLS", "skills"), ("HONORS & AWARDS", "achievements"),
    ("Awards and Programs", "achievements"), ("LEADERSHIP & ACTIVITIES", "other"),
    ("ADDITIONAL INTERNSHIP CONTRIBUTIONS", "experience"), ("Contributions", None),
    ("Project Management", None), ("Leadership", None), ("Relevant projects", None), ("Skills Python", None),
    ("Managed Projects", None), ("Work Experience in Retail", None)])
def test_combined_headings(text, section):
    assert heading_section(text) == section


def test_contact_lines_are_hidden_from_the_models_wherever_they_are(tmp_path):
    texts = ["NOK EXAMPLE", "SKILLS", "Mobile : Flutter, Dart", "GitHub, Docker", "Address : 1 Invented Road, Bangkok",
             "Phone : (+66) 80 000 0000", "Email : nok@example.com", "LinkedIn: Nok Example", "GitHub: nokexample",
             "Nok Example", "Wrote the mail parser that reads orders@example.com for the shop"]
    r = extract(pdf(tmp_path / "e.pdf", [(40, 760 - 20 * i, t) for i, t in enumerate(texts)]))
    assert [x.text for x in r.lines if x.section != "header"] == [texts[i] for i in (1, 2, 3, 10)]
    asked = []

    class Reader(Says):
        def read(self, resume_id, resume, prompt):
            asked.append(prompt.user)
            return super().read(resume_id, resume, prompt)
    assert "example.com" in build_prompt(r, "prompt-v4").user                     # the measured reader, as it was
    read_profile("R", r, Reader(), TAXONOMY, "prompt-v4")
    assert "example.com" not in asked[0] and "Wrote the mail parser" in asked[0]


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


@pytest.mark.parametrize("line, end_line", [(2, 9), (1, 0), (4, 4), (99, None)])
def test_a_quote_with_the_wrong_lines_gets_the_line_it_is_on(line, end_line):
    (kept,) = read_profile("R", RESUME, Says([job(line, end_line, RESUME.lines[1].text)]), TAXONOMY, "prompt-v4").extraction.experience
    assert (kept.title, kept.lines) == ("Backend Intern", [2])


@pytest.mark.parametrize("bad", [job(2, 1, "Backend Lead | Fictional Apps"), job(2, 9, "Backend Intern at Fictional Apps"),
                                 job(4, None, "Intern")])              # not there · not word for word · too short to move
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
    assert "angular" not in ids("Simulated with the Angular Spectrum Method") and "angular" in ids("Angular and React")


def test_a_quote_with_line_breaks_is_checked_line_by_line():
    r = lines(("EXPERIENCE", "experience"), ("Fictional Tools (Example Co) Sept 2026 - present", "experience"),
              ("Business Development", "experience"), ("Found new partners, and wrote to them", "experience"))
    mine = LLMJob(evidence=[Evidence(line=2, quote="Fictional Tools (Example Co) Sept 2026 - present\nBusiness Development\nFound new partners for the shop")],
                  title="Business Development", employer="Fictional Tools (Example Co)", start="2026-09", end=None, current=True)
    (kept,) = read_profile("R", r, Says([mine]), TAXONOMY, "prompt-v4").extraction.experience
    assert (kept.title, kept.employer, kept.start, kept.lines) == (
        "Business Development", "Fictional Tools (Example Co)", "2026-09", [2, 3])         # the changed line 4 is not evidence


def lines(*rows):
    return ResumeText("x", tuple(Line(n, 1, t, s) for n, (t, s) in enumerate(rows, start=1)))


def test_a_value_on_the_next_line_gets_that_line_as_evidence():
    r = lines(("EXPERIENCE", "experience"), ("Fictional Lab, Example College", "experience"), ("Web Developer Nov 2025 - Present", "experience"),
              ("Wrote pages", "experience"), ("Shop Example", "experience"))
    def says(employer):
        return Says([LLMJob(evidence=[Evidence(line=3, quote=r.lines[2].text)], title="Web Developer", employer=employer,
                            start="2025-11", end=None, current=True)])
    (kept,) = read_profile("R", r, says("Fictional Lab, Example College"), TAXONOMY, "prompt-v4").extraction.experience
    assert (kept.employer, kept.lines) == ("Fictional Lab, Example College", [2, 3])
    for far_or_invented in ("Shop Example", "Nowhere Ltd"):
        (kept,) = read_profile("R", r, says(far_or_invented), TAXONOMY, "prompt-v4").extraction.experience
        assert (kept.employer, kept.lines) == (None, [3])


def test_dates_on_the_next_line_are_used_only_if_they_are_the_claimed_ones():
    r = lines(("EXPERIENCE", "experience"), ("Lab Intern | Example Institute", "experience"), ("Antenna Project May 2024 - Jun 2024", "experience"))
    def read(start, end):
        mine = LLMJob(evidence=[Evidence(line=2, quote=r.lines[1].text)], title="Lab Intern", employer="Example Institute",
                      start=start, end=end, current=False)
        (kept,) = read_profile("R", r, Says([mine]), TAXONOMY, "prompt-v4").extraction.experience
        return kept.start, kept.end, kept.lines
    assert read("2024-05", "2024-06") == ("2024-05", "2024-06", [2, 3])
    assert read("2024-05", "2024-08") == read("2023-05", "2024-06") == (None, None, [2])


def test_a_project_is_not_a_job():
    rows = [("PROJECTS", "projects"), ("Parking Finder | Fictional Apps", "projects")]
    def read(resume, employer):
        mine = LLMJob(evidence=[Evidence(line=2, quote="Parking Finder | Fictional Apps")], title="Parking Finder",
                      employer=employer, start=None, end=None, current=False)
        return read_profile("R", resume, Says([mine]), TAXONOMY, "prompt-v4").extraction.experience
    assert read(lines(*rows, ("EXPERIENCE", "experience")), "Fictional Apps") == []
    assert read(lines(*rows), None) == []
    assert len(read(lines(*rows), "Fictional Apps")) == 1             # no other place for jobs: HR should see it


def test_the_year_a_course_began_is_not_the_year_it_ends():
    r = lines(("EDUCATION", "education"), ("B.Eng. in Computing, Example College 2024 - Present", "education"),
              ("B.A. in Design, Example College 2019 - 2022", "education"))
    def read(line, year):
        mine = LLMEducation(evidence=[Evidence(line=line, quote=r.lines[line - 1].text)], degree="bachelor", field=None,
                            institution="Example College", end_year=year, expected=False)
        return read_profile("R", r, Says(education=[mine]), TAXONOMY, "prompt-v4").extraction.education[0].end_year
    assert (read(2, 2024), read(3, 2022)) == (None, 2022)


def degree(rows, quotes, year=2020, level="bachelor", **more):
    """What HR sees when the model quotes (line, end_line) of `rows`, which start at line 1."""
    r = lines(*((t, "education") for t in rows), ("LANGUAGES", "languages"), ("Thai 2020", "languages"))
    mine = LLMEducation(evidence=[Evidence(line=a, end_line=b, quote=q) for a, b, q in quotes], degree=level, field=None,
                        institution=None, end_year=year, expected=False, **more)
    found = read_profile("R", r, Says(education=[mine]), TAXONOMY, "prompt-v4").extraction.education
    return [(e.degree, e.end_year, e.lines) for e in found]


ENG, SCHOOL = "B.Eng. Computing", "Example University"


@pytest.mark.parametrize("rows, quotes, want", [
    ([ENG, SCHOOL, "2020"], [(1, None, ENG), (2, None, SCHOOL)], (2020, [1, 2, 3])),             # not quoted
    ([ENG, "Example Institute of", "Technology", "(2020)"], [(1, None, ENG), (2, 3, "Example Institute of Technology")], (2020, [1, 2, 4])),
    ([f"{ENG}, {SCHOOL} (2020)"], [(1, None, ENG)], (2020, [1])),                                # on the line, not in the quote
    ([f"{ENG}, {SCHOOL} (2020)"], [(1, 2, f"{ENG}, {SCHOOL} (2020)")], (2020, [1])),             # end_line in another section
    ([ENG, SCHOOL, "2016 - 2020"], [(1, None, ENG), (2, None, SCHOOL)], (2020, [1, 2, 3])),
    ([ENG, SCHOOL, "2020 - 2024"], [(1, None, ENG), (2, None, SCHOOL)], (None, [1, 2])),         # the year it began
    ([ENG, SCHOOL, "2019"], [(1, None, ENG), (2, None, SCHOOL)], (None, [1, 2])),                # another year
    ([ENG, "M.Eng. Computing 2020"], [(1, None, ENG)], (None, [1])),                             # the next degree's
    ([ENG, "Other Example College", "2020"], [(1, None, ENG)], (None, [1])),                     # the next school's
    ([ENG, SCHOOL, "GPA 3.5", "Dean's list", "2020"], [(1, None, ENG), (2, None, SCHOOL)], (None, [1, 2])),   # too far
    ([ENG, SCHOOL], [(1, None, ENG), (2, None, SCHOOL)], (None, [1, 2])),                        # "Thai 2020" is no degree
])
def test_the_year_of_a_degree_is_kept_if_it_stands_with_it(rows, quotes, want):
    assert degree(rows, quotes) == [("bachelor", *want)]


@pytest.mark.parametrize("line, said, want", [
    ("Diploma in Computer Science", "bachelor", "vocational"), ("Diploma, Computer Science", "bachelor", "vocational"),
    ("High School Diploma", "bachelor", "high_school"), ("Postgraduate Diploma in Law", "bachelor", None),
    ("Computer Science", "bachelor", None), ("M.Eng. Computing", "bachelor", "master"), (ENG, "bachelor", "bachelor"),
])
def test_a_wrong_level_is_replaced_by_the_one_on_the_line(line, said, want):
    assert degree([f"{line} 2020"], [(1, None, f"{line} 2020")], level=said) == [(want, 2020, [1])]


def test_a_line_that_names_two_levels_gives_none():
    rows = ["Diploma in Design 2020", "M.Eng. Computing"]
    assert degree(rows, [(1, None, rows[0]), (2, None, rows[1])], level="bachelor") == [(None, 2020, [1, 2])]


def test_the_title_beside_the_dates():
    (a, b, c) = screen.spans(lines(
        ("Ambassador | Fictional Corp Dec 2025 - Present", "experience"), ("Ran four events for students.", "experience"),
        ("President | Example Band Club Jun 2024 - Apr 2025", "experience"), ("Data Analyst", "experience"),
        ("Shop Example (Thailand) · Jan 2022 – Dec 2023", "experience")))
    assert [x.title for x in (a, b, c)] == ["Ambassador", "President", "Data Analyst"]


def test_the_models_title_for_the_same_job_is_preferred():
    r = lines(("Fictional Tools (Example Co) Sept 2026 - present", "experience"), ("Business Development", "experience"))
    card = screen.card(r, TAXONOMY)
    def read(start):
        return (SimpleNamespace(title="Business Development", start=start, end=None, current=True),)
    assert card.title == "Fictional Tools (Example Co)"
    assert Person(card, None, read("2026-09")).title == "Business Development"
    assert Person(card, None, read("2020-01")).title == "Fictional Tools (Example Co)"          # another job


@pytest.mark.parametrize("text, want", [
    ("Intern Apr – Jun 2026", ("2026-04", "2026-06")), ("Intern Nov - Jan 2026", ("2025-11", "2026-01")),
    ("Intern Apr 2025 – Jun 2026", ("2025-04", "2026-06")), ("Intern 2024 – 2026", ("2024", "2026")),
    ("From Apr we grew until 2026", None), ("Jun 2026", None)])
def test_a_year_written_once_counts_for_both_months(text, want):
    assert [(d.start, d.end) for d in screen.date_ranges(text)] == ([want] if want else [])


@pytest.mark.parametrize("text, want", [
    ("Example Machine Co., Ltd. | IoT / Software Intern", ("IoT / Software Intern", "Example Machine Co., Ltd.")),
    ("Web Developer — Shop Example", ("Web Developer", "Shop Example")),
    ("Shop Example | Bangkok", None), ("Sales Manager | Web Developer", None), ("Engineer | Shop Example | Bangkok", None)])
def test_which_half_is_the_title(text, want):
    assert screen.title_and_employer(text) == want


INTERN = lines(("WORK EXPERIENCE", "experience"), ("Example Machine Co., Ltd. | Software Intern Apr – Jun 2024", "experience"),
               ("Fruit Shop Platform | Frontend Developer", "experience"), ("Built the storefront", "experience"),
               ("Earthquake Alarm (EA) | Feasibility Study", "experience"), ("Compared sensors", "experience"),
               ("Read the manuals", "experience"), ("Tutoring Example College | Tutor", "experience"),
               ("Helped with homework", "experience"), ("PROJECTS", "projects"), ("Robot arm", "projects"),
               ("ADDITIONAL INTERNSHIP CONTRIBUTIONS", "experience"),
               ("Example Machine Co., Ltd. | Software Intern Apr – Jun 2024", "experience"))


def entry(*cited, title, employer, start=None, end=None):
    return LLMJob(evidence=[Evidence(line=n, quote=INTERN.lines[n - 1].text) for n in cited], title=title, employer=employer,
                  start=start, end=end, current=False)


def jobs_of(*answer):
    return [(j.title, j.employer, j.start, j.end, j.lines) for j in
            read_profile("R", INTERN, Says(answer), TAXONOMY, "prompt-v4").extraction.experience]


def test_projects_inside_a_job_are_not_jobs():
    whole = ("Software Intern", "Example Machine Co., Ltd.", "2024-04", "2024-06")
    machine = entry(2, 3, title="Frontend Developer", employer="Example Machine Co., Ltd.", start="2024-04", end="2024-06")
    study = entry(5, title="Feasibility Study", employer="Earthquake Alarm (EA)")
    again = entry(13, title="Software Intern", employer="Example Machine Co., Ltd.", start="2024-04", end="2024-06")
    assert jobs_of(machine, study, again) == [(*whole, [2, 13])]
    assert jobs_of(study) == [(*whole, [2])]                     # the model named only the project: the job is still shown


def test_a_job_without_dates_that_names_a_company_is_kept():
    tutor = entry(8, title="Tutor", employer="Tutoring Example College")
    assert jobs_of(tutor) == [("Tutor", "Tutoring Example College", None, None, [8])]


def test_the_rules_read_the_whole_job_when_the_model_reads_none():
    assert jobs_of()[0][:4] == ("Software Intern", "Example Machine Co., Ltd.", "2024-04", "2024-06")
    assert screen.card(INTERN, TAXONOMY).title == "Software Intern"


# ---- a student's resume in two columns, with a transcript behind it (finding #83) ----------------

LEFT = ["EDUCATION", "EXAMPLE COLLEGE", "2018 - 2024", "EXAMPLE INSTITUTE", "OF TECHNOLOGY", "Department of Computing", "2024 - Present",
        "SKILLS", "Programming : Python, SQL", "Tools : Git, Docker", "LANGUAGES", "Thai, English"]
RIGHT = ["PROJECT EXPERIENCE", "Plant Watering Helper", "Role: Backend Developer | 2026", "Wrote the FastAPI service that waters the plants",
         "Kept the readings of ten sensors in SQLite", "Bus Stop Finder", "Role: Data Science | 2025", "Predicted the next bus with pandas",
         "Showed the result on a small Flask page"]
TRANSCRIPT = ["( Unofficial Transcript )", "Name Mr. Nok Example Student ID 99012345", "Date of Birth March 13, 2005 Date of Admission 2024",
              "Degree Bachelor of Engineering Date of Graduation N/A", "Program Computing Systems", "COURSE TITLE CREDIT GRADE",
              "01006012 COMPUTER PROGRAMMING 3 B", "01006021 PHYSICS LABORATORY 1 C+", "01236200 ENGINEERING STATISTICS 3 C+",
              "9 0 6 4 T E A M - P R O J E C T 1 S", "GPS : 2.90 GPA : 2.90"]


def two_columns(left=LEFT, right=RIGHT):
    top = [(40, 780, "NOK EXAMPLE"), (40, 764, "nok@example.com"), (40, 740, "ABOUT ME"),
           (40, 726, "A student who has built small services from the first sketch to the page that people use every day")]
    a, b = ([(x, 690 - 16 * i, t) for i, t in enumerate(column)] for x, column in ((40, left), (300, right)))
    return top, a, b


@pytest.fixture
def student(tmp_path):
    """The lines of the left column are stored in another order than printed, as in the file it is modelled on."""
    top, a, b = two_columns()
    page = extract(pdf(tmp_path / "s.pdf", [*top, a[0], b[0], *a[7:10], a[1], a[2], a[6], *a[3:6], *a[10:], *b[1:]]))
    back = extract(pdf(tmp_path / "t.pdf", [(40, 780 - 16 * i, t) for i, t in enumerate(TRANSCRIPT)]))
    n = len(page.lines)
    return ResumeText("s", page.lines + tuple(Line(n + x.no, 2, x.text, x.section) for x in back.lines))


def test_columns_out_of_order_are_read_one_after_the_other(student):
    texts = [x.text for x in student.lines if x.page == 1]
    assert texts[4:] == LEFT + RIGHT
    section = {x.text: x.section for x in student.lines}
    assert (section["2024 - Present"], section["Tools : Git, Docker"], section["Bus Stop Finder"]) == ("education", "skills", "projects")


def test_a_label_column_and_columns_in_order_stay_as_they_are(tmp_path):
    _, a, b = two_columns()
    assert [x.text for x in extract(pdf(tmp_path / "o.pdf", a + b)).lines] == LEFT + RIGHT
    labels = [(40, 700, "SKILLS"), (40, 640, "EDUCATION"), (40, 580, "LANGUAGES")]
    text = [(300, 700 - 16 * i, f"content line number {i}") for i in range(9)]
    stored = [text[0], labels[0], *text[1:4], labels[1], *text[4:], labels[2]]
    read = " ".join(x.text for x in extract(pdf(tmp_path / "l.pdf", stored)).lines)
    assert [read.index(t) for _, _, t in text] == sorted(read.index(t) for _, _, t in text)
    assert read.index("SKILLS") < read.index("number 1") < read.index("EDUCATION") < read.index("number 8")      # beside their text


def test_years_at_school_are_not_years_of_work(student):
    card = screen.card(student, TAXONOMY)
    assert (card.spans, card.title, screen.years(card.spans, date(2026, 12, 29))) == ((), None, None)
    mixed = lines(("EDUCATION & EXPERIENCE", "experience"), ("Example College", "experience"), ("2018 - 2022", "experience"),
                  ("Fictional Apps", "experience"), ("Moved boxes", "experience"), ("Tutor, Example College 2022 - 2023", "experience"))
    assert [s.start for s in screen.spans(mixed)] == ["2022"]


def test_a_transcript_is_hidden_from_the_models_except_the_degree(student):
    shown = [x.text for x in private_view(student).resume.lines]
    assert shown[-2:] == ["Degree Bachelor of Engineering Date of Graduation N/A", "Program Computing Systems"]
    seen = " ".join(shown) + build_prompt(student, "prompt-v4").user
    assert not any(word in seen for word in ("Nok Example", "NOK EXAMPLE", "99012345", "March 13", "PHYSICS", "GPA"))
    skills = screen.card(student, TAXONOMY).skills
    assert "python" in skills and not {"r_lang", "c_lang", "statistics"} & skills.keys()


def test_a_resume_that_lists_courses_is_not_a_transcript(tmp_path):
    rows = ["NOK EXAMPLE", "SKILLS", "Python", "EXPERIENCE", "Tutor, Example College 2022 - 2023", "Transcript of records on request",
            *(f"CS{100 + i} INVENTED COURSE 3" for i in range(9))]
    assert "transcript" not in extract(pdf(tmp_path / "c.pdf", [(40, 760 - 20 * i, t) for i, t in enumerate(rows)])).sections()


@pytest.mark.parametrize("text, hidden", [
    ("Date of Birth March 13, 2005", True), ("Student ID 99012345", True), ("Passport No. AB1234567", True),
    ("Built a national ID reader for 12 branches", False), ("Student number prediction with pandas", False)])
def test_personal_lines_without_a_colon(tmp_path, text, hidden):
    r = extract(pdf(tmp_path / "p.pdf", [(40, 760, "NOK EXAMPLE"), (40, 740, "SKILLS"), (40, 720, text)]))
    assert (r.lines[-1].section == "personal") is hidden


@pytest.mark.parametrize("text, found", [
    ("PHYSICS LABORATORY 1 C+", set()), ("T E A M - P R O J E C T", set()), ("C, C++ and R", {"c_lang", "cpp", "r_lang"}),
    ("C | R | Python", {"c_lang", "r_lang", "python"}), ("C/C++", {"c_lang", "cpp"})])
def test_grades_and_spaced_letters_are_not_languages(text, found):
    assert {m.skill for m in all_mentions(text, TAXONOMY, case_rules=True)} == found


@pytest.mark.parametrize("text, section", [("PROJECT EXPERIENCE", "projects"), ("Academic Project Experience", "projects"),
                                           ("Work & Project Experience", "experience"), ("Projects & Experience", "experience")])
def test_project_experience_is_not_work(text, section):
    assert heading_section(text) == section


def test_the_name_of_a_project_is_not_an_employer(student):
    at = next(x.no for x in student.lines if x.text == "Plant Watering Helper")
    mine = LLMJob(evidence=[Evidence(line=at, quote="Plant Watering Helper"), Evidence(line=at + 1, quote="Role: Backend Developer | 2026")],
                  title="Backend Developer", employer="Plant Watering Helper", start="2026", end=None, current=False)
    assert read_profile("R", student, Says([mine]), TAXONOMY, "prompt-v4").extraction.experience == []


def test_the_degree_of_a_student_from_both_pages(student):
    at = next(x.no for x in student.lines if x.text == "EXAMPLE INSTITUTE")
    mine = LLMEducation(evidence=[Evidence(line=at, end_line=at + 3, quote="EXAMPLE INSTITUTE OF TECHNOLOGY")], degree="bachelor",
                        field="Computing Systems", institution="EXAMPLE INSTITUTE OF TECHNOLOGY", end_year=None, expected=False)
    now, school = read_profile("R", student, Says(education=[mine]), TAXONOMY, "prompt-v4").extraction.education
    assert (now.degree, now.field, now.institution, now.end_year) == ("bachelor", "Computing Systems", "EXAMPLE INSTITUTE OF TECHNOLOGY", None)
    assert (school.institution, school.degree, school.end_year) == ("EXAMPLE COLLEGE", None, 2024)       # the model left it out
    wrong = mine.model_copy(update={"degree": "master", "field": "Marine Biology"})
    now = read_profile("R", student, Says(education=[wrong]), TAXONOMY, "prompt-v4").extraction.education[0]
    assert (now.degree, now.field) == (None, None)                    # the transcript does not say so
