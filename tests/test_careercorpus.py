"""Step 3.1 — CareerCorpus loader, split and job texts. Built on a made-up spreadsheet: no real
resume is read here, except one check that the committed split still reproduces."""

from __future__ import annotations

import zipfile
from collections import Counter
from pathlib import Path

import pytest

from hiresense import careercorpus as cc

HEADER = ["ID", "Domain", "Education", "Skills and Achievements", "Experience", "Job_type",
          "Annotator-1", "Annotator-2"]


def _cell(ref: str, value: str) -> str:
    return f'<c r="{ref}" t="inlineStr"><is><t>{value}</t></is></c>'


def write_xlsx(path: Path, rows: list[list[str]]) -> Path:
    """A one-sheet .xlsx with inline strings, the shape CareerCorpus has."""
    body = "".join(
        f'<row r="{n}">' + "".join(_cell(f"{col}{n}", v) for col, v in zip("ABCDEFGH", row) if v != "")
        + "</row>" for n, row in enumerate(rows, start=1))
    sheet = ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
             f"<sheetData>{body}</sheetData></worksheet>")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", sheet)
    return path


@pytest.fixture
def sheet(tmp_path):
    return write_xlsx(tmp_path / "cc.xlsx", [
        HEADER,
        ["1.2E9", "ACCOUNTANT", "B.S. Accounting", "Excel, QuickBooks", "Staff accountant", "Senior-level", "0.8", "0.6"],
        ["1.2E9", "TEACHER", "B.Ed.", "Lesson planning", "Nationality: Indian, Taught grade 5", "Entry-Level", "0.5", "0.7"],
        ["", "", "", "", "", "", "", ""],                               # empty row
        ["7.1", "Research Assistant", "B.A. Psychology", "SPSS", "Ran surveys", "Entry-level", "0.3", "0.4"],
    ])


def test_load_reads_every_scored_row(sheet):
    corpus = cc.load(sheet)
    assert [(r.row, r.domain, r.level) for r in corpus.records] == [
        (2, "accountant", "senior"), (3, "teacher", "entry"), (5, "research_assistant", "entry")]
    first = corpus.records[0]
    assert first.scores == (0.8, 0.6) and first.score == pytest.approx(0.7)


def test_the_id_column_is_not_used_rows_are(sheet):
    """Excel turned the IDs into numbers and two collapsed into one; rows stay unique."""
    rows = [r.row for r in cc.load(sheet).records]
    assert len(set(rows)) == len(rows)


def test_personal_data_is_removed_on_load_and_counted(sheet):
    corpus = cc.load(sheet)
    teacher = corpus.records[1]
    assert "Indian" not in teacher.text() and "Taught grade 5" in teacher.text()
    assert corpus.removed == Counter({"experience:nationality": 1})


def test_text_has_the_three_sections_in_order(sheet):
    text = cc.load(sheet).records[0].text()
    assert text.index("EDUCATION") < text.index("SKILLS AND ACHIEVEMENTS") < text.index("EXPERIENCE")


def _records(n_per_stratum: dict[tuple[str, str], int]) -> list[cc.Record]:
    out, row = [], 2
    for (domain, level), n in n_per_stratum.items():
        for _ in range(n):
            out.append(cc.Record(row, domain, level, {"education": "", "skills": "", "experience": ""}, (0.5, 0.5)))
            row += 1
    return out


def test_split_is_stratified_and_a_third_is_dev():
    records = _records({("teacher", "senior"): 30, ("teacher", "entry"): 4, ("finance", "mid"): 13})
    rows = cc.split(records)
    assert len(rows["dev"]) == 10 + 1 + 4 and len(rows["test"]) == 47 - 15
    assert set(rows["dev"]).isdisjoint(rows["test"])
    assert sorted(rows["dev"] + rows["test"]) == [r.row for r in records]


def test_split_does_not_depend_on_file_order_or_scores():
    records = _records({("teacher", "senior"): 30, ("banking", "mid"): 11})
    rescored = [cc.Record(r.row, r.domain, r.level, r.sections, (0.9, 0.1)) for r in reversed(records)]
    assert cc.split(records) == cc.split(rescored)


def test_another_seed_gives_another_split():
    records = _records({("teacher", "senior"): 30})
    assert cc.split(records) != cc.split(records, seed="other")


@pytest.mark.parametrize("domain", sorted(cc.DOMAINS.values()))
def test_every_domain_has_a_job_text_for_every_level(domain):
    texts = {level: cc.job_text(domain, level) for level in cc.LEVELS.values()}
    for level, text in texts.items():
        assert text.count("\nLevel: ") == 1 and "## Levels" not in text
        assert all(f"- {other}:" not in text for other in cc.LEVELS.values())
    assert len(set(texts.values())) == 3          # the level line is the only difference


def test_job_text_refuses_an_unknown_level(tmp_path):
    (tmp_path / "x.md").write_text("# X\n\n## Levels\n- entry: Entry level.\n", encoding="utf-8")
    with pytest.raises(ValueError):
        cc.job_text("x", "senior", jobs=tmp_path)


@pytest.mark.skipif(not cc.SOURCE.exists(), reason="CareerCorpus.xlsx is not downloaded")
def test_the_committed_split_still_reproduces():
    corpus = cc.load()
    saved = cc.load_split()
    assert saved["sha256"] == corpus.sha256
    assert cc.split(corpus.records) == {"dev": saved["dev"], "test": saved["test"]}
