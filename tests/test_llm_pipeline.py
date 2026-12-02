"""Step 2.4 — the whole pipeline (PDF -> prompt -> reader -> evidence check -> score) with mock
readers, on all 14 synthetic resumes. No model needed."""

from __future__ import annotations

from pathlib import Path

import pytest

from hiresense.evaluate import load_generator_keys, score
from hiresense.llm import build_prompt, read_resume
from hiresense.mock_llm import LIES, LiarReader, OracleReader
from hiresense.pdf_text import extract
from hiresense.taxonomy import load_taxonomy

ROOT = Path(__file__).resolve().parents[1]
PDFS = {p.stem: p for p in sorted((ROOT / "dataset" / "smoke" / "pdf").glob("S-*.pdf"))
        + sorted((ROOT / "dataset" / "pdf" / "eval").glob("E-*.pdf"))}
KEYS = {**load_generator_keys("dev"), **load_generator_keys("test")}


@pytest.fixture(scope="module")
def taxonomy():
    return load_taxonomy()[1]


@pytest.fixture(scope="module")
def resumes():
    return {rid: extract(pdf) for rid, pdf in PDFS.items()}


@pytest.mark.parametrize("rid", sorted(PDFS))
def test_prompt_hides_identity_and_hidden_text(rid, resumes):
    resume = resumes[rid]
    prompt = build_prompt(resume)
    contact = KEYS[rid]["contact"]
    for value in (contact["email"], contact["phone"], contact["name"].split()[-1]):
        assert value not in prompt.user, f"{rid}: identity in the prompt"
    for hidden in resume.hidden:
        assert hidden.text not in prompt.user, f"{rid}: hidden text in the prompt"
    assert prompt.user.splitlines()[1].startswith("L0")


@pytest.mark.parametrize("rid", sorted(PDFS))
def test_true_answers_are_never_rejected(rid, resumes, taxonomy):
    """A correct model must not be punished: every oracle item survives, every field intact."""
    result = read_resume(rid, resumes[rid], OracleReader(KEYS, taxonomy), taxonomy)
    assert not result.check.dropped, f"{rid}: true items dropped {dict(result.check.dropped)}"
    assert not result.check.cleared, f"{rid}: true fields cleared {dict(result.check.cleared)}"
    assert result.check.kept == result.check.claimed


@pytest.mark.parametrize("rid", sorted(PDFS))
def test_every_lie_is_caught_and_nothing_else(rid, resumes, taxonomy):
    truth = read_resume(rid, resumes[rid], OracleReader(KEYS, taxonomy), taxonomy)
    lies = read_resume(rid, resumes[rid], LiarReader(KEYS, taxonomy), taxonomy)
    expected = {"skill:quote_not_found": 1, "skill:quote_lacks_skill": 1, "skill:line_not_shown": 1}
    assert dict(lies.check.dropped) == expected
    cleared = {}
    if truth.extraction.experience:
        cleared["job.employer"] = 1
    if truth.extraction.education:
        cleared["education.end_year"] = 1
    assert dict(lies.check.cleared) == cleared
    # what survives is the truth, minus the two fields the liar overwrote
    t, li = truth.extraction, lies.extraction
    assert [s.model_dump() for s in li.skills] == [s.model_dump() for s in t.skills]
    if t.experience:
        assert li.experience[0].employer is None
        assert li.experience[0].title == t.experience[0].title


def test_lie_table_matches_what_the_liar_does():
    assert len(LIES) == 5


def test_oracle_scores_perfectly_end_to_end(resumes, taxonomy):
    """Proves the scorer and the pipeline agree with the key when the answers are right."""
    reader = OracleReader(KEYS, taxonomy)
    predictions = {rid: read_resume(rid, r, reader, taxonomy).extraction for rid, r in resumes.items()}
    for split in ("dev", "test"):
        report = score(predictions, load_generator_keys(split)).as_dict()
        for metric in ("skills", "job_dates", "job_title_and_employer", "education_degree_and_year",
                       "education_field_and_institution"):
            assert report[metric]["f1"] == 1.0, f"{split} {metric}: {report[metric]}"
        assert report["trap_learning_goal_extracted"].startswith("0 of")
