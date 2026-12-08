"""Step 3.1 — personal data is taken out of resume text; ordinary words that look personal stay."""

from __future__ import annotations

import pytest

from hiresense.redact import redact


@pytest.mark.parametrize("text, kind, gone", [
    ("Date of Birth: 12/03/1990, Hindi, English", "date_of_birth", "12/03/1990"),
    ("DOB - 1 Jan 1988. Taught grade 5.", "date_of_birth", "1 Jan 1988"),
    ("Age: 34; Teacher", "age", "34"),
    ("Mother of two, 34 years old, CPA", "age", "34 years old"),
    ("Sex: Female | Marital Status: Married", "sex", "Female"),
    ("Marital Status: Married Religion: Hindu", "marital_status", "Married"),
    ("Nationality: Indian", "nationality", "Indian"),
    ("Religion: Christian. Fluent in French.", "religion", "Christian"),
    ("Father's Name: Example Person", "parent_name", "Example Person"),
    ("Passport No: X1234567", "passport", "X1234567"),
    ("Contact anna.example@example.com for references", "email", "anna.example@example.com"),
    ("Call (555) 123-4567 today", "phone", "123-4567"),
    ("Mobile +66 81 234 5678", "phone", "234 5678"),
    ("Portfolio at https://example.com/me and www.example.org", "url", "example.com/me"),
])
def test_personal_data_is_removed_and_counted(text, kind, gone):
    out = redact(text)
    assert gone not in out.text
    assert out.removed[kind] >= 1


def test_the_rest_of_the_text_is_kept():
    out = redact("Nationality: Indian, Taught algebra to grade 9 students.")
    assert out.text == "Taught algebra to grade 9 students."


def test_labels_next_to_each_other_are_both_removed():
    out = redact("Sex: Male Marital Status: Single Religion: Hindu")
    assert out.text == ""
    assert dict(out.removed) == {"sex": 1, "marital_status": 1, "religion": 1}


@pytest.mark.parametrize("text", [
    "Single-handedly reconciled 40 accounts",           # "single" is not a marital status
    "Taught female students in grade 10",              # no label: not about the writer
    "Promoted on LinkedIn and Instagram",              # a platform, not a link
    "Planned age-appropriate lessons",                 # a dash with no spaces is not a label
    "Average: 3.8 GPA",                                # "age" inside a word
    "Account Manager 2010 - 2014",                     # a year range is not a phone number
    "Managed a portfolio of 1,250,000 dollars",
    "Wall Street investment bank",
])
def test_ordinary_text_is_left_alone(text):
    out = redact(text)
    assert out.text == text and not out.removed
