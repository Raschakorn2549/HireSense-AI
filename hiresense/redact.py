"""Step 3.1 — take personal data out of resume text before any matcher sees it.

Real resumes carry date of birth, nationality, marital status, sex and religion (findings #9),
and a matcher that reads the whole text can move with them (#10). Every Phase 3 method reads
the text this module returns, so none of them can use those fields.

Two kinds of removal:
  labelled fields   "Nationality: Indian", "Date of Birth - 12/03/1990" -> label and value go
  contact details   e-mail addresses, phone numbers, web links
Words that only look personal are kept: "single-handedly", "female students", "LinkedIn" (a
platform). Without a label there is no way to tell them apart from a fact about the person.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

# kind -> label pattern (case ignored)
LABELS = {
    "date_of_birth": r"date\s+of\s+birth|birth\s*date|d\.\s?o\.\s?b\.?|dob",
    "age": r"age",
    "sex": r"gender|sex",
    "marital_status": r"marital\s+status|civil\s+status",
    "nationality": r"nationality|citizenship",
    "religion": r"religion",
    "parent_name": r"(?:father|mother)'?s\s+name",
    "passport": r"passport\s+(?:no\.?|number)|passport",
}
_ANY_LABEL = "|".join(f"(?:{p})" for p in LABELS.values())
# a colon, or a dash with spaces round it: "age-appropriate lessons" is not a label
_SEP = r"(?:\s*:\s*|\s+[-–]\s+)"
_STOP = rf"(?=\s*(?:[,;|\n]|\.(?:\s|$)|$|\b(?:{_ANY_LABEL}){_SEP}))"
# the value runs to the next comma / semicolon / bar / line end / full stop / label, at most 40
# characters; if no stop is that close, only the first word goes (the label is still removed)
_FIELDS = [(kind, re.compile(rf"\b(?:{p}){_SEP}(?:[^\n;|,]{{0,40}}?{_STOP}|\S+)(?:\s*[,;|])?", re.I))
           for kind, p in LABELS.items()]
_CONTACT = [
    ("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("url", re.compile(r"\bhttps?://\S+|\bwww\.\S+|\b(?:linkedin|github)\.com/\S*", re.I)),
    # +66 81 234 5678 · (555) 123-4567 · 555.123.4567 — ten or more digits with separators;
    # never a year range such as "2010 - 2014"
    ("phone", re.compile(r"(?<![\w+])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])"
                         r"\d{3,4}[\s.-]\d{3,4}(?!\d)")),
]
_YEARS_OLD = re.compile(r"\b\d{2}\s+years?\s+old\b", re.I)


@dataclass
class Redacted:
    text: str
    removed: Counter = field(default_factory=Counter)    # kind -> how many removed


def redact(text: str) -> Redacted:
    removed: Counter = Counter()

    def cut(kind: str, rx: re.Pattern, source: str) -> str:
        found = len(rx.findall(source))
        if found:
            removed[kind] += found
        return rx.sub(" ", source)

    for kind, rx in _CONTACT:           # contact details first: a phone number has dashes
        text = cut(kind, rx, text)
    for kind, rx in _FIELDS:
        text = cut(kind, rx, text)
    text = cut("age", _YEARS_OLD, text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r" +([,.;])", r"\1", text).strip(" ,;|")
    return Redacted(text, removed)
