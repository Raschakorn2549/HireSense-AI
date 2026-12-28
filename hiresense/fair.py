"""Step 6.10 — a posting that says which sex or age it wants, for HR to look at before it is used.

    personal("เพศชาย อายุ 22-35 ปี")  ->  (Personal("sex", ...), Personal("age", ...))

By rules, on the posting only. It says what is written, not whether the law allows it, and it finds
the usual wordings only. HireSense never compares anyone by sex or age: it does not read them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

_TO = r"\s*(?:-|–|—|to|and|ถึง)\s*"
_TWO = rf"(\d{{2}})(?:{_TO}(\d{{2}}))?"
# "อายุงาน" is years of service, "อายุการใช้งาน" a product's.
_AGES = [re.compile(p, re.I) for p in (
    rf"อายุ(?!งาน|การ|ความ|สัญญา|บริษัท|ใบ)\s*(?:ตั้งแต่|ระหว่าง|ไม่เกิน|ไม่ต่ำกว่า|ไม่น้อยกว่า|มากกว่า|น้อยกว่า|อย่างน้อย|ประมาณ|[:：\s])*{_TWO}\s*(?:ปี)?\s*(?:ขึ้นไป|บริบูรณ์)?",
    rf"\bage[ds]?\b(?:\s*(?:limit|range|between|from|under|over|below|above|up to|not|no more than|at least|must be|is|of|[:：]))*\s*{_TWO}\b(?:\s*(?:years?|yrs?)(?:[\s-]+old)?)?",
    r"\b(\d{2})\s*(?:-|–|—|to)\s*(\d{2})\s*(?:years?|yrs?)[\s-]+old\b",
    r"\b(?:under|below|younger than|not over|no older than|up to|must be(?: at least| over| under)?|at least)\s+(\d{2})()\s*(?:years?|yrs?)[\s-]+(?:old|of age)\b",
)]
_UPPER = re.compile(r"ไม่เกิน|น้อยกว่า|\b(?:under|below|younger|not over|no more|no older|up to|limit)\b", re.I)
_GROWN = 20                                          # "18 or older" keeps minors out; it does not choose among adults

_SEX = re.compile(r"เพศ\s*[:：]?\s*(?:ชาย|หญิง)|(?:เฉพาะ|รับ(?:สมัคร)?)\s*(?:ผู้|เพศ)?(?:ชาย|หญิง)|\b(?:fe)?males?\b|\b(?:wo)?men only\b", re.I)
_BOTH = re.compile(r"ชาย.{0,12}หญิง|หญิง.{0,12}ชาย|\bmales?\b.{0,12}\bfemales?\b|\bfemales?\b.{0,12}\bmales?\b", re.I)
_OPEN_TO_ALL = re.compile(r"ไม่จำกัดเพศ|ทุกเพศ|ทหาร|\bmilitary\b|regardless|discriminat|\bequal\b|(?:all|any) genders?|welcome|encourage", re.I)


@dataclass(frozen=True)
class Personal:
    kind: Literal["sex", "age"]
    text: str                                        # the posting's own line


def _ages(line: str) -> list[re.Match]:
    return [m for rx in _AGES for m in rx.finditer(line)]


def without_ages(line: str) -> str:
    """The line with its ages blanked out: "อายุ 22-35 ปี" is not 22 years of experience."""
    for m in _ages(line):
        line = line[:m.start()] + " " * (m.end() - m.start()) + line[m.end():]
    return line


def personal(posting: str) -> tuple[Personal, ...]:
    out: dict[Personal, None] = {}
    for raw in posting.splitlines():
        line = raw.strip()
        if _SEX.search(line) and not _BOTH.search(line) and not _OPEN_TO_ALL.search(line):
            out[Personal("sex", line[:300])] = None
        for m in _ages(line):
            if m[2] or int(m[1]) > _GROWN or _UPPER.search(m[0]):
                out[Personal("age", line[:300])] = None
    return tuple(out)
