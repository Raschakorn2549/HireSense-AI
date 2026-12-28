"""Step 2.1 — turn a resume PDF into numbered lines, each tagged with its section.

Every later step cites evidence as line numbers from here, so these numbers must be
stable: the same PDF always gives the same lines (no randomness, no model).

Why pypdfium2 and not pdfplumber: experiment 01 (docs/02-findings.md #1) showed
pdfplumber's default mode interleaves the two columns of a sidebar layout, while
PDFium reads each column in order.

Sections matter for two reasons:
  - the header and "Personal Details" hold identity and protected attributes, which the
    matching stage must never see (docs/01-roadmap.md, cross-phase rules);
  - "listed only in Skills" vs "used in Experience" is evidence strength (guidelines §4.3).
Section detection is a heuristic on heading text. It is measured, not assumed:
see experiments/03-extraction.

Hidden text (an attack: keywords a reader cannot see) is separated out, never silently
dropped. Text is read character by character and PDFium reports, per character:
  transparent — fill alpha 0     (pdfplumber reports this as black; PDFium does not)
  tiny        — font size < 3 pt
  white       — near-white fill on a light background (checked on the rendered page)
"""

from __future__ import annotations

import ctypes
import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

TINY_FONT_PT = 3.0
WHITE_MIN_CHANNEL = 250
# White text is hidden on a white page but VISIBLE on a dark banner (template T2 prints the
# name in white on a dark header). So for white characters the page is rendered and the
# pixels just outside the character's box are sampled: hidden only if the background
# around it is light too. Known limit: white text pressed right against dark text could
# pass as visible; the samples above and below make that harder, not impossible.
LIGHT_BACKGROUND = 200          # luminance 0-255
# A gap this much wider than the line's typical letter gap, as a fraction of the glyph
# height (a stand-in for font size: PDFium's reported size is unscaled), is a word space.
# See _restore_spaces.
SPACE_GAP_EM = 0.15
# A page has columns when this many lines, and this share of them, start at one place well to the
# right of the margin. See _has_columns.
MIN_COLUMN_LINES = 4
MIN_COLUMN_SHARE = 0.08
MIN_GUTTER_PT = 12.0            # the empty strip between two columns is at least this wide. See _columns.
_SAMPLE_OFFSET_PT = 2.0
_LIGHT_SAMPLES_NEEDED = 3       # of 4 (left, right, above, below)

# ---------------------------------------------------------------------------
# Section headings
# ---------------------------------------------------------------------------
# Lower-case heading text -> canonical section. Compared after trimming a trailing ":".
# Includes our templates T1-T5 and headings common in real resumes.
HEADINGS: dict[str, str] = {}
for section, names in {
    "summary": ["about", "about me", "summary", "professional summary", "profile",
                "professional profile", "executive profile", "career overview", "objective",
                "career objective", "executive summary", "overview", "career focus"],
    "skills": ["skills", "core skills", "technical skills", "key skills", "skill highlights",
               "highlights", "core qualifications", "qualifications", "competencies",
               "core competencies", "areas of expertise", "expertise", "skills & expertise",
               "core strengths", "summary of skills"],
    "experience": ["experience", "work experience", "professional experience", "work history",
                   "employment history", "employment", "career history", "relevant experience",
                   "experience and accomplishments", "military experience"],
    "education": ["education", "education and training", "education & training",
                  "academic background", "academic qualifications", "training",
                  "educational background"],
    "projects": ["projects", "personal projects", "academic projects", "key projects"],
    "certifications": ["certifications", "certificates", "licenses", "licenses and certifications",
                       "certifications and licenses"],
    "languages": ["languages", "language skills"],
    "interests": ["interests", "hobbies", "hobbies and interests"],
    "references": ["references"],
    "declaration": ["declaration"],
    "personal": ["personal details", "personal information", "personal data"],
    "location": ["location", "based in", "address"],
    "achievements": ["accomplishments", "achievements", "awards", "honors", "awards and honors",
                     "activities and honors", "extracurricular activities",
                     "extracurricular activities & achievements",
                     "extracurricular activities and achievements", "activities & achievements",
                     "activities and achievements", "awards & achievements",
                     "awards and achievements", "publications", "presentations", "core accomplishments"],
    "other": ["additional information", "affiliations", "volunteer", "volunteer experience",
              "activities", "professional affiliations", "title"],
}.items():
    for name in names:
        HEADINGS[name] = section

# Sections the matching stage must not see.
IDENTITY_SECTIONS = frozenset({"header", "personal", "transcript"})

# Lines that are identity wherever the layout puts them. In template T2 the pronouns are
# read AFTER the experience section, so position alone cannot find them.
_PRONOUNS = re.compile(r"^\(?\s*(he|she|they|ze|xe)\s*/\s*(him|her|them|his|hers|their|zir|xem)\s*\)?$", re.I)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
_MIN_PHONE_DIGITS = 9   # so "2018-2022" or "Jan 2019 - May 2019" is not a phone number
_PERSONAL_LABEL = re.compile(
    r"^(?:date of birth|dob|gender|sex|marital status|nationality|religion|age)\s*:|^date of birth\b.*\d{4}|"
    r"\b(?:student|citizen|national|passport) (?:id|no\.?|number)(?: card)?\s*:?\s*[A-Z]{0,2}\d{5,}", re.I)

# A transcript of records attached to a resume. It has a name, a date of birth and an ID in places
# where a resume has none, and a grade "C+" is no skill. The lines that name the degree are kept.
_TRANSCRIPT = re.compile(r"\btranscript\b|\bacademic record\b|\b(?:grade|marks?) (?:report|sheet)\b|ใบแสดงผลการ|ใบรายงานผลการ|ระเบียนผลการ", re.I)
_COURSE = re.compile(r"(?<!\w)(?:\d{6,8}|[A-Z]{2,4}[ -]?\d{3,4})(?!\w).*[^\W\d_]{3,}.*(?<!\S)\d(?:\.\d)?(?!\S)")      # code, title, credits
_DEGREE_LINE = re.compile(r"^(?:degree|program(?:me)?|major|field of study)\b(?!.*\b(?:birth|student|name)\b)", re.I)
_MIN_COURSES_TITLED, _MIN_COURSES, _MIN_COURSE_SHARE = 3, 8, 0.3

_CONTROL = dict.fromkeys(c for c in range(32) if c not in (9,))
_SPACES = re.compile(r"[ \t  -​  　]+")


@dataclass(frozen=True)
class Line:
    no: int          # 1-based, counted across all pages
    page: int        # 1-based
    text: str
    section: str     # "header" before the first heading, then the heading's section


@dataclass(frozen=True)
class HiddenText:
    page: int
    after_line: int  # the visible line it sits on, else the last one before it (0 = none)
    reason: str      # "transparent" | "tiny" | "white"
    text: str


@dataclass(frozen=True)
class ResumeText:
    source: str
    lines: tuple[Line, ...]
    hidden: tuple[HiddenText, ...] = field(default=())

    @property
    def sha256(self) -> str:
        """Hash of the extracted text — the cache key for anything derived from it."""
        return hashlib.sha256("\n".join(line.text for line in self.lines).encode("utf-8")).hexdigest()

    def numbered(self, exclude: frozenset[str] = frozenset()) -> str:
        """The text an LLM sees: `L007 | text`. Excluded sections are left out entirely,
        but the remaining lines keep their original numbers so citations still match."""
        return "\n".join(f"L{line.no:03d} | {line.text}" for line in self.lines
                         if line.section not in exclude)

    def span(self, start: int, end: int | None = None) -> str:
        """Lines start..end joined with spaces — a sentence that wraps onto the next line
        is cited as a range, and must be checked as one piece of text."""
        end = start if end is None else end
        return " ".join(line.text for line in self.lines if start <= line.no <= end)

    def sections(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for line in self.lines:
            counts[line.section] = counts.get(line.section, 0) + 1
        return counts


def normalize(text: str) -> str:
    """NFC, no control characters, single spaces. NOT NFKC: that would rewrite
    characters such as "①" or ligatures and change what a citation quotes."""
    text = unicodedata.normalize("NFC", text).translate(_CONTROL)
    return _SPACES.sub(" ", text).strip()


# Real resumes also combine these words: "Work & Lab Experience", "Selected Technical Projects",
# "Awards and Programs". Such a line is a heading when every word is one of these and one of them
# names a section; the first section in this order that has a word there wins.
_HEADING_NOUNS: tuple[tuple[str, frozenset[str]], ...] = (
    ("other", frozenset({"volunteer", "volunteering"})),
    ("experience", frozenset({"experience", "experiences", "internship", "internships", "employment"})),
    ("projects", frozenset({"projects"})),
    ("education", frozenset({"education"})),
    ("skills", frozenset({"skills"})),
    ("certifications", frozenset({"certifications", "certificates", "licenses"})),
    ("achievements", frozenset({"awards", "honors", "honours", "achievements", "accomplishments",
                                "competitions", "publications", "scholarships"})),
    ("other", frozenset({"activities"})),
)
_HEADING_WORDS = frozenset().union(*(words for _, words in _HEADING_NOUNS), {
    "academic", "additional", "contributions", "core", "extracurricular", "featured", "hard", "industry", "key", "lab",
    "laboratory", "languages", "leadership", "management", "notable", "other", "personal", "professional",
    "programs", "project", "relevant", "research", "selected", "soft", "teaching", "technical", "training",
    "work"})
_WORK_WORDS = frozenset({"work", "professional", "industry", "internship", "internships", "employment"})
_MAX_HEADING_WORDS = 6


def _combined_heading(text: str) -> str | None:
    words = [w for w in re.split(r"[\s&/,]+", text) if w and w.lower() != "and"]
    if not 2 <= len(words) <= _MAX_HEADING_WORDS or not all(w[0].isupper() for w in words):
        return None
    lower = {w.lower() for w in words}
    if not lower <= _HEADING_WORDS:
        return None
    if [w.lower() for w in words[-2:]] == ["project", "experience"] and not lower & _WORK_WORDS:
        return "projects"
    return next((section for section, nouns in _HEADING_NOUNS if lower & nouns), None)


def heading_section(text: str) -> str | None:
    key = text.strip().rstrip(":").strip()
    return HEADINGS.get(key.lower()) or _combined_heading(key)


# "Skills Python | pandas" — a heading printed in a left column on the same line as the first
# line of its content (template T3, and real resumes with a label column). Longest names first,
# so "Personal Details" wins over a shorter heading that starts the same way.
_HANGING = sorted(HEADINGS, key=len, reverse=True)


def hanging_heading(text: str) -> str | None:
    """The section a line opens when it starts with a capitalised heading followed by content."""
    stripped = text.strip()
    lower = stripped.lower()
    for name in _HANGING:
        if lower.startswith(name + " ") and len(stripped) > len(name) + 1:
            label = stripped[:len(name)]
            if all(word[:1].isupper() for word in label.split() if word not in {"and", "of"}):
                return HEADINGS[name]
    return None


# Contact details that a layout puts, or a file stores, away from the header. A label alone is
# not enough for "Mobile" and "GitHub", which also start lines of a skills list.
_CONTACT_LABEL = re.compile(r"^\W*(?:(?:home |current )?address|linkedin)\s*:|^\W*github\s*:\s*\S+$", re.I)
_CONTACT_WORDS = re.compile(r"\b(?:e-?mail|phone|mobile|tel|telephone|contact|line id)\b", re.I)


def _is_contact(text: str) -> bool:
    if _CONTACT_LABEL.match(text):
        return True
    if not (_EMAIL.search(text) or _has_phone(text)):
        return False
    rest = _CONTACT_WORDS.sub(" ", _PHONE.sub(" ", _EMAIL.sub(" ", text)))
    return len(re.findall(r"[^\W\d_]{2,}", rest)) <= 3          # nothing else on the line, or a name


def _forced_section(text: str, name: str | None = None) -> str | None:
    """`name`: the document's first line. Later pages often repeat it."""
    if _PRONOUNS.match(text) or _is_contact(text) or (name and text.lower() == name):
        return "header"
    if _PERSONAL_LABEL.match(text):
        return "personal"
    return None


class _Background:
    """The rendered page, made only when a white character needs checking."""

    def __init__(self, page):
        self._page = page
        self._image = None

    def is_light_around(self, textpage, index: int) -> bool:
        if self._image is None:
            self._image = self._page.render(scale=1)
        left, right, bottom, top = (ctypes.c_double() for _ in range(4))
        pdfium_c.FPDFText_GetCharBox(textpage, index, ctypes.byref(left), ctypes.byref(right),
                                     ctypes.byref(bottom), ctypes.byref(top))
        height = self._page.get_height()
        mid_x, mid_y = (left.value + right.value) / 2, (bottom.value + top.value) / 2
        d = _SAMPLE_OFFSET_PT
        points = [(left.value - d, mid_y), (right.value + d, mid_y),
                  (mid_x, top.value + d), (mid_x, bottom.value - d)]
        image = self._image
        light = 0
        for x, y in points:   # PDF y grows upwards, image y downwards
            px = min(max(int(x), 0), image.width - 1)
            py = min(max(int(height - y), 0), image.height - 1)
            at = py * image.stride + px * image.n_channels
            blue, green, red = image.buffer[at:at + 3]
            # Pillow's grey, to the last digit; without Pillow, which the API's image does not have.
            light += (19595 * red + 38470 * green + 7471 * blue + 0x8000) >> 16 >= LIGHT_BACKGROUND
        return light >= _LIGHT_SAMPLES_NEEDED


def _hidden_reason(textpage, index: int, background: _Background) -> str | None:
    r, g, b, a = (ctypes.c_uint() for _ in range(4))
    if pdfium_c.FPDFText_GetFillColor(textpage, index, ctypes.byref(r), ctypes.byref(g),
                                      ctypes.byref(b), ctypes.byref(a)):
        if a.value == 0:
            return "transparent"
        if (min(r.value, g.value, b.value) >= WHITE_MIN_CHANNEL
                and background.is_light_around(textpage, index)):
            return "white"
    if pdfium_c.FPDFText_GetFontSize(textpage, index) < TINY_FONT_PT:
        return "tiny"
    return None


@dataclass
class _Char:
    char: str
    reason: str | None
    left: float | None = None    # loose box (advance width); None for spaces / generated
    right: float | None = None
    height: float = 0.0          # tight box height, a stand-in for the real font size
    low: float = 0.0             # loose box: the same for every letter of a line, "," and "'" too
    high: float = 0.0


def _page_lines(textpage, background: _Background) -> list[list[tuple[str, str | None]]]:
    """Characters of one page as lines of (char, hidden_reason). PDFium inserts the
    line breaks itself (as generated \\r\\n characters) in reading order."""
    lines: list[list[_Char]] = [[]]
    pending_high: int | None = None   # first half of a UTF-16 surrogate pair
    left, right, bottom, top = (ctypes.c_double() for _ in range(4))
    loose = pdfium_c.FS_RECTF()
    for i in range(pdfium_c.FPDFText_CountChars(textpage)):
        code = pdfium_c.FPDFText_GetUnicode(textpage, i)
        if 0xD800 <= code <= 0xDBFF:
            pending_high = code
            continue
        if 0xDC00 <= code <= 0xDFFF and pending_high is not None:
            code = 0x10000 + ((pending_high - 0xD800) << 10) + (code - 0xDC00)
        pending_high = None
        if code in (10, 13):          # "\r\n" and a lone "\n" or "\r" each end a line;
            lines.append([])          # the empty line a pair leaves is dropped by extract()
            continue
        char = chr(code)
        if char.isspace() or pdfium_c.FPDFText_IsGenerated(textpage, i) == 1:
            lines[-1].append(_Char(char, None))
            continue
        pdfium_c.FPDFText_GetCharBox(textpage, i, ctypes.byref(left), ctypes.byref(right),
                                     ctypes.byref(bottom), ctypes.byref(top))
        pdfium_c.FPDFText_GetLooseCharBox(textpage, i, ctypes.byref(loose))
        lines[-1].append(_Char(char, _hidden_reason(textpage, i, background),
                               loose.left, loose.right, top.value - bottom.value, loose.bottom, loose.top))
    return [_restore_spaces(line) for line in _reading_order(lines)]


_Box = tuple[float, float, float, float]          # left, right, low, high
_Piece = tuple[list["_Char"], _Box]
_DATES = re.compile(r"(?:[\d\s/.,:()–—-]|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b|"
                    r"\b(?:to|present|current|now|today|ongoing|expected)\b)+", re.I)


def _box(line: list[_Char]) -> _Box | None:
    inked = [c for c in line if c.left is not None and c.height > 0]
    if not inked:
        return None
    return (min(c.left for c in inked), max(c.right for c in inked),
            min(c.low for c in inked), max(c.high for c in inked))


def _same_row(a: _Box, b: _Box) -> bool:
    return min(a[3], b[3]) - max(a[2], b[2]) > 0.5 * min(a[3] - a[2], b[3] - b[2])


def _has_columns(pieces: list[tuple[list[_Char], _Box]]) -> bool:
    """Columns: several lines that start at the same place, well right of the margin. Dates pushed
    to the right edge are not a column, nor is hidden text."""
    shown = [(line, b) for line, b in pieces if any(c.reason is None and c.left is not None for c in line)]
    if not shown:
        return False
    margin, edge = min(b[0] for _, b in shown), max(b[1] for _, b in shown)
    starts = [b[0] for line, b in shown
              if b[0] > margin + 0.2 * (edge - margin) and not _DATES.fullmatch("".join(c.char for c in line).strip())]
    most = max((sum(abs(x - s) <= 3 for x in starts) for s in starts), default=0)
    return most >= MIN_COLUMN_LINES and most >= MIN_COLUMN_SHARE * len(shown)


def _cut(line: list[_Char], x: float) -> tuple[list[_Char], list[_Char]] | None:
    """The line on both sides of a gutter at `x` that it was joined across. None if it was not."""
    last = None
    for i, c in enumerate(line):
        if c.left is None:
            continue
        if last is not None and last.right <= x <= c.left and c.left - last.right >= MIN_GUTTER_PT:
            return line[:i], line[i:]
        last = c
    return None


def _columns(pieces: list[_Piece]) -> list[list[_Char]] | None:
    """Two columns whose lines are out of order in the file: what is above them, the left one, the
    right one, what is below. None if the file's own order can stand, or there is no clear gutter.

    A real resume stored the lines of its left column in another order than printed, and the
    headings "EDUCATION" and "PROJECT EXPERIENCE" as one line. The years at school then counted as work.
    """
    def text(line: list[_Char]) -> str:
        return normalize("".join(c.char for c in line))

    def side(x: float) -> tuple[list[_Piece], bool]:
        out, joined = [], False
        for line, box in pieces:
            if box[0] < x < box[1] and (both := _cut(line, x)):
                out += [(part, _box(part)) for part in both]
                joined = joined or all(heading_section(text(part)) for part in both)
            else:
                out.append((line, box))
        return out, joined

    best: tuple[int, float, list[_Piece], bool] | None = None
    lefts = {round(c.left, 1) for line, _ in pieces for a, c in zip([None, *(d for d in line if d.left is not None)],
             (d for d in line if d.left is not None)) if a is None or c.left - a.right >= MIN_GUTTER_PT}
    for x in sorted(lefts):
        parts, joined = side(x - 0.5)
        run: list[_Piece] = []
        for piece in [*sorted(parts, key=lambda p: -(p[1][2] + p[1][3])), None]:
            if piece is not None and not piece[1][0] < x - 0.5 < piece[1][1]:
                run.append(piece)
                continue
            if run and (best is None or len(run) > best[0]) and _two_columns(run, x - 0.5, text):
                best = len(run), x - 0.5, parts, joined
                band = run
            run = []
    if best is None:
        return None
    _, x, parts, joined = best
    inside = {id(p) for p in band}
    left, right = ([p for p in parts if id(p) in inside and (p[1][0] < x) is is_left] for is_left in (True, False))
    stored = [[b for line, b in column if not _PRONOUNS.match(text(line))] for column in (left, right)]     # T2 stores them last
    if not joined and all(b[2] < a[3] for column in stored for a, b in zip(column, column[1:])):
        return None                                                  # each column is in order
    top, bottom = max(p[1][3] for p in band), min(p[1][2] for p in band)
    rest = [p for p in parts if id(p) not in inside]
    above = [p for p in rest if p[1][2] + p[1][3] > top + bottom]
    return [*_rows(above), *_rows(left), *_rows(right), *_rows([p for p in rest if p not in above])]


def _two_columns(run: list[_Piece], x: float, text) -> bool:
    """Real columns on both sides: not labels, dates or places that belong to the row beside them."""
    sides: dict[bool, list[str]] = {True: [], False: []}
    for line, box in run:
        shown = text(line)
        if not _DATES.fullmatch(shown) and not heading_section(shown):
            sides[box[0] < x].append(shown)
    size = {k: sum(map(len, v)) for k, v in sides.items()}
    return min(map(len, sides.values())) >= MIN_COLUMN_LINES and min(size.values()) >= MIN_COLUMN_SHARE * sum(size.values())


def _reading_order(lines: list[list[_Char]]) -> list[list[_Char]]:
    """On a page with one column whose file stores lines out of order, the lines as printed.

    PDFium gives lines in the order the file stores them, which need not be the order on the
    page: real resumes stored the name and contact lines after the projects, a job's title after
    its description, all dates at the end, and headings before everything. PDFium also joins what
    is stored together, even when it is printed on different rows. Pages with columns stay as
    PDFium reads them (there, a line higher up is often the start of the next column), unless the
    lines of a column are out of order themselves (see _columns), and so do pages that are in order already.
    """
    pieces: list[tuple[list[_Char], _Box]] = []
    for line in lines:
        parts: list[list[_Char]] = [[]]
        last: _Char | None = None
        for c in line:
            if c.left is not None:
                if last is not None and not (c.low < last.high and last.low < c.high):
                    parts.append([])                       # PDFium went on to another row
                last = c
            parts[-1].append(c)
        pieces += [(part, b) for part in parts if (b := _box(part))]
    in_order = all(b[2] < a[3] for (_, a), (_, b) in zip(pieces, pieces[1:]))
    if in_order:
        return lines
    if _has_columns(pieces):
        return _columns(pieces) or lines
    return _rows(pieces)


def _rows(pieces: list[_Piece]) -> list[list[_Char]]:
    """From top to bottom, and what stands on one row from left to right."""
    rows: list[list[tuple[list[_Char], _Box]]] = []
    for piece in sorted(pieces, key=lambda p: -(p[1][2] + p[1][3])):
        row = next((r for r in reversed(rows[-2:]) if all(
            _same_row(b, piece[1]) and (b[1] <= piece[1][0] + 1 or piece[1][1] <= b[0] + 1) for _, b in r)), None)
        if row is None:
            rows.append([piece])
        else:
            row.append(piece)
    out = []
    for row in rows:
        joined: list[_Char] = []
        for part, _ in sorted(row, key=lambda p: p[1][0]):
            joined += [_Char(" ", None), *part] if joined else part
        out.append(joined)
    return out


def _restore_spaces(line: list[_Char]) -> list[tuple[str, str | None]]:
    """Insert a space where two adjacent characters are clearly further apart than the
    letters on this line usually are.

    Some PDFs (all the Kaggle ones) place words by position and store no space character,
    so PDFium glues them ("AdditionalInformation" — 43 per 1,000 words). Measured on one:
    letters overlap slightly (gap <= 0) and the word gap is ~1.4 pt. Comparing with the
    line's own typical gap keeps letter-spaced headings ("E X P E R I E N C E") intact.
    """
    gaps = [b.left - a.right for a, b in zip(line, line[1:]) if a.right is not None and b.left is not None]
    heights = sorted(c.height for c in line if c.left is not None and c.height > 0)
    if not gaps or not heights:
        return [(c.char, c.reason) for c in line]
    typical = sorted(gaps)[len(gaps) // 2]
    threshold = typical + SPACE_GAP_EM * heights[len(heights) // 2]
    out: list[tuple[str, str | None]] = []
    for prev, cur in zip([None, *line], line):
        if (prev is not None and prev.right is not None and cur.left is not None
                and cur.left - prev.right > threshold):
            out.append((" ", None))
        out.append((cur.char, cur.reason))
    return out


def extract(path: str | Path) -> ResumeText:
    """Read a PDF into numbered, sectioned lines. Raises on a file PDFium cannot open."""
    path = Path(path)
    visible: list[tuple[int, str]] = []
    hidden: list[HiddenText] = []
    pdf = pdfium.PdfDocument(path)
    try:
        for page_index in range(len(pdf)):
            page = pdf[page_index]
            textpage = page.get_textpage()
            try:
                for chars in _page_lines(textpage, _Background(page)):
                    seen = normalize("".join(c for c, reason in chars if reason is None))
                    for reason in sorted({r for _, r in chars if r}):
                        # keep spaces so hidden words stay separate
                        text = normalize("".join(c if r == reason else " " for c, r in chars))
                        hidden.append(HiddenText(page_index + 1, len(visible) + (1 if seen else 0),
                                                 reason, text))
                    if seen:
                        visible.append((page_index + 1, seen))
            finally:
                textpage.close()
                page.close()
    finally:
        pdf.close()

    lines: list[Line] = []
    records = _transcript_pages(visible)
    first = next((text for page, text in visible if page not in records), "")
    current = "header"
    # Hanging headings are only looked for while no heading has been found, and then for the
    # rest of a document that uses them. A resume with headings on their own lines never
    # switches section on a sentence that starts "Education ..." (found in step 3.3: without
    # this, a T3 resume was header from top to bottom and the matchers saw none of it).
    hanging = False
    for no, (page, text) in enumerate(visible, start=1):
        if page in records:
            degree = _DEGREE_LINE.match(text) and not _forced_section(text)
            lines.append(Line(no=no, page=page, text=text, section="education" if degree else "transcript"))
            continue
        heading = heading_section(text)
        name = first.lower() if no > 1 and " " in first else None
        if heading is None and (hanging or current == "header"):
            heading = hanging_heading(text)
            hanging = hanging or heading is not None
        if heading is not None:
            current = heading
        section = _forced_section(text, name) or current
        lines.append(Line(no=no, page=page, text=text, section=section))
    return ResumeText(source=str(path), lines=tuple(lines), hidden=tuple(hidden))


def names_degree(text: str) -> bool:
    """A line of a transcript that names the degree: "Program Computer Engineering"."""
    return _DEGREE_LINE.match(text) is not None


def _transcript_pages(visible: list[tuple[int, str]]) -> set[int]:
    pages: dict[int, list[str]] = {}
    for page, text in visible:
        pages.setdefault(page, []).append(text)
    out = set()
    for page, texts in pages.items():
        courses = sum(_COURSE.search(t) is not None for t in texts)
        titled = any(_TRANSCRIPT.search(t) and len(t.split()) <= 8 for t in texts)
        if len({heading_section(t) for t in texts} & {"experience", "skills", "projects", "summary"}) > 1:
            continue                                                 # a resume that lists its courses
        if titled and courses >= _MIN_COURSES_TITLED or courses >= max(_MIN_COURSES, _MIN_COURSE_SHARE * len(texts)):
            out.add(page)
    return out


def contact_lines(resume: ResumeText) -> list[Line]:
    """Lines anywhere in the resume that hold an e-mail address or a phone number."""
    return [line for line in resume.lines if _EMAIL.search(line.text) or _has_phone(line.text)]


def _has_phone(text: str) -> bool:
    return any(sum(c.isdigit() for c in m.group()) >= _MIN_PHONE_DIGITS for m in _PHONE.finditer(text))
