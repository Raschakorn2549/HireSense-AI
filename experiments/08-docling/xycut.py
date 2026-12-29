"""Experiment 08 — reading order from the white space on the page, without a model.

The idea of the XY-cut: find an empty strip from top to bottom of some part of the page, read what is above it, the left side, the
right side and what is below it, and do the same inside each part. Only where the letters stand counts, not how the file stores them.
"""

from __future__ import annotations

from hiresense import pdf_text as p

MIN_GUTTER_PT = 8.0


def text(line) -> str:
    return p.normalize("".join(c.char for c in line))


def pieces_of(lines) -> list:
    """The stored lines, cut where they go on to another row or jump over a wide space."""
    out = []
    for line in lines:
        part, last = [], None
        for c in line:
            if c.left is not None:
                if last is not None and (not (c.low < last.high and last.low < c.high) or c.left - last.right >= MIN_GUTTER_PT
                                         or c.left < last.left - 2):              # not < last.right: the letters of "tt" can share one box
                    out.append(part)
                    part = []
                last = c
            part.append(c)
        out.append(part)
    return [(part, box) for part in out if (box := p._box(part))]


def stray_dates(pieces: list) -> dict[int, int]:
    """Dates at the right edge belong to the row on their left: piece -> piece. Dates that start where other lines start are in a column."""
    out = {}
    for i, (line, box) in enumerate(pieces):
        if not p._DATES.fullmatch(text(line)) or sum(abs(b[0] - box[0]) <= 2 for _, b in pieces) > 2:
            continue
        left = [(b[1], j) for j, (_, b) in enumerate(pieces) if j != i and p._same_row(b, box) and b[1] <= box[0] + 1]
        if left:
            out[i] = max(left)[1]
    return out


def order(lines):
    pieces = pieces_of(lines)
    if not pieces:
        return lines
    moved = stray_dates(pieces)
    dates: dict[int, list] = {}
    for i, j in moved.items():
        dates.setdefault(id(pieces[j][0]), []).append(pieces[i])
    rows = cut([x for i, x in enumerate(pieces) if i not in moved])
    out = []
    for row in rows:                                      # a row is a list of pieces
        row = [*row, *(d for part, _ in row for d in dates.get(id(part), []))]
        joined: list = []
        end = None
        for part, box in sorted(row, key=lambda x: x[1][0]):
            joined += [p._Char(" ", None), *part] if joined and box[0] - end > 1 else part      # a word can be stored in two pieces
            end = box[1]
        out.append(joined)
    return out


def cut(pieces: list) -> list[list]:
    """The rows of these pieces in reading order."""
    best = None
    ordered = sorted(pieces, key=lambda q: -(q[1][2] + q[1][3]))
    for x in sorted({round(b[0], 1) for _, b in pieces}):
        edge, run = x - MIN_GUTTER_PT / 2, []
        for q in [*ordered, None]:
            if q is not None and not (q[1][0] < x - 0.5 and q[1][1] > x - MIN_GUTTER_PT):       # nothing reaches into the strip
                run.append(q)
                continue
            if run and (best is None or len(run) > len(best[1])) and columns(run, edge):
                best = edge, run
            run = []
    if best is None:
        return rows_of(pieces)
    edge, band = best
    inside = {id(q[0]) for q in band}
    middle = max(q[1][3] for q in band) + min(q[1][2] for q in band)
    rest = [q for q in pieces if id(q[0]) not in inside]
    above = [q for q in rest if q[1][2] + q[1][3] > middle]
    below = [q for q in rest if q[1][2] + q[1][3] <= middle]
    return [row for part in (above, [q for q in band if q[1][0] < edge], [q for q in band if q[1][0] >= edge], below) if part for row in cut(part)]


def columns(run: list, edge: float) -> bool:
    """Two headings on one row are the top of two columns. Without them, both sides need enough text of their own."""
    if not {q[1][0] < edge for q in run} == {True, False}:
        return False
    left, right = ([q for q in run if (q[1][0] < edge) is side] for side in (True, False))
    heads = [[b for line, b in side if p.heading_section(text(line))] for side in (left, right)]
    if any(p._same_row(a, b) for a in heads[0] for b in heads[1]):
        return True
    return p._two_columns(run, edge, text)


def rows_of(pieces: list) -> list[list]:
    rows: list[list] = []
    for q in sorted(pieces, key=lambda q: -(q[1][2] + q[1][3])):
        row = next((r for r in reversed(rows[-2:]) if all(
            p._same_row(b, q[1]) and (b[1] <= q[1][0] + 1 or q[1][1] <= b[0] + 1) for _, b in r)), None)
        if row is None:
            rows.append([q])
        else:
            row.append(q)
    return rows
