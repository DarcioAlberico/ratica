"""Chess figurines and evaluation signs set as small pictures inside a line of text.

Some books draw a sign as a picture instead of setting it as a character. *The Real Paul Morphy* (Hertan)
draws every figurine that way, so its text reads "12...f7 13.g1": the moves have lost their pieces.
*Italian, Winning with the Slow*, *The Agile London System* and others draw the evaluation signs (±, ⩲, ∓…)
that way, so "15.♘e3±" reads "15.♘e3". The picture also stays where it is when the line is rewritten, over
the translation.

Each such picture is recognised by its shape and put back into the line as its character, where it was. The
pages are then read as if the book had set the character. A picture that is not recognised clearly stays a
picture, as before.

- Evaluation signs made of bars and a cross (±, ∓, ⩲, ⩱, =) are read from how many bars lie above and below
  the cross (``_bars``). That holds for small, blurred pictures (some books draw them 12 pixels high).
- Figurines and the other signs are compared with the same characters drawn from a font (``_TEMPLATES``):
  the figurines of ``assets/figurines.otf``, the signs of the Noto Sans Math that PyMuPDF carries.
"""
import hashlib
import math
from collections import deque
from pathlib import Path
from typing import NamedTuple

import pymupdf

MAX_WIDTH, MAX_HEIGHT = 40, 25  # points: a wider or taller picture is no character in a line
MIN_SIDE = 4  # points: a smaller one is a dot or a rule
MAX_PIXELS = 400 * 400  # a picture with more pixels is a photograph, not a sign: not worth reading
INK = 0.5  # share of the darkest ink above which a pixel is ink
FADE = 0.15  # a blurred picture: ink this pale, of the darkest, counts as none …
FULL = 0.45  # … and this dark as full ink (Kasparov draws the cross of "±" in gray)
GRID = 16  # cells along the long side when two shapes are compared
MATCH = 0.6  # likeness a shape needs to be read as a character (1.0 = the same)
MARGIN = 0.08  # … and by how much it must beat the next best character
ASPECT_WEIGHT = 0.5  # how much a different width-to-height ratio counts against a likeness
BAR = 0.75  # a row inked over this share of the width is a bar
STEM = 0.35  # the middle of a sign this wide, as a share of its width …
CENTRED = 0.8  # … holding this share of a row's ink: the row is the stem of a cross
BLANK = 0.05  # a row with less ink than this, per pixel, is blank
LINE_GAP = 1.0  # sizes: the most space between a picture and the text of its line
SPACE = 0.25  # sizes: more space than this between a picture and its text is a word space

PIECES = "♔♕♖♗♘♙"
SIGNS = ("±", "∓", "⩲", "⩱", "∞", "→", "⇆", "↑", "□", "∆", "+−", "−+")
# Bars above and below a cross ("P"), top to bottom.
_BARS = {("P", "B"): "±", ("P", "B", "B"): "⩲", ("B", "P"): "∓", ("B", "B", "P"): "⩱", ("B", "B"): "="}
_FIGURINES = Path(__file__).parent / "assets" / "figurines.otf"


class Glyph(NamedTuple):
    rect: pymupdf.Rect  # where the character's ink is
    text: str
    picture: pymupdf.Rect  # the whole picture, which can reach over the next letters


class _Shape:
    """Ink of a picture, from 0 (none) to 1, row by row."""

    def __init__(self, w: int, h: int, ink: list[float]):
        self.w, self.h, self.ink = w, h, ink

    def at(self, x: int, y: int) -> float:
        return self.ink[y * self.w + x]


def _gray(pix) -> pymupdf.Pixmap:
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    if pix.colorspace and pix.colorspace.n != 1:
        pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
    return pix


def _rows(pix) -> list[bytes]:
    return [pix.samples[y * pix.stride: y * pix.stride + pix.width] for y in range(pix.height)]


def _picture_ink(image: bytes, mask: bytes | None) -> _Shape | None:
    """How much ink each pixel puts on the page. With a soft mask the mask is the shape (Hertan: a black
    2 x 2 picture shown through a mask of the figurine); without one, what is dark is ink."""
    try:
        if mask:
            shape = _gray(pymupdf.Pixmap(mask))
            base = _gray(pymupdf.Pixmap(image))
            dark = 1 - sum(base.samples) / max(len(base.samples), 1) / 255
            rows, value = _rows(shape), (lambda v: v / 255 * dark)
        else:
            rows, value = _rows(_gray(pymupdf.Pixmap(image))), (lambda v: 1 - v / 255)
    except (RuntimeError, ValueError):
        return None
    if not rows or len(rows) * len(rows[0]) > MAX_PIXELS:
        return None
    return _Shape(len(rows[0]), len(rows), [value(v) for row in rows for v in row])


def _drawn(text: str, font: pymupdf.Font) -> _Shape:
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=200)
    page.insert_font(fontname="F", fontbuffer=font.buffer)
    page.insert_text((50, 150), text, fontname="F", fontsize=100)
    pix = page.get_pixmap(dpi=72, colorspace=pymupdf.csGRAY)
    return _Shape(pix.width, pix.height, [1 - v / 255 for row in _rows(pix) for v in row])


def _crop(shape: _Shape) -> tuple[_Shape, tuple[float, float]] | None:
    """The inked part, its ink stretched so a pale, blurred stroke counts as much as a sharp one; and where it
    lies across the picture (0 to 1 from the left)."""
    top = max(shape.ink, default=0)
    if top <= 0:
        return None
    xs, ys = [], []
    for y in range(shape.h):
        for x in range(shape.w):
            if shape.at(x, y) > INK * top:
                xs.append(x)
                ys.append(y)
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, h = x1 - x0 + 1, y1 - y0 + 1
    ink = [min(max((shape.at(x, y) / top - FADE) / (FULL - FADE), 0.0), 1.0)
           for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    return _Shape(w, h, ink), (x0 / shape.w, (x1 + 1) / shape.w)


def _filled(shape: _Shape) -> _Shape:
    """The silhouette: the ink and all it encloses. A figurine drawn in outline and one drawn solid, or with
    thinner lines, then look alike."""
    w, h = shape.w, shape.h
    inked = [v > INK for v in shape.ink]
    outside = [False] * (w * h)
    todo = deque(i for i in range(w * h)
                 if not inked[i] and (i % w in (0, w - 1) or i // w in (0, h - 1)))
    for i in todo:
        outside[i] = True
    while todo:
        i = todo.popleft()
        x, y = i % w, i // w
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            j = ny * w + nx
            if 0 <= nx < w and 0 <= ny < h and not outside[j] and not inked[j]:
                outside[j] = True
                todo.append(j)
    return _Shape(w, h, [v if outside[i] else 1.0 for i, v in enumerate(shape.ink)])


def _scaled(shape: _Shape, w: int, h: int) -> list[float]:
    """Area average of the shape on a w x h grid."""
    out = []
    for gy in range(h):
        y0 = gy * shape.h // h
        y1 = max(-(-(gy + 1) * shape.h // h), y0 + 1)
        for gx in range(w):
            x0 = gx * shape.w // w
            x1 = max(-(-(gx + 1) * shape.w // w), x0 + 1)
            cell = [shape.at(x, y) for y in range(y0, y1) for x in range(x0, x1)]
            out.append(sum(cell) / len(cell))
    return out


def _correlation(a: list[float], b: list[float]) -> float:
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    da, db = [v - ma for v in a], [v - mb for v in b]
    norm = math.sqrt(sum(v * v for v in da) * sum(v * v for v in db))
    return sum(x * y for x, y in zip(da, db)) / norm if norm else 0.0


_TEMPLATES: dict[str, tuple[_Shape, float]] = {}


def _templates() -> dict[str, tuple[_Shape, float]]:
    """Each character as a font draws it, cropped (figurines as silhouettes), with its width-to-height ratio."""
    if not _TEMPLATES:
        drawn = [(c, pymupdf.Font(fontfile=str(_FIGURINES))) for c in PIECES]
        drawn += [(s, pymupdf.Font("math")) for s in SIGNS]
        for text, font in drawn:
            cropped = _crop(_drawn(text, font))
            if cropped:
                shape = cropped[0]
                _TEMPLATES[text] = (_filled(shape) if text in PIECES else shape, shape.w / shape.h)
    return _TEMPLATES


def _likeness(shape: _Shape, filled: _Shape, template: tuple[_Shape, float], piece: bool) -> float:
    mine = filled if piece else shape
    t, t_aspect = template
    aspect = shape.w / shape.h
    w, h = (GRID, max(4, round(GRID / aspect))) if aspect >= 1 else (max(4, round(GRID * aspect)), GRID)
    return (_correlation(_scaled(mine, w, h), _scaled(t, w, h))
            - ASPECT_WEIGHT * abs(math.log(aspect / t_aspect)))


def _row_kind(shape: _Shape, y: int) -> str:
    """A row of a sign: blank ("_"), a bar ("B"), the stem of a cross ("S"), or the blur along a bar ("h")."""
    row = [shape.at(x, y) for x in range(shape.w)]
    ink = sum(row)
    if ink < BLANK * shape.w:
        return "_"
    inked = [x for x, v in enumerate(row) if v > INK]
    if ink >= FULL * shape.w and inked and inked[-1] - inked[0] + 1 >= BAR * shape.w:
        return "B"
    middle = range(round(shape.w * (1 - STEM) / 2), round(shape.w * (1 + STEM) / 2))
    if sum(row[x] for x in middle) >= CENTRED * ink:
        return "S"
    return "h"


def _bars(shape: _Shape) -> str | None:
    """±, ∓, ⩲, ⩱ or = from their rows: bars across the whole width ("B") and a cross, a stem with a bar
    through it ("P"). None for any other shape."""
    if shape.w < 5 or shape.h < 5:
        return None
    kinds = [_row_kind(shape, y) for y in range(shape.h)]
    for y, kind in enumerate(kinds):  # a pale bar between two pieces of a stem is the bar of the cross
        above = next((k for k in reversed(kinds[:y]) if k != "h"), "")
        below = next((k for k in kinds[y + 1:] if k != "h"), "")
        if kind == "h" and above == below == "S":
            kinds[y] = "B"
    if any(k == "h" and "B" not in kinds[max(y - 1, 0):y + 2] for y, k in enumerate(kinds)):
        return None  # ink that is neither bar, stem nor the blur of a bar: another sign ("∞" over "=")
    rows = []
    for kind in kinds:
        if kind != "h" and (not rows or rows[-1] != kind):  # a blurred row belongs to the bar beside it
            rows.append(kind)
    rows = [r for r in rows if r != "_"]
    parts, k = [], 0
    while k < len(rows):
        if rows[k:k + 3] == ["S", "B", "S"]:
            parts.append("P")
            k += 3
        elif rows[k] == "B":
            parts.append("B")
            k += 1
        else:
            return None
    return _BARS.get(tuple(parts))


def read_shape(ink: _Shape) -> tuple[str, tuple[float, float]] | None:
    """The character a picture shows, and where its ink lies across the picture; None if no character is a
    clear match. Where both ways of reading a sign give an answer, they must agree."""
    cropped = _crop(ink)
    if not cropped:
        return None
    shape, span = cropped
    sign = _bars(shape)
    filled = _filled(shape)
    ranked = sorted(((_likeness(shape, filled, t, text in PIECES), text) for text, t in _templates().items()),
                    reverse=True)
    (best, text), (second, _) = ranked[0], ranked[1]
    matched = text if best >= MATCH and best - second >= MARGIN else None
    if sign and matched and matched != sign:
        return None
    found = sign or matched
    return (found, span) if found else None


def glyphs_in(content: dict, known: dict | None = None) -> list[Glyph]:
    """The recognised pictures of characters on a page (``content``, its ``page.get_text("dict")``): where
    the character is drawn, and which one it is. ``known`` remembers each picture already read (a book uses
    the same few on every page). The pictures are read from the page, not by their number in the file: Hertan
    shows one black 2 x 2 picture through a different mask for each figurine."""
    known = {} if known is None else known
    found = []
    for b in content["blocks"]:
        rect = pymupdf.Rect(b["bbox"])
        if b["type"] != 1 or not (MIN_SIDE < rect.width < MAX_WIDTH and MIN_SIDE < rect.height < MAX_HEIGHT):
            continue
        image, mask = b.get("image") or b"", b.get("mask") or b""
        key = hashlib.md5(image + b"/" + mask).hexdigest()
        if key not in known:
            ink = _picture_ink(image, mask)
            known[key] = read_shape(ink) if ink else None
        if known[key]:
            text, (left, right) = known[key]
            ink = rect
            a, b_, c, _ = b["transform"][:4]
            if a > 0 and abs(b_) < 1e-6 and abs(c) < 1e-6:  # drawn upright: the ink is where it is in the picture
                ink = pymupdf.Rect(rect.x0 + left * rect.width, rect.y0, rect.x0 + right * rect.width, rect.y1)
            found.append(Glyph(ink, text, rect))
    return found


def _union(a, b) -> tuple:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _on_line(line_box, rect: pymupdf.Rect) -> bool:
    overlap = min(line_box[3], rect.y1) - max(line_box[1], rect.y0)
    return overlap >= 0.5 * min(line_box[3] - line_box[1], rect.height)


def put_in_lines(content: dict, glyphs: list[Glyph]) -> int:
    """Write each character into the line of ``content`` (a ``page.get_text("dict")``) where its picture
    sits, in the style of the text next to it. The picture split the line in two, often into two blocks
    ("12..." | "f7 13."): the two pieces become one line again, and the rest of the second block follows the
    first. The picture itself leaves the page's content. A picture with no text beside it is left alone.
    Returns how many characters were put in."""
    put = 0
    for rect, text, picture in sorted(glyphs, key=lambda g: (g.rect.y0, g.rect.x0)):
        lines = [(b, line) for b in content["blocks"] if b["type"] == 0 for line in b["lines"]
                 if line["spans"] and _on_line(line["bbox"], rect)]
        reach = LINE_GAP * rect.height
        left = max(((b, line) for b, line in lines
                    if line["bbox"][2] <= rect.x0 + 0.3 * rect.width and rect.x0 - line["bbox"][2] <= reach),
                   key=lambda bl: bl[1]["bbox"][2], default=None)
        right = min(((b, line) for b, line in lines
                     if line["bbox"][0] >= rect.x1 - 0.3 * rect.width and line["bbox"][0] - rect.x1 <= reach),
                    key=lambda bl: bl[1]["bbox"][0], default=None)
        if not left and not right:
            continue
        like = left[1]["spans"][-1] if left else right[1]["spans"][0]
        size = like["size"]
        # The character takes the picture's room, up to the text on either side: no gap that reads as a space
        # (or a column) where the book has none.
        x0 = max(picture.x0, left[1]["bbox"][2]) if left else rect.x0
        x1 = min(picture.x1, right[1]["bbox"][0]) if right else rect.x1
        x0, x1 = min(x0, rect.x0), max(x1, rect.x1)
        word = text
        if left and x0 - left[1]["bbox"][2] > SPACE * size and not left[1]["spans"][-1]["text"].endswith(" "):
            word = " " + word
        if right and right[1]["bbox"][0] - x1 > SPACE * size and not right[1]["spans"][0]["text"].startswith(" "):
            word += " "
        box = (x0, like["bbox"][1], x1, like["bbox"][3])
        span = {**like, "text": word, "bbox": box, "origin": (x0, like["origin"][1]), "glyph": True}
        span.pop("chars", None)
        if left:
            block, line = left
            line["spans"].append(span)
            line["bbox"] = _union(line["bbox"], box)
            if right and right[1] is not line:
                other_block, other = right
                line["spans"] += other["spans"]
                line["bbox"] = _union(line["bbox"], other["bbox"])
                first = other_block["lines"][0] is other
                other_block["lines"].remove(other)
                if other_block is not block:
                    if block["lines"][-1] is line and first:
                        block["lines"] += other_block["lines"]  # the rest of the paragraph the picture split off
                        other_block["lines"] = []
                    if not other_block["lines"]:
                        content["blocks"].remove(other_block)
                    else:
                        other_block["bbox"] = _lines_box(other_block["lines"])
            block["bbox"] = _lines_box(block["lines"])
        else:
            block, line = right
            line["spans"].insert(0, span)
            line["bbox"] = _union(line["bbox"], box)
            block["bbox"] = _union(block["bbox"], box)
        content["blocks"] = [b for b in content["blocks"] if b["type"] != 1 or pymupdf.Rect(b["bbox"]) != picture]
        put += 1
    return put


def _lines_box(lines) -> tuple:
    box = lines[0]["bbox"]
    for line in lines[1:]:
        box = _union(box, line["bbox"])
    return tuple(box)
