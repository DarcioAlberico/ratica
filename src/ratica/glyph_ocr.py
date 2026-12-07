"""Figurines in scanned books, read with ChessVisionOFF's glyph classifier.

Tesseract has no figurines: it reads ♕ as "W", ♔ as "&" or "L", ♖ and ♗ as "2" or "8", so a move like ``♖d7`` comes
out as ``2d7`` and cannot be put right from the text alone (the "2" stands for two pieces). ChessVisionOFF (the
same author's diagram and text reader) trains a small network that tells, from a 32 x 32 gray picture of one
printed glyph, which of 314 characters and ligatures it is, the figurines among them. Ratica runs it with numpy
alone, from the two files ChessVisionOFF writes (``char_classifier.pt`` and ``char_meta.json``), put in Ratica's
data folder under ``models/``; Ratica does not ship them.

Two looks at the words Tesseract read, in its hOCR, on the page picture it read:
- in a word that can be a move (its number, then a glyph that is not a lowercase letter, then something) the glyph
  that may be a piece: when the network surely sees a figurine there, it replaces what Tesseract wrote for it;
- every short word with a digit or a figurine, glyph by glyph: when the network is sure of every glyph and they
  spell notation, the word becomes what they spell ("1l.♗d4" -> "11.♗d4").
Glyphs are the runs of inked columns, a run much wider than tall cut in two (a figurine touching its square); a
full stop and a hyphen are told by their shape, which the network loses once they are stretched to its square;
letters whose two cases differ only in size ("c", "x", "o"...) count both together, and "c" and "x" are written
small but for the piece.
A word the network is unsure of keeps what Tesseract read; so does a letter that is a letter (``Nf3`` in a book
printed with letters is read as that letter). The new words go into Tesseract's text-only PDF page.
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from . import notation, paths
from .diagram_ocr import ModelError, PieceClassifier, load_checkpoint

MODEL_FILE = "char_classifier.pt"
META_FILE = "char_meta.json"
SIDE = 32  # the network reads glyphs drawn 32 x 32
INK = 128  # darker than this (of 255) is ink
SURE = 0.98  # the network must see the figurine at least this surely
FIGURINES = "♔♕♖♗♘"
WORD_SURE = 0.9  # every glyph of a word read again must be at least this sure
# Letters that are the same shape in both cases, told apart only by size, which a glyph drawn 32 x 32 has lost.
CASELESS = "cosvwxz"
COMMAS = ",;"  # what a small low blob is when the network says so, rather than a full stop
JOINED = 1.3  # a glyph wider than this many times its height is two glyphs touching
DOT = 0.25  # a blob no taller than this share of the word, low in it, is a full stop (stretched, it looks like "—")

# A word that can be a move: its number ("12." or "12..."), then the glyph that may be a piece, then the rest.
MOVE_WORD = re.compile(r"^(\d+\.(?:\.\.)?)?([^a-z\s])(\S+)?$")
WORD = re.compile(r"<span class='ocrx_word'[^>]*?title='bbox (\d+) (\d+) (\d+) (\d+)[;']", re.S)
WORD_TEXT = re.compile(r"<span class='ocrx_word'[^>]*>(.*?)</span>", re.S)
TJ = re.compile(rb"\[ <([0-9A-Fa-f]*)> \] TJ")


def _bilinear(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """``image`` resampled as OpenCV's ``resize`` with linear interpolation does (the network was trained so)."""
    def axis(n_out: int, n_in: int):
        x = np.clip((np.arange(n_out) + 0.5) * n_in / n_out - 0.5, 0, n_in - 1)
        x0 = np.floor(x).astype(int)
        return x0, np.minimum(x0 + 1, n_in - 1), (x - x0).astype(np.float32)

    (y0, y1, fy), (x0, x1, fx) = axis(height, image.shape[0]), axis(width, image.shape[1])
    image = image.astype(np.float32)
    top = image[y0][:, x0] * (1 - fx) + image[y0][:, x1] * fx
    bottom = image[y1][:, x0] * (1 - fx) + image[y1][:, x1] * fx
    return top * (1 - fy[:, None]) + bottom * fy[:, None]


class GlyphClassifier:
    """ChessVisionOFF's ``SimpleCNN``: three conv 3x3 + ReLU + max pool 2 blocks (32, 64 and 128 channels), then
    2048 -> 256 -> one logit per class, divided by the calibrated temperature."""

    def __init__(self, state: dict, meta: dict):
        classes = meta.get("idx_to_char") or {}
        try:
            self.classes = [classes[str(i)] for i in range(int(meta["num_classes"]))]
            self.temperature = float(meta["temperatura"])
        except (KeyError, TypeError, ValueError) as e:
            raise ModelError(f"the glyph model's description is incomplete: {e}") from None
        if not self.temperature > 0 or state["fc2.weight"].shape[0] != len(self.classes):
            raise ModelError("the glyph model and its description do not match")
        self.convs = [(state[f"conv{i}.weight"].astype(np.float32), state[f"conv{i}.bias"].astype(np.float32))
                      for i in (1, 2, 3)]
        self.dense = [(state[f"fc{i}.weight"].astype(np.float32), state[f"fc{i}.bias"].astype(np.float32))
                      for i in (1, 2)]

    def read(self, glyphs: list[np.ndarray]) -> tuple[list[str], np.ndarray]:
        """The character each glyph most likely is, and how surely: a letter of ``CASELESS`` counts both its
        cases together (the network cannot see which), and is written in the case it found likelier."""
        p = self.probabilities(glyphs)
        if not hasattr(self, "_pairs"):
            self._pairs = [(self.classes.index(c), self.classes.index(c.upper())) for c in CASELESS
                           if c in self.classes and c.upper() in self.classes]
        for lower, upper in self._pairs:
            both = p[:, lower] + p[:, upper]
            p[:, lower], p[:, upper] = np.where(p[:, lower] >= p[:, upper], both, 0), np.where(
                p[:, lower] >= p[:, upper], 0, both)
        best = p.argmax(axis=1)
        return [self.classes[int(j)] for j in best], p[np.arange(len(p)), best]

    def probabilities(self, glyphs: list[np.ndarray]) -> np.ndarray:
        """Gray pictures of glyphs (0-255, any size, dark ink on light paper) -> (n, classes) probabilities."""
        x = np.stack([np.round(_bilinear(g, SIDE, SIDE)) for g in glyphs])[:, None].astype(np.float32) / 255
        for w, b in self.convs:
            x = np.maximum(PieceClassifier._conv(x, w, b), 0)
            n, c, h, wd = x.shape
            x = x.reshape(n, c, h // 2, 2, wd // 2, 2).max(axis=(3, 5))
        x = x.reshape(len(x), -1)
        (w1, b1), (w2, b2) = self.dense
        logits = (np.maximum(x @ w1.T + b1, 0) @ w2.T + b2) / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)


def model_paths() -> tuple[Path, Path]:
    models = paths.data_dir() / "models"
    return models / MODEL_FILE, models / META_FILE


_loaded: dict[str, GlyphClassifier] = {}


def load(model=None, meta=None) -> GlyphClassifier | None:
    """The classifier (default: from Ratica's data folder), or None when either file is missing. A description
    written for another model (its ``modelo_sha256``) is refused: its classes would name the wrong characters."""
    default_model, default_meta = model_paths()
    model, meta = Path(model or default_model), Path(meta or default_meta)
    if not (model.is_file() and meta.is_file()):
        return None
    key = f"{model.resolve()}|{meta.resolve()}"
    if key not in _loaded:
        described = json.loads(meta.read_text(encoding="utf-8"))
        want = described.get("modelo_sha256")
        if want and hashlib.sha256(model.read_bytes()).hexdigest() != want:
            raise ModelError(f"{meta.name} describes another model than {model.name}")
        _loaded[key] = GlyphClassifier(load_checkpoint(model), described)
    return _loaded[key]


def _runs(line: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate(([0], line.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _glyph_spans(ink: np.ndarray) -> list[tuple[int, int]]:
    """The columns of each glyph of a word (``ink``, true where dark): runs of inked columns, a run much wider
    than tall cut where the ink is thinnest (a figurine touching the next letter, as some books print them)."""
    spans = []
    for a, b in _runs(ink.any(axis=0)):
        rows = np.flatnonzero(ink[:, a:b].any(axis=1))
        tall = rows[-1] + 1 - rows[0]
        if b - a > JOINED * tall and tall >= 0.5 * len(ink):  # not a dash
            lo, hi = a + int(0.5 * tall), b - int(0.3 * tall)
            if hi > lo:
                cut = lo + int(np.argmin(ink[:, lo:hi].sum(axis=0)))
                spans += [(a, cut), (cut, b)]
                continue
        spans.append((a, b))
    return spans


def _hocr_words(hocr: str) -> list[tuple[tuple[int, int, int, int], str]]:
    import html
    out = []
    for span in WORD_TEXT.finditer(hocr):
        box = WORD.match(span.group(0))
        if box:
            out.append((tuple(map(int, box.groups())), html.unescape(re.sub(r"<[^>]+>", "", span.group(1))).strip()))
    return out


def _piece_glyph(gray: np.ndarray, box, text: str) -> tuple[np.ndarray, int] | None:
    """The picture of the glyph that may be a piece in a move word, and its place in ``text``; None for a word
    that cannot be a move, or whose glyphs do not stand apart (the number's digits touching, say)."""
    m = MOVE_WORD.match(text)
    if not m or not m.group(3):
        return None
    x0, y0, x1, y1 = box
    word = gray[y0:y1 + 1, x0:x1 + 1]
    if word.size == 0:
        return None
    glyphs = _glyph_spans(word < INK)
    at = len(m.group(1) or "")
    if len(glyphs) <= at:
        return None
    a, b = glyphs[at]
    rows = np.flatnonzero((word[:, a:b] < INK).any(axis=1))
    return word[rows[0]:rows[-1] + 1, a:b], at


def _word_glyphs(gray: np.ndarray, box, text: str) -> list[tuple[np.ndarray, str]] | None:
    """The glyphs of a word that may be (or hold) a move, one with a digit or a figurine and short: each one's
    picture, and the character its shape alone shows ("." or "-", which the network mixes up once stretched to
    its square, unless it sees a comma), or ""."""
    if len(text) > 14 or not any(ch.isdigit() or ch in FIGURINES for ch in text):
        return None
    x0, y0, x1, y1 = box
    word = gray[y0:y1 + 1, x0:x1 + 1]
    if word.size == 0:
        return None
    height, glyphs = word.shape[0], []
    for a, b in _glyph_spans(word < INK):
        rows = np.flatnonzero((word[:, a:b] < INK).any(axis=1))
        top, bottom, tall, wide = rows[0], rows[-1] + 1, rows[-1] + 1 - rows[0], b - a
        shape = ""
        if tall <= DOT * height and len(rows) == tall:  # one stroke: "=" and ":" are two
            if bottom >= 0.6 * height and 0.5 <= wide / tall <= 2:
                shape = "."
            elif wide >= 1.5 * tall and 0.25 * height <= (top + bottom) / 2 <= 0.75 * height:
                shape = "-"
        glyphs.append((word[top:bottom, a:b], shape))
    return glyphs or None


def _notation_reading(chars: list[str], text: str) -> str:
    """The word the glyphs spell, with "c" and "x" small (squares are "c7", captures "x"), except for the piece
    itself, which keeps the case Tesseract gave it (it saw the line: "cxd4", "Cxd4") or is small before a rank."""
    m = MOVE_WORD.match(text)
    piece = len(m.group(1) or "") if m else 0
    out = []
    for i, c in enumerate(chars):
        if c.lower() in "cx":
            if i != piece or i + 1 < len(chars) and chars[i + 1].isdigit():
                c = c.lower()
            elif len(chars) == len(text) and text[i].lower() == c.lower():
                c = text[i]
        out.append(c)
    return "".join(out)


def _corrected(text: str, at: int, figurine: str) -> str:
    """``text`` with the piece at ``at`` written as ``figurine``, and what Tesseract made of the rest of the same
    glyph ("W%c2": ♕ read as two signs) dropped."""
    end = at + 1
    while end < len(text) - 2 and not text[end].isalnum():
        end += 1
    return text[:at] + figurine + text[end:]


def fix_figurines(layer: bytes, hocr: str, gray: np.ndarray, model: GlyphClassifier) -> tuple[bytes, int]:
    """Tesseract's text-only page (``layer``) with the figurines its words should have had: the words come from
    its hOCR (``hocr``, their boxes in pixels of ``gray``, the page it read) and its PDF in the same order.
    Returns the page and how many words changed."""
    words = _hocr_words(hocr)
    found = [(i, glyph) for i, (box, text) in enumerate(words) if (glyph := _piece_glyph(gray, box, text))]
    if not found:
        return layer, 0
    probs = model.probabilities([g for _, (g, _) in found])
    new_text = {}  # index of the hOCR word -> its corrected text
    for (i, (_, at)), p in zip(found, probs):
        best = int(p.argmax())
        char, text = model.classes[best], words[i][1]
        if char in FIGURINES and p[best] >= SURE and text[at] != char:
            new_text[i] = _corrected(text, at, char)
    again = [(i, glyphs) for i, (box, text) in enumerate(words)
             if (glyphs := _word_glyphs(gray, box, new_text.get(i, text)))]
    flat = [g for _, glyphs in again for g, _ in glyphs]
    chars, sure = model.read(flat) if flat else ([], np.zeros(0))
    k = 0
    for i, glyphs in again:
        read, least = [], 1.0
        for _, shape in glyphs:
            char, p = chars[k], float(sure[k])
            k += 1
            if shape and char not in COMMAS:
                char, p = shape, 1.0
            read.append(char)
            least = min(least, p)
        current = new_text.get(i, words[i][1])
        reading = _notation_reading(read, current)
        if least >= WORD_SURE and reading != current and notation.is_notation_only(reading):
            new_text[i] = reading
    if not new_text:
        return layer, 0
    next_word, changed = 0, 0

    def patch(match):
        """The PDF holds the hOCR's words in the same order (one may be missing): walk both together."""
        nonlocal next_word, changed
        try:
            word = bytes.fromhex(match.group(1).decode()).decode("utf-16-be")
        except ValueError:
            return match.group(0)
        stripped = word.strip()
        for i in range(next_word, min(next_word + 3, len(words))):
            if words[i][1] == stripped:
                next_word = i + 1
                if i in new_text:
                    changed += 1
                    new = new_text[i] + word[len(word.rstrip()):]
                    return b"[ <" + new.encode("utf-16-be").hex().upper().encode() + b"> ] TJ"
                break
        return match.group(0)

    import pymupdf
    with pymupdf.open("pdf", layer) as doc:
        page = doc[0]
        for xref in page.get_contents():
            doc.update_stream(xref, TJ.sub(patch, doc.xref_stream(xref)))
        out = doc.tobytes()
    return out, changed
