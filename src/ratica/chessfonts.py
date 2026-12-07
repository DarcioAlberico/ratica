"""Chess fonts in a PDF's text: what their characters really are.

* **Figurine fonts** draw a piece where the text says a letter or a symbol: in ChessBase's SemFig the "N"
  is a knight and "²" is ⩲. Their text is decoded to Unicode (♘, ⩲) so it reads as notation and is never
  taken for mathematics.
* **Publisher text fonts** that keep evaluation signs in private code points (New in Chess: U+E302 is +−).
* **Diagram fonts** set a whole board as rows of glyphs ("t+v+lV*T"): such text is a diagram, not prose.
* **OCR layers**: a PDF whose text came out of a factory OCR (Acrobat ClearScan, FineReader…) has
  unreliable notation; the reader is warned.

Every table was measured on real books: a character that is not in a table passes as it came. The
figurine tables and the OCR markers come from PyBoxEditor (``core/pdf_nativo.py``); the New in Chess one was
read from glyph crops of a NIC book.
"""
import re
from collections import Counter

# ChessBase figurine fonts (SemFigNormal, SemFigBold). The signs after "„" were read from glyph crops of the
# library (Kotronias, Coffeehouse, Barlov, Catalan…): "©" is the equals sign over infinity (compensation, 534
# times), "ƒ" the arrow up (initiative), "‚" the arrow (attack), "÷" infinity, "¹" the segment (better is), "‰"
# the circular arrow (development).
CHESSBASE = {
    "K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "§": "♙",
    "²": "⩲", "³": "⩱", "µ": "∓", "™": "□", "…": "Δ", "„": "⇄",
    "©": "⯹", "ƒ": "↑", "‚": "→", "÷": "∞", "¹": "⌓", "‰": "⟳",
}
# ChessBase "SP" fonts (SPTimeFig, SPAriesFig, FigurineCB TimeSP…), used by Quality Chess: the pieces live in
# ¢£¤¥¦, and the letters are letters, because whole paragraphs are set in these fonts.
CHESSBASE_SP = {
    "¢": "♔", "£": "♕", "¦": "♖", "¥": "♗", "¤": "♘", "§": "♙",
    "©": "⯹", "²": "⩲", "³": "⩱", "µ": "∓", "μ": "∓", "¹": "⌓", "÷": "∞",
    "ƒ": "↑", "‚": "→", "„": "⇄", "…": "Δ", "‡": "⨀", "™": "□", "‘": "⇔", "”": "⊞",
}
# SkakNew-Figurine, from the font's own key table. Its lowercase letters are symbols, except a file letter
# followed by a rank digit, which is a square ("f3" is not "⩲3").
SKAKNEW = {
    "K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "p": "♙", "X": "x",
    "A": "→", "C": "↑", "D": "⨀", "E": "△", "F": "□", "G": "⇗", "H": "⇔", "I": "⊞",
    "J": "✕", "L": "⊥", "M": "⟪", "O": "⟫", "P": "‖", "S": ">", "T": "⨁", "U": "○",
    "V": "⇄", "a": "⧉", "b": "⌓", "c": "±", "d": "⦂", "e": "∓", "f": "⩲", "g": "⩱",
    "h": "+–", "i": "–+", "j": "=", "k": "∞", "l": "—", "m": "#", "n": "⯹", "o": "◪",
    "q": "○-○", "r": "♁", "s": "▚", "t": "↻", "u": "○○", "v": "∟", "x": "✕", "y": "◯",
}
# Any other figurine font: only the capitals are pieces.
FIGURINE = {"K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙"}
# New in Chess text fonts (NICJoannaNova, NICHelvetica…): evaluation signs in private code points, two signs
# shifted from U+2A7x to U+4A7x (they print as ⩱ and ⩲, the text says 䩱 and 䩲), and ⩱ and ⩲ themselves swapped:
# U+2A71 prints the plus over the equals sign (⩲, White is slightly better) and U+2A72 the other way round, in
# both NIC fonts of the Sakaev (31 and 2 glyphs); no other font of the library swaps them.
NEW_IN_CHESS = {
    "": "±", "": "∓", "": "+−", "": "−+", "": "=", "": "=∞",
    "䩱": "⩱", "䩲": "⩲", "⩱": "⩲", "⩲": "⩱",
}

# (part of the font name, table): the first match wins, so the specific names come before "figurine".
_FONT_TABLES = (
    ("semfig", CHESSBASE),
    ("sptimefig", CHESSBASE_SP),
    ("spariesfig", CHESSBASE_SP),
    ("figurinecbtimesp", CHESSBASE_SP),
    ("figurinecbariessp", CHESSBASE_SP),
    ("skaknewfigurine", SKAKNEW),
    ("figurine", FIGURINE),
)
_TEXT_FONT_TABLES = (("nic", NEW_IN_CHESS),)  # matched at the start of the name only

DIAGRAM_NAME = re.compile(r"chess|skak|merida|diagram|schach|echecs|scacchi|ajedrez|xadrez|leipzig|kingdom|linares"
                          r"|nicroest")
_SUBSET = re.compile(r"^[A-Z]{6}\+")
_SQUARE_AFTER = re.compile(r"[1-8]")

# Fonts that only an OCR program writes, and producers whose stamp says the text was recognised.
OCR_FONTS = {"hiddenhorzocr", "hiddenvertocr", "glyphlessfont"}
_CLEARSCAN = re.compile(r"^fd\d+$")
OCR_PRODUCERS = ("paper capture", "clearscan", "finereader", "abbyy", "tesseract", "ocrmypdf", "omnipage",
                 "readiris")


def _key(font: str) -> str:
    return re.sub(r"[^a-z0-9]", "", _SUBSET.sub("", font).lower())


def figurine_table(font: str) -> dict | None:
    key = _key(font)
    return next((table for part, table in _FONT_TABLES if part in key), None)


def is_figurine_font(font: str) -> bool:
    return figurine_table(font) is not None


def is_diagram_font(font: str) -> bool:
    return not is_figurine_font(font) and bool(DIAGRAM_NAME.search(_key(font)))


# A font with no telling name (a Type3 font, "OTS-derived-font") that sets nothing but lone piece letters is a
# figurine font: the book prints "18.♕d6+" as "18." in the text font, "Q" in that font, "d6+" in the text font.
_LONE_PIECE = re.compile(r"^[KQRBNP]$")
MIN_LONE_PIECES = 3


def lone_piece_fonts(spans) -> set[str]:
    """Fonts of ``spans`` ((font, text) pairs) whose every span is one piece letter, at least a few times."""
    pieces, other = Counter(), set()
    for font, text in spans:
        text = text.strip()
        if text:
            if _LONE_PIECE.match(text):
                pieces[font] += 1
            else:
                other.add(font)
    return {f for f, n in pieces.items() if n >= MIN_LONE_PIECES and f not in other and not figurine_table(f)}


def decode(font: str, text: str, figurines=()) -> str:
    """The text of a span as it reads on the page: figurines and evaluation signs as Unicode.

    ``figurines`` are fonts known to be figurine fonts although their name does not say so."""
    key = _key(font)
    table = (figurine_table(font) or (FIGURINE if font in figurines else None)
             or next((t for part, t in _TEXT_FONT_TABLES if key.startswith(part)), None))
    if not table:
        return text
    out = []
    for i, c in enumerate(text):
        square = table is SKAKNEW and "a" <= c <= "h" and _SQUARE_AFTER.match(text, i + 1)
        out.append(c if square else table.get(c, c))
    return "".join(out)


def decode_span(span: dict, figurines=()) -> dict:
    text = decode(span["font"], span["text"], figurines)
    return span if text == span["text"] else {**span, "text": text}


# The coordinates printed along a diagram's edge: "a b c d e f g h", "8 7 6 5 4 3 2 1", or a piece of them.
BOARD_AXIS = re.compile(r"^(?:[a-h](?:\s+[a-h])*|[1-8](?:\s+[1-8])*)$")


def looks_like_board(text: str) -> bool:
    """Diagram-font text: rows of eight squares ("t+v+lV*T", "IiI_.iIi"), and no words."""
    rows = text.split()
    return bool(rows) and sum(len(r) in (8, 9, 10) for r in rows) >= 0.6 * len(rows)


def ocr_layer(fonts, producer: str) -> str | None:
    """Why the PDF's text looks like a factory OCR layer, or None."""
    for font in fonts:
        key = _key(font)
        if key in OCR_FONTS or _CLEARSCAN.match(key):
            return f"font {font}"
    low = (producer or "").lower()
    return next((f"producer {p}" for p in OCR_PRODUCERS if p in low), None)
