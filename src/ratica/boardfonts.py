"""Chess diagrams set in a diagram font (Chess Merida, Leipzig, Cases…) instead of pictures.

A diagram in a font is ten lines of text: a few hundred bytes, against 30 to 70 KB for its picture, and sharp
at any size. The fonts of Armando Marroquin's family (and those made after them) share one layout:

    white pieces   p n b r q k  on a light square,  P N B R Q K  on a dark one
    black pieces   o m v t w l  on a light square,  O M V T W L  on a dark one
    empty squares  space        light,              +            dark
    frame          ! " #  top,  $ %  sides,  / ( )  bottom
    coordinates    À…Ç (0xC0-0xC7) the left side with the ranks 1 to 8, È…Ï (0xC8-0xCF) the bottom with a to h

Ratica does not ship these fonts: it uses the ones installed on the computer, or a font file given by path,
after checking that the font draws every character of that layout. Most of them are old "symbol" fonts whose
characters sit at U+F020-F0FF; ``unicode_font`` gives a copy that answers for the plain ASCII codes too, so
PDF and EPUB readers find the glyphs.
"""

import os
import re
import struct
import sys
from functools import cache
from pathlib import Path

PIECE_CHARS = {"P": "p", "N": "n", "B": "b", "R": "r", "Q": "q", "K": "k",
               "p": "o", "n": "m", "b": "v", "r": "t", "q": "w", "k": "l"}  # FEN letter -> char on a light square
LIGHT, DARK = " ", "+"
TOP, SIDES, BOTTOM = ('!', '"', '#'), ("$", "%"), ("/", "(", ")")
RANKS, FILES = 0xC0, 0xC8  # first character of the coordinates "1" and "a"
NEEDED = "".join(PIECE_CHARS.values()) + "".join(PIECE_CHARS.values()).upper() + DARK + "".join(TOP + SIDES + BOTTOM)
COORDINATES = "".join(chr(c) for c in range(RANKS, FILES + 8))

FONT_EXTENSIONS = (".ttf", ".otf")
NAME_HINT = re.compile(r"chess|merida|leipzig|cases|kingdom|condal|marroquin|magnetic|lucena|diagram", re.I)


def unicode_font(data: bytes) -> bytes:
    """``data`` (a TrueType font) with its symbol cmap (platform 3, encoding 0, characters at U+F020-F0FF)
    turned into a Unicode one for U+0020-00FF. A font that has a Unicode cmap already comes back as it is."""
    b = bytearray(data)
    try:
        count = struct.unpack(">H", b[4:6])[0]
        tables = {bytes(b[12 + 16 * i:16 + 16 * i]): struct.unpack(">I", b[20 + 16 * i:24 + 16 * i])[0]
                  for i in range(count)}
        cmap = tables[b"cmap"]
        records = struct.unpack(">H", b[cmap + 2:cmap + 4])[0]
        found = [struct.unpack(">HHI", b[cmap + 4 + 8 * i:cmap + 12 + 8 * i]) for i in range(records)]
    except (KeyError, struct.error):
        return data
    if any(pid == 3 and eid == 1 for pid, eid, _ in found):
        return data
    for i, (pid, eid, offset) in enumerate(found):
        start = cmap + offset
        if pid != 3 or eid != 0 or struct.unpack(">H", b[start:start + 2])[0] != 4:
            continue
        segments = struct.unpack(">H", b[start + 6:start + 8])[0] // 2
        ends, starts = start + 14, start + 16 + 2 * segments
        deltas, ranges = starts + 2 * segments, starts + 4 * segments
        bounds = [(struct.unpack(">H", b[starts + 2 * k:starts + 2 * k + 2])[0],
                   struct.unpack(">H", b[ends + 2 * k:ends + 2 * k + 2])[0]) for k in range(segments)]
        if not all(0xF000 <= first and last <= 0xF0FF for first, last in bounds if first != 0xFFFF):
            continue  # not only symbol codes: moving them could break the order of the segments
        for k, (first, last) in enumerate(bounds):
            if first == 0xFFFF:
                continue
            struct.pack_into(">H", b, starts + 2 * k, first - 0xF000)
            struct.pack_into(">H", b, ends + 2 * k, last - 0xF000)
            if struct.unpack(">H", b[ranges + 2 * k:ranges + 2 * k + 2])[0] == 0:  # glyph = code + delta
                delta = struct.unpack(">H", b[deltas + 2 * k:deltas + 2 * k + 2])[0]
                struct.pack_into(">H", b, deltas + 2 * k, (delta + 0xF000) & 0xFFFF)
        struct.pack_into(">H", b, cmap + 4 + 8 * i + 2, 1)  # now a Unicode BMP cmap
    return bytes(b)


class BoardFont:
    """A diagram font ready to be embedded: its name, its bytes and whether it draws the coordinates."""

    def __init__(self, name: str, data: bytes, coordinates: bool):
        self.name, self.data, self.coordinates = name, data, coordinates

    @property
    def file_name(self) -> str:
        return "board-" + re.sub(r"[^a-z0-9]+", "-", self.name.lower()).strip("-") + ".ttf"


def load(path) -> BoardFont | None:
    """The font at ``path`` if it draws a whole board in the Marroquin layout, else None."""
    import pymupdf

    try:
        data = unicode_font(Path(path).read_bytes())
        font = pymupdf.Font(fontbuffer=data)
    except (OSError, RuntimeError, ValueError):
        return None
    if any(not font.has_glyph(ord(c)) for c in NEEDED):
        return None
    name = re.sub(r"\s+Regular$", "", font.name).strip() or Path(path).stem
    return BoardFont(name, data, all(font.has_glyph(ord(c)) for c in COORDINATES))


def font_dirs() -> list[Path]:
    """Where the computer keeps its fonts."""
    home = Path.home()
    if sys.platform == "win32":
        dirs = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
                Path(os.environ.get("LOCALAPPDATA", home / "AppData/Local")) / "Microsoft/Windows/Fonts"]
    elif sys.platform == "darwin":
        dirs = [home / "Library/Fonts", Path("/Library/Fonts")]
    else:
        dirs = [home / ".fonts", home / ".local/share/fonts", Path("/usr/share/fonts"), Path("/usr/local/share/fonts")]
    return [d for d in dirs if d.is_dir()]


@cache
def installed() -> dict[str, Path]:
    """The diagram fonts installed on this computer, by name ("Chess Merida": path), sorted by name."""
    found = {}
    for folder in font_dirs():
        for path in folder.rglob("*"):
            if path.suffix.lower() in FONT_EXTENSIONS and NAME_HINT.search(path.stem):
                font = load(path)
                if font and font.name not in found:
                    found[font.name] = path
    return dict(sorted(found.items(), key=lambda kv: kv[0].lower()))


def find(choice: str) -> BoardFont | None:
    """The font chosen by name ("merida", "Chess Leipzig", case and the word "Chess" optional) or by path."""
    if not choice:
        return None
    if Path(choice).suffix.lower() in FONT_EXTENSIONS and Path(choice).is_file():
        return load(choice)
    wanted = re.sub(r"^chess\s*", "", choice.strip().lower())
    for name, path in installed().items():
        if re.sub(r"^chess\s*", "", name.lower()) == wanted:
            return load(path)
    return None


def rows(placement: str, coordinates: bool = True) -> list[str]:
    """The ten lines that draw the position ``placement`` (the first field of a FEN), White at the bottom."""
    lines = [TOP[0] + TOP[1] * 8 + TOP[2]]
    for i, rank_text in enumerate(placement.split("/")):
        rank = 8 - i
        squares: list[str | None] = []
        for c in rank_text:
            squares += [None] * int(c) if c.isdigit() else [c]
        line = ""
        for file, piece in enumerate(squares):
            dark = (file + rank) % 2 == 1  # a1 is dark
            if piece is None:
                line += DARK if dark else LIGHT
            else:
                line += PIECE_CHARS[piece].upper() if dark else PIECE_CHARS[piece]
        lines.append((chr(RANKS + rank - 1) if coordinates else SIDES[0]) + line + SIDES[1])
    bottom = "".join(chr(FILES + f) for f in range(8)) if coordinates else BOTTOM[1] * 8
    lines.append(BOTTOM[0] + bottom + BOTTOM[2])
    return lines


PLACEMENT = re.compile(r"^(?:[KQRBNPkqrbnp1-8]{1,8}/){7}[KQRBNPkqrbnp1-8]{1,8}$")


def is_placement(text: str) -> bool:
    """Whether ``text`` is the board of a FEN: eight ranks of eight squares, at most one king of each side."""
    if not PLACEMENT.match(text):
        return False
    widths = [sum(int(c) if c.isdigit() else 1 for c in rank) for rank in text.split("/")]
    return all(w == 8 for w in widths) and text.count("K") <= 1 and text.count("k") <= 1
