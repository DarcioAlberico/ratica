import re

import pymupdf
import pytest

from ratica import chessfonts
from ratica.chessfonts import decode, is_diagram_font, is_figurine_font, looks_like_board, ocr_layer
from ratica.extract import extract


@pytest.mark.parametrize("font, text, expected", [
    ("SemFigNormal", "N", "♘"),
    ("ABCDEF+SemFigBold", "Q", "♕"),
    ("SemFigNormal", "²", "⩲"),  # ChessBase keeps ⩲ in the superscript two
    ("SPTimeFig", "¤", "♘"),  # the SP fonts keep the pieces in ¢£¤¥¦ …
    ("FigurineCB TimeSP", "Black", "Black"),  # … and their letters are letters
    ("SkakNew-Figurine", "f", "⩲"),  # SkakNew's lowercase letters are signs …
    ("SkakNew-Figurine", "Nf3", "♘f3"),  # … except a file letter before a rank: a square
    ("NICJoannaNova-Book", "22.f4, the pawn", "22.f4+−, the pawn"),
    ("NICHelveticaUtf-8-Bold", "♔e8!䩱", "♔e8!⩱"),
    ("TimesNewRomanPSMT", "N", "N"),  # other fonts pass as they came
])
def test_decode(font, text, expected):
    assert decode(font, text) == expected


def test_font_kinds():
    assert is_figurine_font("SemFigNormal") and not is_diagram_font("SemFigNormal")
    assert is_diagram_font("Chess-Merida") and is_diagram_font("SkakNew-Diagram") and is_diagram_font("NICRoest")
    assert not is_diagram_font("TimesNewRomanPSMT") and not is_figurine_font("ArialMT")


def test_board_rows():
    assert looks_like_board("t+v+lV*T\n+oWm+oOo")
    assert looks_like_board("IiI_.iIi IiI_.iIi")  # NIC sets every row twice
    assert not looks_like_board("Black can try to defend with:")


@pytest.mark.parametrize("text, axis", [
    ("a b c d e f g h", True), ("d e f g h", True), ("8 7 6 5 4 3 2 1", True), ("a b", True),
    ("a bad move", False), ("1 9", False), ("e4", False),
])
def test_board_axis(text, axis):
    assert bool(chessfonts.BOARD_AXIS.match(text)) is axis


def test_ocr_layer():
    assert ocr_layer({"FD123"}, "") == "font FD123"
    assert ocr_layer({"Times"}, "ABBYY FineReader 15") == "producer finereader"
    assert ocr_layer({"Times", "SemFigNormal"}, "Adobe InDesign") is None


BOARD = ["t+v+lV*T", "+oWm+oOo", "o+*+oM*+", "+bO*N*+*", "*+*+*B*+", "+*N*+*+*", "pPp+qPpP", "R*+r+*K*"]


def test_board_is_a_diagram_and_its_caption_stays_text(tmp_path, monkeypatch):
    monkeypatch.setattr(chessfonts, "DIAGRAM_NAME", re.compile("times"))  # base-14 fonts only: Times plays the board
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(pymupdf.Rect(72, 100, 520, 130), "Black can try to defend with:", fontname="helv",
                        fontsize=11)
    for i, row in enumerate(BOARD):
        page.insert_text((72, 150 + 14 * i), row, fontname="tiro", fontsize=14)
    page.insert_textbox(pymupdf.Rect(72, 290, 520, 320), "The attack breaks through.", fontname="helv", fontsize=11)
    doc.save(tmp_path / "d.pdf")

    kinds = {b.text.split("\n")[0]: b.kind for b in extract(tmp_path / "d.pdf").blocks}
    assert kinds["Black can try to defend with:"] == "paragraph"
    assert kinds["The attack breaks through."] == "paragraph"
    assert {k for t, k in kinds.items() if t in BOARD} == {"diagram"}


def test_factory_ocr_pdf_gets_a_warning(tmp_path):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 100), "Some text of a scanned book.", fontname="helv", fontsize=11)
    doc.set_metadata({"producer": "ABBYY FineReader 15"})
    doc.save(tmp_path / "s.pdf")
    warnings = extract(tmp_path / "s.pdf").warnings
    assert len(warnings) == 1 and "OCR" in warnings[0]
