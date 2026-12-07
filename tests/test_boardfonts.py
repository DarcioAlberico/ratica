import re
import zipfile

import pymupdf
import pytest

from ratica import boardfonts, chessfonts, positions
from ratica.docmodel import Block, Book, Part
from ratica.extract import extract
from ratica.render import write_epub, write_pdf

# A board in Marroquin's layout, rank 8 first; Courier plays the diagram font (every glyph as wide as a square).
BOARD = ["t+v+lV*T", "+oWm+oOo", "o+*+oM*+", "+bO*N*+*", "*+*+*B*+", "+*N*+*+*", "pPp+qPpP", "R*+r+*K*"]
FEN = "r1b1kb1r/1pqn1ppp/p3pn2/1Bp1N3/5B2/2N5/PPP1QPPP/R2R2K1"


def _board_page(rows, files="abcdefgh", size=14):
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    for i, row in enumerate(rows):
        page.insert_text((72, 150 + size * i), row, fontname="cour", fontsize=size)
        page.insert_text((60, 150 + size * i), str(8 - i), fontname="helv", fontsize=8)
    width = pymupdf.get_text_length("x", fontname="cour", fontsize=size)
    for k, letter in enumerate(files):
        page.insert_text((72 + width * (k + 0.3), 150 + size * 8), letter, fontname="helv", fontsize=8)
    return doc, page


def test_the_position_of_a_board_set_in_a_font_is_read_square_by_square():
    _, page = _board_page(BOARD)
    assert positions.read(page, pymupdf.Rect(50, 130, 200, 270)) == (FEN, "")


def test_a_puzzle_number_above_the_board_stays_with_it():
    _, page = _board_page(BOARD)
    page.insert_text((100, 128), "1327", fontname="hebo", fontsize=12)
    assert positions.read(page, pymupdf.Rect(50, 112, 200, 270)) == (FEN, "1327")


def test_a_board_seen_from_blacks_side_is_turned_round():
    _, page = _board_page(BOARD, files="hgfedcba")
    flipped = positions.read(page, pymupdf.Rect(50, 130, 200, 270)).placement
    assert flipped == "/".join(rank[::-1] for rank in FEN.split("/")[::-1])


@pytest.mark.parametrize("rows", [
    # SkakNew (CT-Art): K Q R B N P on light squares, J L S A M O on dark ones; 0 and Z are empty
    ["0Z0lnZkZ", "Z0Z0Spop", "0Z0Z0Z0Z", "Z0ZrZ0L0", "0Z0A0Z0Z", "Z0Z0Z0Z0", "0Z0Z0Z0Z", "Z0Z0Z0Z0"],
])
def test_other_diagram_font_layouts_are_read_too(rows):
    _, page = _board_page(rows)
    assert positions.read(page, pymupdf.Rect(50, 130, 200, 270)).placement == "3qn1k1/4Rppp/8/3r2Q1/3B4/8/8/8"


def test_a_position_read_from_new_in_chess_letters():
    rows = ["TsLdMlSt", "jJjJjJjJ", "._._._._", "_._._._.", "._._._._", "_._._._.", "IiIiIiIi", "rNbQkBnR"]
    _, page = _board_page(rows)
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
    assert positions.read(page, pymupdf.Rect(50, 130, 200, 270)).placement == start


def test_a_board_that_does_not_read_true_keeps_its_picture():
    wrong_colors = ["+t+vl*VT"] + BOARD[1:]  # a rook on a dark square written as on a light one
    _, page = _board_page(wrong_colors)
    assert positions.read(page, pymupdf.Rect(50, 130, 200, 270)) is None
    marked = BOARD[:3] + ["+bO*N*+x"] + BOARD[4:]  # a mark on a square that is not a piece nor empty
    _, page = _board_page(marked)
    assert positions.read(page, pymupdf.Rect(50, 130, 200, 270)) is None


def test_the_rows_of_a_position_in_a_diagram_font():
    assert boardfonts.rows(FEN, coordinates=False) == ['!""""""""#', *(f"${r.replace('*', ' ')}%" for r in BOARD),
                                                       "/(((((((()"]
    with_coordinates = boardfonts.rows(FEN)
    assert with_coordinates[1][0] == chr(0xC7) and with_coordinates[-1] == "/" + "ÈÉÊËÌÍÎÏ" + ")"


def test_a_diagram_font_must_draw_the_whole_board(tmp_path):
    courier = tmp_path / "courier.otf"
    courier.write_bytes(pymupdf.Font("cour").buffer)
    font = boardfonts.load(courier)
    assert font is not None and font.coordinates
    dingbats = tmp_path / "dingbats.otf"
    dingbats.write_bytes(pymupdf.Font("zadb").buffer)
    assert boardfonts.load(dingbats) is None
    assert boardfonts.find(str(courier)).data == font.data


def test_an_installed_symbol_font_answers_for_plain_letters():
    merida = boardfonts.installed().get("Chess Merida")
    if merida is None:
        pytest.skip("Chess Merida is not installed here")
    raw = pymupdf.Font(fontbuffer=merida.read_bytes())
    fixed = pymupdf.Font(fontbuffer=boardfonts.unicode_font(merida.read_bytes()))
    assert not raw.has_glyph(ord("p")) and fixed.has_glyph(ord("p")) and fixed.has_glyph(0xC8)


def _font(tmp_path):
    path = tmp_path / "courier.otf"
    path.write_bytes(pymupdf.Font("cour").buffer)
    return boardfonts.load(path)


def _book_with_a_diagram(tmp_path):
    png = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, 200, 200), False)
    png.set_rect(png.irect, (255,))
    diagram = Block("b2", "diagram", "\n".join(BOARD), 1, image=png.tobytes("png"), image_ext="png", width=180,
                    fen=FEN, board_label="1327", parts=[Part(1, (72, 150, 252, 330))])
    blocks = [Block("b1", "paragraph", "White to move.", 1, parts=[Part(1, (72, 100, 400, 120))]), diagram,
              Block("b3", "paragraph", "Black resigned.", 1, parts=[Part(1, (72, 340, 400, 360))])]
    return Book(str(tmp_path / "b.pdf"), "Book", blocks)


def test_the_epub_draws_a_known_position_in_the_diagram_font(tmp_path):
    book, font = _book_with_a_diagram(tmp_path), _font(tmp_path)
    out = write_epub(book, {}, tmp_path / "b.epub", "pt", board=font)
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        chapters = "".join(z.read(n).decode("utf-8") for n in names if n.endswith(".xhtml"))
    assert not any(n.endswith(".png") for n in names)  # no picture of the board
    assert any(n.endswith(font.file_name) for n in names)  # the font, once
    assert 'class="board"' in chapters and "Çt+v+lV T%" in chapters
    assert '<p class="board-label">1327</p>' in chapters
    pictures = write_epub(book, {}, tmp_path / "p.epub", "pt")
    with zipfile.ZipFile(pictures) as z:
        assert any(n.endswith(".png") for n in z.namelist())
    book.blocks[1].fen = ""  # no position read: the font would be dead weight
    unknown = write_epub(book, {}, tmp_path / "u.epub", "pt", board=font)
    with zipfile.ZipFile(unknown) as z:
        assert not any(n.endswith(font.file_name) for n in z.namelist())
        assert any(n.endswith(".png") for n in z.namelist())


def test_the_reflowed_pdf_draws_a_known_position_in_the_diagram_font(tmp_path):
    book, font = _book_with_a_diagram(tmp_path), _font(tmp_path)
    page = pymupdf.open(write_pdf(book, {}, tmp_path / "b.pdf", "pt", board=font))[0]
    assert page.get_images() == []
    rows = [line for line in page.get_text().splitlines() if re.fullmatch(r"\S.{8}\S", line)]
    assert any("t+v+lV T" in r for r in rows) and any("R +r+ K " in r for r in rows)


def test_extraction_gives_a_diagram_its_position(tmp_path, monkeypatch):
    monkeypatch.setattr(chessfonts, "DIAGRAM_NAME", re.compile("courier"))
    doc, page = _board_page(BOARD)
    page.insert_textbox(pymupdf.Rect(72, 290, 520, 320), "The attack breaks through.", fontname="helv", fontsize=11)
    doc.save(tmp_path / "d.pdf")
    board = next(b for b in extract(tmp_path / "d.pdf").blocks if b.kind == "diagram")
    assert board.fen == FEN and board.image


@pytest.mark.parametrize("before", range(16, 24))
def test_a_board_is_never_cut_by_the_end_of_a_page(tmp_path, before):
    book, font = _book_with_a_diagram(tmp_path), _font(tmp_path)
    filler = [Block(f"f{i}", "paragraph", f"Line {i} of the game.", 1, parts=[Part(1, (72, 100, 400, 120))])
              for i in range(before)]
    book.blocks[:1] = filler
    doc = pymupdf.open(write_pdf(book, {}, tmp_path / "b.pdf", "pt", board=font))
    pages = [n for n, page in enumerate(doc) for line in page.get_text().splitlines()
             if re.fullmatch(r"\S.{8}\S", line)]
    assert len(pages) == 10 and len(set(pages)) == 1
