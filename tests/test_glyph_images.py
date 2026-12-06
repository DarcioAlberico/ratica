import pymupdf
import pytest

from ratica import glyph_images as gi
from ratica.extract import extract
from ratica.layout import write_layout_pdf


def _drawn(text, font="symbol2", size=60):
    """``text`` drawn by a font other than the ones Ratica compares with: gray, dark ink on white."""
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=120)
    page.insert_font(fontname="F", fontbuffer=pymupdf.Font(font).buffer)
    page.insert_text((20, 90), text, fontname="F", fontsize=size)
    return page.get_pixmap(dpi=72, colorspace=pymupdf.csGRAY, clip=pymupdf.Rect(10, 20, 110, 110))


def _ink(pix):
    return gi._Shape(pix.width, pix.height, [1 - v / 255 for row in gi._rows(pix) for v in row])


@pytest.mark.parametrize("drawn, read", [("♔", "♔"), ("♕", "♕"), ("♖", "♖"), ("♗", "♗"), ("♘", "♘"), ("♙", "♙"),
                                         ("♚", "♔"), ("♞", "♘"), ("♝", "♗")])
def test_a_figurine_is_read_from_its_shape_outlined_or_solid(drawn, read):
    assert gi.read_shape(_ink(_drawn(drawn)))[0] == read


def _bars(rows):
    """A small blurred sign, the way a book's JPEG pictures of them look: one string per row."""
    return gi._Shape(len(rows[0]), len(rows), [" .:-=+*#%@".index(c) / 9 for row in rows for c in row])


def test_evaluation_signs_are_read_from_their_bars_even_small_and_blurred():
    plus_over_two_bars = ["    =%.     ", "    =%-.    ", "++++#@@#++++", "++++*%#*++++", "    -*=:    ",
                          "    -#=:    ", "            ", "@@@@@@@@@@@@", "++++++++++++", "            ",
                          "@@@@@@@@@@@@"]
    assert gi.read_shape(_bars(plus_over_two_bars))[0] == "⩲"
    bar_over_plus = ["@@@@@@@@@@@", "           ", "     @     ", "     @     ", "@@@@@@@@@@@", "     @     ",
                     "     @     "]
    assert gi.read_shape(_bars(bar_over_plus))[0] == "∓"
    pale_cross_over_bar = ["     *:     ", "     *:     ", "::::::#+::::", "     *:     ", "     *:     ",
                           "            ", ".@@@@@@@@@@:"]  # Kasparov draws the cross of "±" in gray
    assert gi.read_shape(_bars(pale_cross_over_bar))[0] == "±"


def test_a_shape_like_no_character_stays_a_picture():
    infinity_over_equals = ["  @@@   @@@  ", " @   @ @   @ ", "  @@@   @@@  ", "             ", "@@@@@@@@@@@@@",
                            "             ", "@@@@@@@@@@@@@"]
    assert gi.read_shape(_bars(infinity_over_equals)) is None


def _picture_of(text, height=19):
    """A black 2 x 2 picture shown through a mask of the figurine, as The Real Paul Morphy draws them."""
    pix = _drawn(text)
    mask = pymupdf.Pixmap(pix)
    mask.invert_irect(mask.irect)  # white where the ink is
    black = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 2, 2), False)
    black.clear_with(0)
    return black.tobytes("png"), mask.tobytes("png"), pix.width / pix.height * height


def _line_with_pictures(path, pieces):
    """One line of moves whose figurines are pictures: ("12...", "♘", "f7 13.", "♖", "g1")."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    x, y = 72.0, 100.0
    for k, piece in enumerate(pieces):
        if k % 2:
            image, mask, width = _picture_of(piece, 12)
            page.insert_image(pymupdf.Rect(x, y - 10, x + width, y + 2), stream=image, mask=mask)
            x += width
        else:
            page.insert_text((x, y), piece, fontname="tibo", fontsize=12)
            x += pymupdf.get_text_length(piece, fontname="tibo", fontsize=12)
    page.insert_text((72, 140), "Black wins a pawn and the game, because the knight cannot get back in time.",
                     fontname="tiro", fontsize=12)
    doc.save(path)
    return path


def test_a_figurine_drawn_as_a_picture_goes_back_into_its_move(tmp_path):
    pdf = _line_with_pictures(tmp_path / "m.pdf", ["12...", "♘", "f7 13.", "♖", "g1 ", "♔", "h8"])
    texts = [b.text for b in extract(pdf).blocks]
    assert "12...♘f7 13.♖g1 ♔h8" in texts


def test_the_picture_leaves_the_line_the_translation_rewrites(tmp_path):
    pdf = tmp_path / "s.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    sentence = "After 15.♘e3"
    page.insert_font(fontname="F", fontbuffer=pymupdf.Font("symbol2").buffer)
    page.insert_text((72, 100), "After 15.", fontname="tiro", fontsize=12)
    x = 72 + pymupdf.get_text_length("After 15.", fontname="tiro", fontsize=12)
    page.insert_text((x, 100), "♘", fontname="F", fontsize=12)
    x += pymupdf.Font("symbol2").text_length("♘", fontsize=12)
    page.insert_text((x, 100), "e3", fontname="tiro", fontsize=12)
    x += pymupdf.get_text_length("e3", fontname="tiro", fontsize=12)
    image, mask, width = _picture_of("♗", 12)  # any piece the picture test reads; stands for a sign
    page.insert_image(pymupdf.Rect(x, 90, x + width, 102), stream=image, mask=mask)
    page.insert_text((x + width, 100), " White is better on the queenside.", fontname="tiro", fontsize=12)
    doc.save(pdf)
    book = extract(pdf)
    block = book.blocks[0]
    assert block.text == f"{sentence}♗ White is better on the queenside."
    out = write_layout_pdf(book, {block.id: f"Depois de {sentence}♗ as brancas estão melhor na ala da dama."},
                           tmp_path / "o.pdf")
    assert pymupdf.open(out)[0].get_images() == []


def test_a_line_left_as_it_is_keeps_its_picture(tmp_path):
    pdf = _line_with_pictures(tmp_path / "k.pdf", ["12...", "♘", "f7 13.", "♖", "g1"])
    book = extract(pdf)
    prose = next(b for b in book.blocks if b.text.startswith("Black"))
    out = write_layout_pdf(book, {prose.id: "As pretas ganham um peão e a partida."}, tmp_path / "o.pdf")
    assert len(pymupdf.open(out)[0].get_image_info()) == 2
