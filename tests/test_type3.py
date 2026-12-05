"""Serif and bold of Type3 fonts, which have no font file: measured on the page, or taken from a neighbour."""
import pymupdf

from ratica.extract import _shapes_beside, _stem_shape


def _l(fontname, gray):
    doc = pymupdf.open()
    page = doc.new_page(width=60, height=60)
    page.insert_text((20, 45), "l", fontname=fontname, fontsize=40, color=(gray, gray, gray))
    return page.get_pixmap(dpi=144, colorspace=pymupdf.csGRAY)


def test_a_gray_letter_is_measured_like_a_black_one():
    assert _stem_shape(_l("tiro", 0.53)) == _stem_shape(_l("tiro", 0)) == (True, False)
    assert _stem_shape(_l("helv", 0.53))[0] is False


def test_a_blank_cut_has_no_shape():
    assert _stem_shape(_l("tiro", 1)) is None


def _line(*spans):
    return {"spans": [{"font": f, "text": t} for f, t in spans]}


def test_a_ligature_font_takes_the_shape_of_the_text_around_it():
    pages = [{"blocks": [{"lines": [_line(("Type3 (41 0 R)", "Chapter "), ("Type3 (355 0 R)", "Th"),
                                          ("Type3 (41 0 R)", "ree")),
                                    _line(("Type3 (118 0 R)", "the "), ("Type3 (327 0 R)", "N"),
                                          ("Type3 (118 0 R)", "f3 move"))]}]}]
    known = {"Type3 (41 0 R)": (True, True), "Type3 (118 0 R)": (True, False)}
    shapes = _shapes_beside(pages, known)
    assert shapes["Type3 (355 0 R)"] == (True, True)
    assert shapes["Type3 (327 0 R)"] == (True, False)
    assert known == {"Type3 (41 0 R)": (True, True), "Type3 (118 0 R)": (True, False)}  # not changed in place
