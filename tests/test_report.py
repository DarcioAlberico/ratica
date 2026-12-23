import pymupdf

from ratica.docmodel import Block, Book, Part
from ratica.queue import LOST_KEPT
from ratica.report import font_table, write_report


def _pdf(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "White to move and win.", fontname="helv", fontsize=11)
    page.insert_text((72, 130), "After 1.e4 e5 the game is open.", fontname="helv", fontsize=11)
    page.insert_text((72, 160), "Black resigned because of the pin on the long diagonal.", fontname="helv", fontsize=11)
    doc.save(tmp_path / "b.pdf")
    return str(tmp_path / "b.pdf")


def _book(tmp_path):
    part = lambda y: [Part(page=1, rect=(72, y - 10, 400, y + 2))]
    return Book(source=_pdf(tmp_path), title="A chess book", warnings=["the text comes from OCR"], blocks=[
        Block("b0", "paragraph", "White to move and win.", 1, parts=part(100)),
        Block("b1", "paragraph", "After 1.e4 e5 the game is open.", 1, parts=part(130)),
        Block("b2", "formula", "Black resigned because of the pin on the long diagonal.", 1, parts=part(160)),
        Block("b3", "paragraph", "23.axb3 Bc8!?", 1, parts=part(190)),
    ])


def test_the_report_says_where_to_look(tmp_path):
    tr = {"b0": "As brancas jogam e ganham.", "b1": "After 1.e4 e5 the game is open.", "b3": "23.axb3 Bc8!?"}
    statuses = {"b0": "done", "b1": "kept_source", "b3": "done"}
    out = write_report(_book(tmp_path), tr, statuses, {"b1": LOST_KEPT}, tmp_path / "r.html", "pt")
    html = out.read_text(encoding="utf-8")
    assert "No idioma original (1)" in html and LOST_KEPT in html and "After 1.e4 e5" in html
    assert "parecem prosa (1)" in html and "Black resigned" in html  # prose in a formula
    assert "Páginas para olhar (1)" in html and "<figure>" in html and "data:image/png;base64," in html
    assert "As brancas jogam e ganham." in html  # the translation, in the box's tooltip
    assert "the text comes from OCR" in html


def test_a_font_with_unread_private_characters_is_flagged(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Plain words in a plain font.", fontname="helv", fontsize=11)
    page.insert_font(fontname="F9", fontbuffer=pymupdf.Font("notos").buffer)
    page.insert_text((72, 130), " white is better", fontname="F9", fontsize=11)
    rows = {r["font"]: r for r in font_table(doc)}
    assert not rows["Helvetica"]["unknown"]
    assert any(r["unknown"] for name, r in rows.items() if name != "Helvetica")


def test_a_translation_the_page_could_not_take_is_listed(tmp_path):
    from ratica.layout import TOO_SMALL
    tr = {"b0": "As brancas jogam e ganham.", "b1": "Depois de 1.e4 e5 o jogo é aberto.", "b3": "23.axb3 Bc8!?"}
    statuses = {"b0": "done", "b1": "done", "b3": "done"}
    out = write_report(_book(tmp_path), tr, statuses, {}, tmp_path / "r.html", "pt", unplaced={"b1": TOO_SMALL})
    html = out.read_text(encoding="utf-8")
    assert "no original na página (1)" in html and TOO_SMALL in html and "After 1.e4 e5" in html
    assert "Páginas para olhar (1)" in html
    plain = write_report(_book(tmp_path), tr, statuses, {}, tmp_path / "p.html", "pt").read_text(encoding="utf-8")
    assert "no original na página (" not in plain


def test_the_font_table_tells_figurines_diagrams_and_symbols_from_text(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Plain words in a plain font.", fontname="helv", fontsize=11)
    for n, piece in enumerate("QNB"):  # a font with no telling name that sets only lone pieces
        page.insert_text((72, 130 + 20 * n), piece, fontname="cour", fontsize=11)
    page.insert_text((72, 220), "t+v+lV*T IiI_.iIi", fontname="tiro", fontsize=11)  # rows of eight squares
    page.insert_text((72, 250), "= + ( )", fontname="symb", fontsize=11)
    kinds = {r["font"]: r["kind"] for r in font_table(doc)}
    assert kinds == {"Helvetica": "texto", "Courier": "figurinhas", "Times-Roman": "diagrama",
                     "Symbol": "símbolos / fórmula"}
