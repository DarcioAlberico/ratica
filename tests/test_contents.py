"""Tables of contents and indexes: one entry a line, its dots and its page number where the book prints them."""
import re

import pymupdf
import pytest

from ratica.contents import LEADER, TITLE, _placed, contents_pages, drop_tabs, is_prose, trim_tall_lines
from ratica.extract import extract
from ratica.htmltext import text_html
from ratica.layout import _characters, _put_back, write_layout_pdf
from ratica.queue import JobStore, _translate, _translate_entry, translate_book

RIGHT = 400


def dotted_line(page, y, title, number, font="tiro", size=11, x=72):
    """``title ......... number``, the number flush right, its dots 4 pt apart up to it."""
    page.insert_text((x, y), title, fontname=font, fontsize=size)
    end = RIGHT - pymupdf.get_text_length(number, "tiro", size)
    dot = x + pymupdf.get_text_length(title, font, size) + 3
    xs = []
    while dot < end - 4:
        xs.append(dot)
        dot += 4
    for dx in xs:
        page.insert_text((dx, y), ".", fontname=font, fontsize=size)
    page.insert_text((end, y), number, fontname="tiro", fontsize=size)
    return xs


def contents_book(path, entries, title="Contents"):
    doc = pymupdf.open()
    page = doc.new_page(width=480, height=680)
    page.insert_text((72, 80), title, fontname="tibo", fontsize=20)
    for i, (text, number) in enumerate(entries):
        dotted_line(page, 120 + 18 * i, text, number)
    doc.save(path)
    return path


ENTRIES = [("Preface", "7"), ("Doubled pawns, part one", "77"), ("Index of names", "261"), ("Bibliography", "263")]


def numbers(page):
    """{page number: (right edge, baseline)}"""
    return {w[4].strip("."): (round(w[2]), round(w[3])) for w in page.get_text("words")
            if re.fullmatch(r"\.*\d{1,3}", w[4])}


@pytest.mark.parametrize("text, dots", [
    ("Preface.........7", "........."), ("Preface . . . . . . 7", ". . . . . ."), ("Preface ………… 7", "…………"),
    ("A Dream Come True... ....... 38", "......."),
    ("Semmering 1926 . . 291", ". ."), ("And so on...", None), ("1...Nf6 2.c4", None), ("He resigned....", None),
])
def test_a_row_of_dots_is_told_from_an_ellipsis(text, dots):
    found = LEADER.search(text)
    assert (found and found.group("dots")) == dots


@pytest.mark.parametrize("text", ["Contents", "Table of Contents", "Index of games", "Name Index", "ÍNDICE", "Sumario",
                                  "Inhaltsverzeichnis", "Содержание", "Оглавление"])
def test_titles_of_contents_and_indexes(text):
    assert TITLE.match(text)


@pytest.mark.parametrize("text", ["The contents of this book are new.", "Chapter 1", "Indexed games of the match with Black"])
def test_other_lines_are_no_such_title(text):
    assert not TITLE.match(text)


def test_only_the_title_of_an_entry_is_translated(tmp_path):
    book = extract(contents_book(tmp_path / "c.pdf", ENTRIES))
    assert book.contents_pages == {1}
    assert [b.text for b in book.blocks if b.translatable] == ["Contents", *(t for t, _ in ENTRIES)]
    assert all(b.parts[0].leader for b in book.blocks if b.translatable and b.text != "Contents")


def test_the_page_numbers_and_the_dots_stay_in_place_with_a_longer_and_a_shorter_title(tmp_path):
    src = contents_book(tmp_path / "c.pdf", ENTRIES)
    book = extract(src)
    tr = {"Contents": "Conteúdo", "Preface": "Prefácio do autor deste livro", "Doubled pawns, part one": "Peões I",
          "Index of names": "Índice de nomes", "Bibliography": "Bibliografia"}
    out = pymupdf.open(write_layout_pdf(book, {b.id: tr.get(b.text, b.text) for b in book.blocks},
                                        tmp_path / "o.pdf"))[0]
    before, after = pymupdf.open(src)[0], out
    assert numbers(after) == numbers(before)
    text = after.get_text()
    assert "Prefácio do autor deste livro" in text and "Doubled" not in text
    for title, row in (("Prefácio do autor deste livro", 0), ("Peões I", 1)):
        y = 120 + 18 * row
        end = after.search_for(title)[0].x1
        dots = sorted(c["bbox"][0] for b in after.get_text("rawdict")["blocks"] for l in b["lines"] for s in l["spans"]
                      for c in s["chars"] if c["c"] == "." and abs(c["origin"][1] - y) < 1)
        assert end <= dots[0] < end + 10  # they start right after the title …
        assert all(abs(b - a - 4) < 0.6 for a, b in zip(dots, dots[1:]))  # … in step, with no hole


def test_dots_printed_twice_are_counted_once(tmp_path):
    """Some PDFs draw the row over itself a hair further on: its step came out near nothing, its new dots in millions."""
    doc = pymupdf.open(contents_book(tmp_path / "c.pdf", ENTRIES))
    dotted_line(doc[0], 120, "Preface", "7", x=72.01)
    doc.save(tmp_path / "d.pdf")
    leaders = [b.parts[0].leader for b in extract(tmp_path / "d.pdf").blocks if b.parts and b.parts[0].leader]
    assert len(leaders) >= len(ENTRIES) and all(abs(l.pitch - 4) < 0.1 for l in leaders)


def test_dots_do_not_make_the_font_of_a_table_of_contents_one_of_symbols(tmp_path):
    """Set in a font the rest of the book does not use, its dots outnumber its letters."""
    doc = pymupdf.open(contents_book(tmp_path / "c.pdf", ENTRIES))
    text = " ".join(s["text"] for b in doc[0].get_text("dict")["blocks"] for l in b["lines"] for s in l["spans"]
                    if s["font"].endswith("Roman"))
    assert text.count(".") > sum(c.isalnum() for c in text)
    assert "formula" not in {b.kind for b in extract(tmp_path / "c.pdf").blocks}


def rows_of(page, rows, x=72, size=11, font="tiro"):
    page.insert_textbox(pymupdf.Rect(x, 110, 470, 400), "\n".join(rows), fontname=font, fontsize=size, lineheight=1.3)


def test_entries_without_dots_are_not_joined_into_a_paragraph(tmp_path):
    rows = ["Title Page", "Key to Symbols Used & Bibliography 4", "Acknowledgements 5", "Preface 7"]
    doc = pymupdf.open()
    page = doc.new_page(width=480, height=680)
    page.insert_text((72, 80), "Contents", fontname="tibo", fontsize=20)
    rows_of(page, rows)
    doc.save(tmp_path / "c.pdf")
    assert [b.text for b in extract(tmp_path / "c.pdf").blocks] == ["Contents", *rows]


def test_a_title_too_long_for_its_line_is_one_entry(tmp_path):
    rows = ["5.1 Queen Against Two Rooks 234", "5.2 Queen Against Rook and Minor", "Piece 248",
            "5.3 Rook Against Minor Piece 262"]
    doc = pymupdf.open()
    page = doc.new_page(width=480, height=680)
    page.insert_text((72, 80), "Contents", fontname="tibo", fontsize=20)
    rows_of(page, rows)
    doc.save(tmp_path / "c.pdf")
    assert [b.text for b in extract(tmp_path / "c.pdf").blocks][1:] == [rows[0], f"{rows[1]} {rows[2]}", rows[3]]


def test_a_long_title_is_not_joined_to_the_chapter_below_it(tmp_path):
    """The longest title of its column ends where the column does: the next row has its own "Chapter 3" before it."""
    doc = pymupdf.open()
    page = doc.new_page(width=480, height=680)
    page.insert_text((72, 80), "Contents", fontname="tibo", fontsize=20)
    titles = ["Passed pawns", "A pawn majority in a certain area of the board", "Weak pawns", "Pawn breaks"]
    page.insert_textbox(pymupdf.Rect(72, 110, 140, 400), "\n".join(f"Chapter {i}" for i in range(1, 5)),
                        fontname="tibo", fontsize=11, lineheight=1.3)
    rows_of(page, titles, x=145)
    doc.save(tmp_path / "c.pdf")
    texts = [b.text for b in extract(tmp_path / "c.pdf").blocks]
    assert [t for t in texts if t in titles] == titles


def test_a_page_number_does_not_run_on_into_the_next_title(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page(width=480, height=680)
    page.insert_text((72, 70), "Contents", fontname="tibo", fontsize=20)
    rows = [("Level 1 Exercises", "27"), ("Level 2 Exercises", "89"), ("Level 1 Solutions", "199"),
            ("Level 2 Solutions", "241")]
    for i, (title, number) in enumerate(rows):
        page.insert_text((72, 100 + 14.4 * i), title, fontname="tiro", fontsize=12)
        page.insert_text((382, 100 + 14.4 * i), number, fontname="tiro", fontsize=12)
    doc.save(tmp_path / "c.pdf")
    assert [b.text for b in extract(tmp_path / "c.pdf").blocks if b.translatable] == [
        "Contents", *(t for t, _ in rows)]


def test_the_page_after_one_of_contents_goes_on_with_it(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 80), "Index of names", fontname="tibo", fontsize=20)
    for _ in range(2):
        for i in range(10):
            page.insert_text((72, 120 + 16 * i), f"Player number {i}", fontname="tiro", fontsize=11)
            page.insert_text((400, 120 + 16 * i), str(20 + i), fontname="tiro", fontsize=11)
        page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(72, 72, 400, 300), "White moves the rook and wins the pawn. " * 12, fontsize=11)
    assert contents_pages([p.get_text("dict") for p in doc]) == {1, 2}


def test_dots_that_lead_to_no_page_number_do_not_make_a_page_of_contents(tmp_path):
    """The pieces' letters in several languages, and the ranks of scanned boards."""
    doc = pymupdf.open()
    page = doc.new_page()
    for i, (a, b) in enumerate([("English", "K Q R B"), ("French", "R D T F"), ("Spanish", "R D T A"), ("German", "K D T L"),
                                ("Dutch", "K D T L")]):
        page.insert_text((72, 100 + 16 * i), f"{a} ............ {b}", fontname="tiro", fontsize=11)
    for i in range(8):
        page.insert_text((72, 250 + 16 * i), "8 8 8", fontname="tiro", fontsize=11)
    assert contents_pages([page.get_text("dict")]) == set()


def test_a_joiner_before_the_page_number_is_no_text():
    line = lambda y, t: {"bbox": (72, y, 400, y + 11), "spans": [{"text": t}]}
    page = {"height": 680, "blocks": [{"lines": [line(100 + 16 * i, f"Game {i} . . . . . . . . \u20601{i}") for i in range(5)]}]}
    assert contents_pages([page]) == {1}


def test_the_line_under_a_link_gets_the_length_of_its_translation(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "How to work with this book", fontname="tibo", fontsize=11)
    width = pymupdf.get_text_length("How to work with this book", "tibo", 11)
    page.draw_rect(pymupdf.Rect(72, 101.5, 72 + width, 102.2), color=None, fill=(0, 0, 1))
    page.draw_line((50, 200), (500, 200))  # a rule of the page stays
    doc.save(tmp_path / "u.pdf")
    book = extract(tmp_path / "u.pdf")
    out = pymupdf.open(write_layout_pdf(book, {book.blocks[0].id: "Como usar"}, tmp_path / "o.pdf"))[0]
    lines = sorted(d["rect"].x1 for d in out.get_drawings())
    assert len(lines) == 2 and lines[1] >= 500
    assert abs(lines[0] - out.search_for("Como usar")[0].x1) < 1


def test_labels_of_contents_have_the_page_as_context_but_no_limit(tmp_path):
    book = extract(contents_book(tmp_path / "c.pdf", [("Chapter 1", "7"), ("Set 5", "9"), ("Preface", "11"), ("Notes", "12")]))
    asked = {}

    def translate(text, context=None, tight=True):
        asked[text] = (bool(context), tight)
        return text + "x"

    translate.accepts_context = translate.accepts_tight = True
    translate_book(book, JobStore(tmp_path / "j.sqlite"), translate)
    assert asked["Set 5"] == (True, False)


def test_one_long_title_does_not_make_the_others_small(tmp_path):
    entries = [(f"Title {w}", str(i + 5)) for i, w in enumerate("one two three four five six seven".split())]
    book = extract(contents_book(tmp_path / "c.pdf", entries))
    tr = {b.id: ("Um título bastante comprido que não cabe inteiro na linha que o livro lhe deu nesta página, de todo"
                 if b.text == "Title one" else b.text.replace("Title", "Título")) for b in book.blocks}
    out = pymupdf.open(write_layout_pdf(book, tr, tmp_path / "o.pdf"))[0]
    sizes = {s["text"]: s["size"] for b in out.get_text("dict")["blocks"] for l in b["lines"] for s in l["spans"]
             if s["text"].startswith("Título")}
    assert len(sizes) == 6 and min(sizes.values()) > 10.9


@pytest.mark.parametrize("src, reply, want", [
    ("KNIGHT FORK", "Garfo de cavalo", "GARFO DE CAVALO"),  # the entries around it are in capitals
    ("Game 5. L. Portisch", "Partida nº 5. L. Portisch", "Partida 5. L. Portisch"),
    ("Game No. 5", "Partida nº 5", "Partida nº 5"),
])
def test_an_entry_keeps_the_form_of_those_around_it(src, reply, want):
    assert _translate_entry(src, lambda text: reply, ()) == (want, "done", "")


def test_an_entry_in_capitals_taken_for_a_name_is_asked_again_in_small_letters():
    asked = []

    def translate(text):
        asked.append(text)
        return "Afogamento" if text == "Stalemate" else text

    assert _translate_entry("STALEMATE", translate, ())[0] == "AFOGAMENTO"
    assert asked[-1] == "Stalemate"


def test_the_number_before_a_dash_is_not_sent():
    assert _translate("1- El tablero", {"El tablero": "O tabuleiro"}.__getitem__, ())[0] == "1- O tabuleiro"


def test_the_chapter_before_a_colon_keeps_its_bold():
    assert text_html("Capítulo 1: Os primeiros anos", "b").startswith("<b>Capítulo 1:</b>")


def test_lines_of_a_font_with_a_wrong_height_are_cut_to_their_letters():
    span = {"bbox": (72, 80, 200, 141), "origin": (72, 115), "size": 10, "text": "Title"}
    content = {"blocks": [{"lines": [{"bbox": (72, 80, 200, 141), "spans": [span]}]}]}
    trim_tall_lines(content)
    assert content["blocks"][0]["lines"][0]["bbox"] == (72, 105, 200, 118)


def test_what_goes_with_the_line_beside_it_is_written_again():
    """A font that claims the height of several lines: erasing one takes letters of the next."""
    page = pymupdf.open().new_page()
    page.insert_text((72, 100), "Title", fontname="tiro", fontsize=11)
    page.insert_text((300, 100), "107", fontname="tiro", fontsize=11)
    before = _characters(page)
    page.add_redact_annot(pymupdf.Rect(60, 85, 400, 105), fill=False)
    page.apply_redactions()
    _put_back(page, before, [pymupdf.Rect(70, 88, 110, 104)])
    assert page.get_text().split() == ["107"]
    _put_back(page, before, [pymupdf.Rect(70, 88, 110, 104)])  # what is there is not written over
    assert page.get_text().split() == ["107"]


def test_a_tab_read_as_a_control_character_is_no_symbol():
    span = {"bbox": (72, 90, 480, 102), "origin": (72, 100), "size": 10, "text": "Preface\x08"}
    content = {"blocks": [{"lines": [{"bbox": (72, 90, 480, 102), "spans": [span]}]}]}
    chars = [(c, 72 + 5 * i, 77 + 5 * i, 100) for i, c in enumerate("Preface")] + [("\x08", 107, 480, 100)]
    drop_tabs(content, chars)
    line = content["blocks"][0]["lines"][0]
    assert line["spans"][0]["text"] == "Preface" and line["bbox"][2] == 107


def test_a_page_number_stored_on_its_own_line_is_not_joined_to_the_next_title(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page(width=480, height=680)
    page.insert_text((72, 80), "Contents", fontname="tibo", fontsize=20)
    for i, (title, number) in enumerate([("Knight fork", "11"), ("Skewer", "27"), ("Pins", "41"), ("Pawns", "55")]):
        dotted_line(page, 120 + 13 * i, title, number)
    doc.save(tmp_path / "c.pdf")
    assert [b.text for b in extract(tmp_path / "c.pdf").blocks if b.translatable] == [
        "Contents", "Knight fork", "Skewer", "Pins", "Pawns"]


def test_rows_of_dots_that_run_to_the_edge_are_no_paragraph():
    span = lambda t, **more: {"text": t, "font": "F", "size": 10, **more}
    rows = [{"text": f"Title{i}", "bbox": (45, 100 + 13 * i, 429, 110 + 13 * i),
             "spans": [span("Title", leader=object()), span(str(i))]} for i in range(5)]
    assert not is_prose(rows, 429)


def test_a_dot_drawn_with_its_space_stands_where_the_space_does():
    assert _placed([("e", 90, 95, 100), (" ", 95, 97.5, 100), (".", 97.5, 97.5, 100)])[-1] == (".", 95, 97.5, 100)
