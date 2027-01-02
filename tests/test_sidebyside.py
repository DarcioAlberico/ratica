"""The window that shows the book's pages beside those of its translation."""
import os

import pymupdf
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from conftest import write_pages  # noqa: E402
from ratica import gui, service, sidebyside  # noqa: E402
from ratica.docmodel import Block, Book  # noqa: E402
from ratica.sidebyside import Alignment, SideBySideDialog, same_pages  # noqa: E402

TEXTS = ["The bishop pair is strong after Nf3 in this open position.", "The knight belongs in the centre of the board.",
         "Every rook wants an open file before the endgame begins."]
SAID = ["O par de bispos parece muito forte depois de Nf3 nesta abertura.",
        "Todo cavalo deve ficar sempre perto do centro deste tabuleiro.",
        "Cada torre procura uma coluna aberta antes que comece o final."]


@pytest.fixture
def translated(tmp_path, monkeypatch):
    """Translates a book of three pages, in its own layout or typeset anew: (its PDF, the translated one)."""
    def make(**how):
        monkeypatch.setattr(service, "make_translator", lambda *a: lambda text: next(
            out for src, out in zip(TEXTS, SAID) if src[:10] in text).replace("Nf3", "<keep>Nf3</keep>"))
        pdf = write_pages(tmp_path / "book.pdf", [[(t, "helv", 11, 90)] for t in TEXTS])
        return pdf, service.translate_pdf(pdf, "pt", server_url="http://x", ocr=False, **how)["pdf"]
    return make


def _window(qtbot, monkeypatch, pdf):
    monkeypatch.setattr(gui, "load_settings", lambda: None)
    w = gui.MainWindow(server_url="http://x")
    qtbot.addWidget(w)
    with qtbot.waitSignal(w.book_opened, timeout=20000):
        w.open_pdf(pdf)
    return w


def _pages(*texts):
    """A PDF with a page for each list of texts."""
    doc = pymupdf.open()
    for lines in texts:
        page = doc.new_page()
        for n, line in enumerate(lines):
            page.insert_text((50, 80 + 100 * n), line)
    return doc


def _aligned(blocks: dict[str, tuple[int, str]], doc) -> Alignment:
    """``blocks``: {id: (page of the book, its translation)}."""
    book = Book("x", "x", [Block(i, "paragraph", i, page) for i, (page, _) in blocks.items()])
    a = Alignment(book, {i: out for i, (_, out) in blocks.items()})
    for n, page in enumerate(doc):
        a.read(n, page)
    a.settle()
    return a


def test_a_translation_in_the_books_layout_is_shown_page_for_page(qtbot, translated, monkeypatch):
    pdf, _ = translated()
    w = _window(qtbot, monkeypatch, pdf)
    w.set_target("en")
    assert not w.compare_button.isEnabled()  # nothing was made in this language
    w.set_source("en")
    w.set_target("pt")
    assert w.compare_button.isEnabled()
    w.compare_button.click()
    d = w.comparison
    assert d.same and not d.previous_button.isEnabled()
    d.next_button.click()
    assert (d.page.value(), d.left.shown, d.right.shown) == (2, [1], [1])
    d.page.setValue(3)
    assert d.right.shown == [2] and not d.next_button.isEnabled()
    d.reject()
    assert d.original.is_closed and d.translated.is_closed  # the book can be written again


def test_the_two_pages_scroll_together(qtbot, translated, monkeypatch):
    w = _window(qtbot, monkeypatch, translated()[0])
    w.set_target("pt")
    w.compare_button.click()
    left, right = (v.verticalScrollBar() for v in (w.comparison.left, w.comparison.right))
    qtbot.waitUntil(lambda: left.maximum() > 20)
    left.setValue(left.maximum())
    assert right.value() >= right.maximum() - 1
    right.setValue(0)
    assert left.value() <= 1
    w.comparison.reject()


def test_a_book_typeset_anew_shows_where_the_text_of_the_page_went(qtbot, translated, monkeypatch):
    w = _window(qtbot, monkeypatch, translated(reflow_pdf=True)[0])
    w.set_target("pt")
    w.compare_button.click()
    d = w.comparison
    qtbot.waitUntil(lambda: not d.reading.isActive())
    assert not d.same and d.alignment.known == [1, 2, 3]
    tops = [d.alignment.pages(n)[1] for n in (1, 2, 3)]
    assert tops == sorted(set(tops))  # one under the other on the one page
    d.page.setValue(3)
    assert d.right.shown == [0] and d.right.top == tops[2] and "page 1" in d.note.text()
    d.reject()


def test_closing_while_the_new_pdf_is_read_stops_the_reading(qtbot, translated, monkeypatch):
    monkeypatch.setattr(sidebyside, "STEP", 0)  # no page is read at a turn: it never ends
    w = _window(qtbot, monkeypatch, translated(reflow_pdf=True)[0])
    w.set_target("pt")
    w.compare_button.click()
    d = w.comparison
    assert "Looking" in d.note.text()
    d.reject()
    assert not d.reading.isActive()


def test_a_damaged_translation_is_told(qtbot, translated, monkeypatch):
    pdf, made = translated()
    w = _window(qtbot, monkeypatch, pdf)
    w.set_target("pt")
    made.write_bytes(b"not a pdf")
    told = []
    monkeypatch.setattr(gui.QMessageBox, "warning", lambda *a: told.append(a[2]))
    w.compare_button.click()
    assert len(told) == 1 and "cannot be opened" in told[0]


def test_a_page_goes_to_all_the_pages_its_text_takes():
    a = _aligned({"a": (1, SAID[0]), "b": (1, SAID[1]), "c": (3, SAID[2])}, _pages([SAID[0]], [SAID[1], SAID[2]]))
    assert a.pages(1)[0] == [0, 1]
    assert a.pages(2)[0] == [1]  # a picture: between the pages around it
    assert a.pages(3)[0] == [1] and a.pages(4)[0] == [1]


def test_a_text_that_comes_twice_or_out_of_its_place_tells_nothing():
    """A running header is on every page; a phrase quoted in the index stands far from its place."""
    header = "Capítulo primeiro sobre finais complicados"
    a = _aligned({"h": (1, header), "q": (1, SAID[2]), "a": (1, SAID[0]), "b": (2, SAID[1])},
                 _pages([header, SAID[0]], [header, SAID[1]], [SAID[2]]))
    assert a.found[1][0][0] == a.found[1][1][0] == 0 and a.found[2][0][0] == 1


def test_a_text_left_as_it_was_and_a_line_of_moves_are_found_too():
    moves = "1. d4 Cf6 2. c4 e6 3. Cc3 Bb4"
    book = Book("x", "x", [Block("a", "paragraph", TEXTS[1], 1), Block("b", "paragraph", "1. d4 Nf6 2. c4 e6 3. Nc3 Bb4", 2)])
    a = Alignment(book, {})
    for n, page in enumerate(_pages([TEXTS[1]], [moves])):
        a.read(n, page)
    a.settle()
    assert a.pages(1)[0] == [0] and a.pages(2)[0] == [1]  # the letters of the pieces may differ


def test_a_book_found_nowhere_has_no_places():
    a = _aligned({"a": (1, SAID[0])}, _pages(["outra coisa"]))
    assert a.known == []


def test_the_pages_are_the_same_only_in_number_and_size():
    one, two = _pages(["a"], ["b"]), _pages(["c"], ["d"])
    assert same_pages(one, two) and not same_pages(one, _pages(["a"]))
    wide = pymupdf.open()
    for _ in range(2):
        wide.new_page(width=800, height=600)
    assert not same_pages(one, wide)
