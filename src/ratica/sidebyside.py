"""The window that shows each page of the book beside its translation.

A PDF in the book's own layout has the same pages, which scroll together. One typeset anew (``--reflow``, and every
scanned book) has others: where the text of a page went is told by the translations saved in the job, whose words are
looked for in the new PDF (``Alignment``). That takes no mark in the file, so books translated before are shown too.
"""
import re
import time
from bisect import bisect_left, bisect_right
from collections import defaultdict

import pymupdf
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSpinBox, QSplitter, QVBoxLayout,
                               QWidget)

from .corrections import page_picture
from .docmodel import Book
from .i18n import number, tr

# Words of four letters or more, and the squares of the moves. The piece of a move may be written in another notation,
# and the prepositions are joined to their articles after the translation: neither counts.
WORD = re.compile(r"[^\W\d_]{4,}|[a-h][1-8]")
RUN = 4  # words in a row that tell a place, if they come only once in the book
MOST_PAGES = 4  # of the new PDF shown for one of the book
GAP = 8  # pixels between two pages, one under the other
STEP = 0.025  # seconds of reading the new PDF before the window gets its turn


def same_pages(a, b) -> bool:
    """The two documents have the same pages, one for one: the translation kept the layout."""
    return len(a) == len(b) and all(
        abs(p.rect.width - q.rect.width) < 1 and abs(p.rect.height - q.rect.height) < 1
        for p, q in ((a[n], b[n]) for n in {0, len(a) // 2, len(a) - 1}))


def _runs(words: list[str]):
    return (tuple(words[n:n + RUN]) for n in range(len(words) - RUN + 1))


class Alignment:
    """Where the text of each page of ``book`` is in the new PDF. ``read`` is given its pages one by one, then
    ``settle`` is called."""

    def __init__(self, book: Book, translations: dict[str, str]):
        self.book, self.translations = book, translations
        self.words: list[str] = []
        self.places: list[tuple[int, float]] = []  # of each word: its page, 0-based, and how far down it
        self.found: dict[int, tuple[tuple[int, float], tuple[int, float]]] = {}  # page of the book: first, last place
        self.known: list[int] = []  # the pages ``found`` has, in order

    def read(self, pno: int, page):
        for word in page.get_text("words", sort=False):
            for letters in WORD.findall(word[4].lower()):
                self.words.append(letters)
                self.places.append((pno, word[1] / page.rect.height))

    def settle(self):
        once = {}
        for n, run in enumerate(_runs(self.words)):
            once[run] = None if run in once else n
        pairs = []  # (page of the book, number of a word of the new PDF), in the book's order
        for b in self.book.blocks:
            text = self.translations.get(b.id) or b.text  # what has no translation is printed as it was
            at = [once.get(run) for run in _runs(WORD.findall(text.lower()))]
            pairs += [(b.page, n) for n in at if n is not None]
        places = defaultdict(list)
        for page, n in _rising(pairs):
            places[page].append(self.places[n])
        self.found = {page: (min(at), max(at)) for page, at in places.items()}
        self.known = sorted(self.found)

    def pages(self, pno: int) -> tuple[list[int], float]:
        """The pages (0-based) of the new PDF with the text of the book's page ``pno`` (1-based), and how far down the
        first of them it starts. A page with no text of its own (a picture) is between its neighbours'."""
        if pno in self.found:
            (first, top), (last, _) = self.found[pno]
        else:
            before, after = bisect_left(self.known, pno) - 1, bisect_right(self.known, pno)
            first, top = self.found[self.known[before]][1] if before >= 0 else (0, 0.0)
            last = self.found[self.known[after]][0][0] if after < len(self.known) else first
        return list(range(first, min(max(last, first), first + MOST_PAGES - 1) + 1)), top


def _rising(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The longest run of ``pairs`` whose second numbers only grow: a phrase found far from its place is left out."""
    ends, at, back = [], [], []  # of the best run of each length: its last number, and where it is in ``pairs``
    for i, (_, n) in enumerate(pairs):
        k = bisect_left(ends, n)
        back.append(at[k - 1] if k else None)
        ends[k:k + 1], at[k:k + 1] = [n], [i]
    out, i = [], at[-1] if at else None
    while i is not None:
        out.append(pairs[i])
        i = back[i]
    return out[::-1]


class PagesView(QScrollArea):
    """Pages of a PDF, one under the other, as wide as the view."""

    def __init__(self, doc, name: str):
        super().__init__()
        self.doc = doc
        self.shown: list[int] = []
        self.top = 0.0
        self.pictures: list[QPixmap] = []
        self.sheet = QWidget()
        self.labels: list[QLabel] = []
        self.setWidget(self.sheet)
        self.setAccessibleName(name)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)

    def show_pages(self, pages: list[int], top: float = 0.0):
        """Show ``pages`` (0-based), scrolled ``top`` of the first one's height down."""
        if pages != self.shown:
            self.shown, self.pictures = pages, [page_picture(self.doc[n]) for n in pages]
        self.top = top
        self._fit()

    def _fit(self):
        width, y, first = max(self.viewport().width(), 50), 0, 0
        for label in self.labels:
            label.hide()
        while len(self.labels) < len(self.pictures):
            self.labels.append(QLabel(self.sheet))
        for label, picture in zip(self.labels, self.pictures):
            fitted = picture.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)
            label.setPixmap(fitted)
            label.setGeometry(0, y, width, fitted.height())
            label.show()
            first = first or fitted.height()
            y += fitted.height() + GAP
        self.sheet.resize(width, max(y - GAP, 0))
        self.verticalScrollBar().setValue(int(self.top * first) - GAP)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()


class SideBySideDialog(QDialog):
    """The pages of ``book`` beside those of ``translated``, the PDF made of it with ``translations``. Raises what
    PyMuPDF does when one of the files cannot be opened."""

    def __init__(self, book: Book, translated, translations: dict[str, str], parent=None):
        super().__init__(parent)
        self.original = pymupdf.open(book.source)
        try:
            self.translated = pymupdf.open(translated)
        except Exception:
            self.original.close()
            raise
        self.setWindowTitle(tr("Original and translation"))
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(1180, 760)
        self.left = PagesView(self.original, tr("Original"))
        self.right = PagesView(self.translated, tr("Translation"))
        split = QSplitter(Qt.Orientation.Horizontal)
        for title, view in ((tr("Original"), self.left), (tr("Translation"), self.right)):
            side = QWidget()
            column = QVBoxLayout(side)
            column.setContentsMargins(0, 0, 0, 0)
            column.addWidget(QLabel(title))
            column.addWidget(view, 1)
            split.addWidget(side)
        split.setSizes([590, 590])
        split.setChildrenCollapsible(False)
        lay = QVBoxLayout(self)
        lay.addWidget(split, 1)
        lay.addLayout(self._bottom_row())
        for keys, step in (("PgDown", 1), ("PgUp", -1)):
            QShortcut(QKeySequence(keys), self, activated=lambda s=step: self.go(s))

        self.alignment: Alignment | None = None
        self.reading = QTimer(self, interval=0)
        self.reading.timeout.connect(self._read_on)
        self.same = same_pages(self.original, self.translated)
        if self.same:
            self._scroll_together()
        else:
            self.alignment, self.to_read = Alignment(book, translations), 0
            self.reading.start()
        self._show_page()

    def _bottom_row(self) -> QHBoxLayout:
        pages = len(self.original)
        self.previous_button, self.next_button = QPushButton(tr("Previous")), QPushButton(tr("Next"))
        self.previous_button.setToolTip(tr("Page Up"))
        self.next_button.setToolTip(tr("Page Down"))
        self.previous_button.clicked.connect(lambda: self.go(-1))
        self.next_button.clicked.connect(lambda: self.go(1))
        self.page = QSpinBox()
        self.page.setRange(1, pages)
        self.page.setKeyboardTracking(False)  # "120" is not pages 1 and 12 first
        self.page.setAccessibleName(tr("Page"))
        self.page.valueChanged.connect(lambda _: self._show_page())
        self.note = QLabel()
        self.close_button = QPushButton(tr("Close"))
        self.close_button.clicked.connect(self.reject)
        row = QHBoxLayout()
        for w in (self.previous_button, QLabel(tr("Page")), self.page,
                  QLabel(tr("of {total}", total=number(pages))), self.next_button):
            row.addWidget(w)
        row.addWidget(self.note, 1)
        row.addWidget(self.close_button)
        for button in (self.previous_button, self.next_button, self.close_button):
            button.setAutoDefault(False)  # Enter in the page's number presses nothing
        return row

    def go(self, step: int):
        self.page.setValue(self.page.value() + step)

    def _show_page(self):
        pno = self.page.value()
        self.previous_button.setEnabled(pno > 1)
        self.next_button.setEnabled(pno < len(self.original))
        self.left.show_pages([pno - 1])
        if self.same:
            self.right.show_pages([pno - 1])
        elif self.reading.isActive():
            self.note.setText(tr("Looking for the page in the translation…"))
        elif not self.alignment.known:
            self.note.setText(tr("The page was not found in the translation."))
            self.right.show_pages([0])
        else:
            pages, top = self.alignment.pages(pno)
            self.right.show_pages(pages, top)
            first, last = number(pages[0] + 1), number(pages[-1] + 1)
            self.note.setText(tr("In the translation: page {n}", n=first) if len(pages) == 1 else
                              tr("In the translation: pages {first} to {last}", first=first, last=last))

    def _read_on(self):
        """Read a few more pages of the new PDF, for ``STEP`` seconds; the window goes on answering between two turns."""
        until = time.monotonic() + STEP
        while self.to_read < len(self.translated) and time.monotonic() < until:
            self.alignment.read(self.to_read, self.translated[self.to_read])
            self.to_read += 1
        if self.to_read == len(self.translated):
            self.reading.stop()
            self.alignment.settle()
            self._show_page()

    def _scroll_together(self):
        """The bars move as one, by their share of the way: the two views may differ by a pixel."""
        bars = self.left.verticalScrollBar(), self.right.verticalScrollBar()

        def follow(of, other):
            share = of.value() / of.maximum() if of.maximum() else 0
            wanted = round(share * other.maximum())
            if abs(other.value() - wanted) > 1:  # else each would answer the other for ever
                other.setValue(wanted)
        for of, other in (bars, bars[::-1]):
            of.valueChanged.connect(lambda _, a=of, b=other: follow(a, b))

    def done(self, result):
        """Every way out comes here; the files are let go, so that the book can be written again."""
        self.reading.stop()
        self.original.close()
        self.translated.close()
        super().done(result)
