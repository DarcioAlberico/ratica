"""Fixed corrections made to every translation, after the model: the forms the review of some 200 books put
back each time ("peão de e" → "peão e", "casas brancas" → "casas claras", "renunciaram" → "abandonaram").

The rules are ``assets/postedit/<target>.csv`` (``wrong,right``), the same automatic rules the PGN Tradutor
applies to the pairs, so the book, its PDF and EPUB and its pairs all get them. They match as the PGN Tradutor's
do:

- a rule written in lower case matches any case, and the replacement takes the case of what it replaced
  ("Peão de e" → "Peão e"); a rule with a capital matches only as written;
- a rule never matches part of a word;
- ``@casa@`` stands for any of the 64 squares;
- the longest rule goes first, and what a rule wrote is not touched by the rules after it: a rule that writes what it
  found keeps it from the shorter ones ("desistiram de" is not "abandonaram de").

A translation whose moves would change is left as it was: a rule fixes words, never notation.
"""
from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path

from .notation import tokens

POSTEDIT_DIR = Path(__file__).parent / "assets" / "postedit"
SQUARE = "@casa@"
SQUARES = tuple(f + r for f in "abcdefgh" for r in "12345678")

# The number of a game or problem: "Partida No. 5", "N. 12", "Partida Não. 3", "#7" → "nº 5" (Brazilian form). After
# the end of a sentence "Não." is an answer ("14...d5? Não. 15.Cxd5").
_NUMBER = re.compile(r"(?<![\w#])(?:N[oº]\.|[Nn]\.|(?<=[a-zí] )Não\.|n\.º|nº\.)\s?(?=\d)")
_OPENS = re.compile(r"(?:^|[.!?)]\s+)$")  # a sentence starts here: "Nº", else "nº"
_GAME_HASH = re.compile(r"\b(Partida|Problema|Exercício|Diagrama|Estudo)\s?#\s?(?=\d)")


@lru_cache(maxsize=None)
def rules(target: str) -> tuple[tuple[str, str], ...]:
    """The rules for ``target``, ``@casa@`` spelled out, longest first (file order between equals)."""
    path = POSTEDIT_DIR / f"{target}.csv"
    if not path.exists():
        return ()
    out = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            wrong, right = r["wrong"], r["right"]
            if not wrong:
                continue
            if SQUARE in wrong:
                out += [(wrong.replace(SQUARE, s), right.replace(SQUARE, s)) for s in SQUARES]
            else:
                out.append((wrong, right))
    order = sorted(range(len(out)), key=lambda i: (-len(out[i][0]), i))
    return tuple(out[i] for i in order)


def _word(c: str) -> bool:
    return c.isalnum() or c == "_"


@lru_cache(maxsize=None)
def _pattern(wrong: str) -> re.Pattern:
    return re.compile(re.escape(wrong), re.IGNORECASE if wrong == wrong.lower() else 0)


def _matches(text: str, wrong: str) -> list[tuple[int, int]]:
    if (wrong if wrong != wrong.lower() else wrong.lower()) not in (text if wrong != wrong.lower() else text.lower()):
        return []
    out, pos, pattern = [], 0, _pattern(wrong)
    while (m := pattern.search(text, pos)) is not None:
        a, b = m.span()
        if _inside_word(text, wrong, a, b):
            pos = a + 1  # inside a word: look again just after its start
            continue
        out.append((a, b))
        pos = b if b > a else a + 1
    return out


def _inside_word(text: str, wrong: str, a: int, b: int) -> bool:
    """The match ``a:b`` of ``wrong`` in ``text`` goes on into a word there, before it or after it."""
    return ((_word(wrong[0]) and a > 0 and _word(text[a - 1]))
            or (_word(wrong[-1]) and b < len(text) and _word(text[b])))


def _cased(found: str, right: str) -> str:
    letters = [c for c in found if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        return right.upper()
    if letters and letters[0].isupper():
        return right[:1].upper() + right[1:]
    return right


def _apply(text: str, table) -> str:
    segments = [(text, False)]  # (piece, written by a rule)
    for wrong, right in table:
        updated = []
        for piece, done in segments:
            updated += _rewritten(piece, done, wrong, right)
        segments = updated
    return "".join(piece for piece, _ in segments)


def _rewritten(piece: str, done: bool, wrong: str, right: str) -> list[tuple[str, bool]]:
    """``piece`` (``done``: written by a rule) cut where ``wrong`` stands in it, each ``wrong`` made ``right``."""
    found = [] if done or not piece else _matches(piece, wrong)
    if not found:
        return [(piece, done)]
    out, last = [], 0
    for a, b in found:
        if a > last:
            out.append((piece[last:a], False))
        out.append((_cased(piece[a:b], right), True))
        last = b
    if last < len(piece):
        out.append((piece[last:], False))
    return out


def _moves(text: str) -> list[str]:
    return [text[a:b] for kind, a, b in tokens(text) if kind != "number"]


def postedit(text: str, target: str | None) -> str:
    """``text``, a translation into ``target``, with the fixed corrections made; as it was if they would touch
    its moves."""
    table = rules(target) if target else ()
    if not text or not table:
        return text
    out = _apply(text, table)
    if target == "pt":
        out = _GAME_HASH.sub(r"\1 nº ", out)
        out = _NUMBER.sub(lambda m: "Nº " if _OPENS.search(out, 0, m.start()) else "nº ", out)
        out = re.sub(r"(?<!\w)([Nn]º)(?=\d)", r"\1 ", out)  # "nº12" → "nº 12"
    return out if _moves(out) == _moves(text) else text
