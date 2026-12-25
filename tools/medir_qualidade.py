"""How close a translation comes to the reviewed one: a ruler for a change of prompt, glossary or model.

The reviewed pairs (``<book>.pt.corrigido.csv``) are the reference, and the pairs Ratica made (``<book>.pt.csv``,
beside them) tell what the review had to change. The sample is always the same for the same folders: the same
number of pairs from each book, chosen by the hash of the original, so two runs can be compared.

    uv run python tools/medir_qualidade.py FOLDER...                                    the pairs as they were made
    uv run python tools/medir_qualidade.py FOLDER... --server-url http://127.0.0.1:8080 translated again now

It measures, by source language:

- ``chrF``: closeness to the reviewed text, 0 to 100;
- ``iguais``: translations equal to the reviewed one;
- ``erros``: of the words the review took out of the first translation, the share that is in this one (a
  translation as it was made has them all, by definition: the figure is for a new one);
- ``lances``: translations whose moves are those of the reviewed text.

A development tool: it only reads the pairs, and starts no server.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

from sacrebleu.metrics import CHRF

from ratica.engine import make_translator
from ratica.notation import tokens
from ratica.pairs import read_reviewed
from ratica.queue import _translate

REVIEWED, MADE = ".corrigido.csv", ".csv"
MIN_WORDS = 4  # a shorter pair is a label or a name: it says little of the translation
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")


class Pair(NamedTuple):
    source: str  # its language
    original: str
    made: str
    reviewed: str


def _language(path: Path) -> str:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return next((row["source_language"] for row in csv.DictReader(handle)), "")


def book_pairs(reviewed: Path) -> list[Pair]:
    """The pairs of a reviewed book that Ratica translated, those with some prose."""
    made = read_reviewed(reviewed.with_name(reviewed.name.removesuffix(REVIEWED) + MADE))
    language = _language(reviewed)
    return [Pair(language, original, made[original], right) for original, right in read_reviewed(reviewed).items()
            if original in made and len(_WORD.findall(original)) >= MIN_WORDS]


def _order(pair: Pair) -> str:
    return hashlib.sha1(pair.original.encode("utf-8")).hexdigest()


def sample(books: list[list[Pair]], size: int) -> list[Pair]:
    """``size`` pairs shared equally by the books, so each language weighs what its books do; no original twice."""
    ranked = sorted((place, _order(pair), pair) for book in books
                    for place, pair in enumerate(sorted(book, key=_order)))
    chosen = {pair.original: pair for *_, pair in reversed(ranked)}  # of a repeated original, its first place
    return list(reversed(chosen.values()))[:size]


def _words(text: str) -> Counter:
    return Counter(w.lower() for w in _WORD.findall(text))


def _moves(text: str) -> list[str]:
    return [text[a:b] for kind, a, b in tokens(text) if kind != "number"]


def score(pairs: list[Pair], translations: list[str]) -> dict[str, float]:
    """The measures of ``translations``, one for each of ``pairs``."""
    chrf = CHRF()
    taken_out = back = 0
    for pair, text in zip(pairs, translations, strict=True):
        wrong = _words(pair.made) - _words(pair.reviewed)
        taken_out += wrong.total()
        back += (wrong & (_words(text) - _words(pair.reviewed))).total()
    n = len(pairs)
    return {
        "pares": n,
        "chrF": sum(chrf.sentence_score(t, [p.reviewed]).score for p, t in zip(pairs, translations)) / n,
        "iguais": 100 * sum(t == p.reviewed for p, t in zip(pairs, translations)) / n,
        "erros": 100 * back / taken_out if taken_out else 0.0,
        "lances": 100 * sum(_moves(t) == _moves(p.reviewed) for p, t in zip(pairs, translations)) / n,
    }


def translate(pairs: list[Pair], url: str, slots: int) -> list[str]:
    """The pairs' originals translated now, each block as Ratica translates it, with the moves in letters."""
    translators = {source: make_translator(url, source, "pt") for source in {p.source for p in pairs}}
    with ThreadPoolExecutor(slots) as pool:
        return list(pool.map(lambda p: " ".join(_translate(p.original, translators[p.source], ())[0].split()), pairs))


def report(pairs: list[Pair], translations: list[str]) -> str:
    """The table of the measures: a line for each language and one for them all."""
    lines = [f"{'idioma':8}{'pares':>7}{'chrF':>8}{'iguais':>9}{'erros':>9}{'lances':>9}"]
    for source in [*sorted({p.source for p in pairs}), None]:
        chosen = [(p, t) for p, t in zip(pairs, translations) if source in (None, p.source)]
        s = score([p for p, _ in chosen], [t for _, t in chosen])
        lines.append(f"{source or 'todos':8}{s['pares']:7}{s['chrF']:8.1f}{s['iguais']:8.1f}%{s['erros']:8.1f}%"
                     f"{s['lances']:8.1f}%")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Compara traduções com os pares revisados (*.pt.corrigido.csv).")
    parser.add_argument("folders", nargs="+", type=Path, help="pastas com os pares revisados e os do Ratica")
    parser.add_argument("--pairs", type=int, default=800, help="tamanho da amostra (800)")
    parser.add_argument("--server-url", help="llama-server que traduz a amostra de novo; sem ele, mede os pares feitos")
    parser.add_argument("--slots", type=int, default=8, help="pedidos ao mesmo tempo (8)")
    a = parser.parse_args(argv)
    files = [f for folder in a.folders for f in sorted(folder.glob(f"*{REVIEWED}"))]
    pairs = sample([book_pairs(f) for f in files if f.with_name(f.name.removesuffix(REVIEWED) + MADE).exists()],
                   a.pairs)
    if not pairs:
        print("Nenhum par revisado nessas pastas.", file=sys.stderr)
        return 1
    print(report(pairs, translate(pairs, a.server_url, a.slots) if a.server_url else [p.made for p in pairs]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
