"""Mark spans that must survive translation unchanged with <keep>…</keep> tags.

Kept: URLs, function calls such as ``parse_config()``, snake_case identifiers, chess notation
(``1.e4 e5 2.Nf3``, ``♘xd4+``, ``±``; see ``notation``), the players of a game header and any terms from the user's do-not-translate list. After translation, ``is_intact`` checks that
every kept span came back verbatim.
"""
import functools
import re

from . import notation

KEEP_OPEN, KEEP_CLOSE = "<keep>", "</keep>"

URL = re.compile(r"https?://[^\s<>\"']+")
CALL = re.compile(r"\b[A-Za-z_][\w.]*\(\)")
SNAKE = re.compile(r"\b[A-Za-z]\w*_\w+\b")
# The players of a game header, up to its opening code: "King, Daniel J (2475) - Mainka, Gregor (2305) [B85]".
# A surname that is also a word ("King", "White") was translated ("Rei, Daniel J", "As brancas, Ian"). The first
# player is written surname, given name, and the code says it is a game.
_NAME = r"[A-Z][\w'’.]*(?:[ -](?:(?:de|da|del|di|der|van|von|le|la) )?[A-Z][\w'’.]*)*"
_RATING = r"(?:\s?\(\d{3,4}\))?"
GAME_HEADER = re.compile(r"(?<![\w'’])" + _NAME + r"\s?,\s?" + _NAME + _RATING + r"\s[-–]\s" + _NAME
                         + r"(?:\s?,\s?" + _NAME + r")?" + _RATING + r"\s\[[A-E]\d{2}\]")


def _trim_url(url: str) -> str:
    """Drop sentence punctuation and unbalanced closing parentheses from a URL's end."""
    while url and url[-1] in ".,;:!?)":
        if url[-1] == ")" and url.count("(") >= url.count(")"):
            break
        url = url[:-1]
    return url


@functools.lru_cache(maxsize=64)
def _terms_pattern(terms: tuple[str, ...]) -> re.Pattern:
    """One pattern for the whole do-not-translate list (a list read from a file may hold hundreds of names,
    and every paragraph is searched): at each place a term may start, the longest term that ends there as a
    whole word. Terms never start or end inside a word ("x" must not match the x in "index")."""
    alternatives = "|".join(re.escape(t) for t in sorted({t for t in terms if t}, key=len, reverse=True))
    if not alternatives:
        return re.compile(r"(?!)()")
    return re.compile(r"(?<!\w)(?=((?:" + alternatives + r")(?!\w)))")


def _find_spans(text: str, keep_terms) -> list[tuple[int, int]]:
    found = []
    for m in URL.finditer(text):
        found.append((m.start(), m.start() + len(_trim_url(m.group()))))
    for pattern in (CALL, SNAKE, GAME_HEADER):
        found += [(m.start(), m.end()) for m in pattern.finditer(text)]
    found += notation.spans(text)
    if keep_terms:
        found += [(m.start(1), m.end(1)) for m in _terms_pattern(tuple(keep_terms)).finditer(text)]
    # Keep the earliest, then longest, span; drop anything overlapping it.
    found.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    spans, end = [], -1
    for start, stop in found:
        if start >= end:
            spans.append((start, stop))
            end = stop
    return spans


def protect(text: str, keep_terms=()) -> tuple[str, list[str]]:
    """Return the text with kept spans wrapped in <keep> tags, and the list of kept spans."""
    spans = _find_spans(text, keep_terms)
    out, last = [], 0
    for start, stop in spans:
        out += [text[last:start], KEEP_OPEN, text[start:stop], KEEP_CLOSE]
        last = stop
    out.append(text[last:])
    return "".join(out), [text[a:b] for a, b in spans]


def with_placeholders(text: str, keep_terms=()) -> tuple[str, list[str]]:
    """Like ``protect``, but every kept span is sent as a short placeholder (``<keep>X1</keep>``): for a model
    that keeps changing what it was asked to copy (a figurine into a letter, "Q" into the "D" of its own
    language). ``fill_placeholders`` puts the spans back."""
    spans = _find_spans(text, keep_terms)
    out, last = [], 0
    for i, (start, stop) in enumerate(spans, 1):
        out += [text[last:start], f"{KEEP_OPEN}X{i}{KEEP_CLOSE}"]
        last = stop
    out.append(text[last:])
    return "".join(out), [text[a:b] for a, b in spans]


def fill_placeholders(translation: str, spans: list[str]) -> str | None:
    """The translation with each placeholder replaced by its span; None if one is missing or repeated."""
    for i, span in enumerate(spans, 1):
        tag = f"{KEEP_OPEN}X{i}{KEEP_CLOSE}"
        if translation.count(tag) != 1:
            return None
        translation = translation.replace(tag, KEEP_OPEN + span + KEEP_CLOSE)
    return translation


def is_intact(translation: str, spans: list[str]) -> bool:
    return all(s in translation for s in spans)


def unprotect(text: str) -> str:
    return text.replace(KEEP_OPEN, "").replace(KEEP_CLOSE, "")
