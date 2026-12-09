from ratica.protect import is_intact, protect, unprotect


def test_urls_are_kept():
    text, spans = protect("See https://docs.python.org/3/library/json.html for details.")
    assert text == "See <keep>https://docs.python.org/3/library/json.html</keep> for details."
    assert spans == ["https://docs.python.org/3/library/json.html"]


def test_function_calls_and_identifiers_are_kept():
    text, spans = protect("Call parse_config() or list.sort() on my_list.")
    assert spans == ["parse_config()", "list.sort()", "my_list"]
    assert "<keep>parse_config()</keep>" in text


def test_plain_words_are_not_kept():
    text, spans = protect("Hash tables map keys to values. Python is popular.")
    assert spans == []
    assert text == "Hash tables map keys to values. Python is popular."


def test_user_terms_are_kept():
    _, spans = protect("Linus Torvalds wrote Linux.", keep_terms=["Linus Torvalds"])
    assert spans == ["Linus Torvalds"]


def test_short_terms_match_whole_words_only():
    text, spans = protect("Set x to the next index.", keep_terms=["x"])
    assert text == "Set <keep>x</keep> to the next index."
    assert spans == ["x"]


def test_url_with_parentheses_is_one_span():
    _, spans = protect("Read https://en.wikipedia.org/wiki/Hash_(disambiguation) now.")
    assert spans == ["https://en.wikipedia.org/wiki/Hash_(disambiguation)"]


def test_trailing_sentence_punctuation_is_not_part_of_url():
    _, spans = protect("Visit https://example.com.")
    assert spans == ["https://example.com"]


def test_intact_when_every_span_survives():
    assert is_intact("Python'ın <keep>list.sort()</keep> metodu", ["list.sort()"])


def test_not_intact_when_a_span_is_changed():
    assert not is_intact("Python'ın liste.sırala() metodu", ["list.sort()"])


def test_unprotect_removes_tags():
    assert unprotect("Run <keep>git status</keep> now.") == "Run git status now."


def test_placeholders_round_trip():
    from ratica.protect import fill_placeholders, with_placeholders
    sent, spans = with_placeholders("Play 1.e4 e5 2.Nf3 and see parse_config().")
    assert sent == "Play <keep>X1</keep> and see <keep>X2</keep>."
    assert fill_placeholders("Jogue <keep>X1</keep> e veja <keep>X2</keep>.", spans) == \
        "Jogue <keep>1.e4 e5 2.Nf3</keep> e veja <keep>parse_config()</keep>."
    assert fill_placeholders("Jogue <keep>X1</keep> e veja.", spans) is None  # one lost
    assert fill_placeholders("<keep>X1</keep> <keep>X1</keep> <keep>X2</keep>", spans) is None  # one repeated


def test_the_longest_name_wins_and_names_stay_whole_words():
    text, spans = protect("Mark Dvoretsky and Dvoretsky's book; not Dvoretskyy.",
                          keep_terms=["Dvoretsky", "Mark Dvoretsky"])
    assert spans == ["Mark Dvoretsky", "Dvoretsky"]
    assert text.endswith("not Dvoretskyy.")


def _one_name_at_a_time(text, keep_terms):
    """The search as it was before the list became one pattern: a reference for the test below."""
    import re

    from ratica import notation
    from ratica.protect import CALL, SNAKE, URL, _trim_url

    found = [(m.start(), m.start() + len(_trim_url(m.group()))) for m in URL.finditer(text)]
    for pattern in (CALL, SNAKE):
        found += [(m.start(), m.end()) for m in pattern.finditer(text)]
    found += notation.spans(text)
    for term in keep_terms:
        found += [(m.start(), m.end()) for m in re.finditer(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text)]
    found.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    spans, end = [], -1
    for a, b in found:
        if a >= end:
            spans.append((a, b))
            end = b
    return spans


def test_a_long_list_of_names_matches_like_one_name_at_a_time():
    import random

    from ratica.protect import _find_spans

    rng = random.Random(7)
    words = ["Tal", "Tal Mikhail", "Mikhail", "Mikhail Tal", "e4", "Petrosian", "x", "Réti", "a.b", "C++", "(c)",
             "Jr.", "snake_case", "Nf3"]
    for _ in range(500):
        terms = rng.sample(words, rng.randint(1, len(words)))
        text = " ".join(rng.choice(words + ["and", "index", ",", "Talx", "1."]) for _ in range(14))
        assert _find_spans(text, terms) == _one_name_at_a_time(text, terms), (text, terms)


def test_two_thousand_names_are_quick():
    import time

    terms = [f"Player{i}" for i in range(2000)]
    start = time.perf_counter()
    for i in range(2000):
        protect(f"In game {i} Player{i} met Player{i + 1} in the final.", keep_terms=terms)
    assert time.perf_counter() - start < 5
