import pytest

from ratica.postedit import postedit, rules


def test_the_review_forms_are_put_back():
    """The forms the review of ~200 books put back each time, now made by the Ratica itself."""
    assert postedit("O peão de e avança.", "pt") == "O peão e avança."
    assert postedit("Os peões de c e d.", "pt") == "Os peões c e d."
    assert postedit("O bispo de casas brancas é ruim.", "pt") == "O bispo de casas claras é ruim."
    assert postedit("As pretas renunciaram.", "pt") == "As pretas abandonaram."


@pytest.mark.parametrize("text, right", [
    ("Moscú 1925", "Moscou 1925"),
    ("Jogada em Budapest e Wien.", "Jogada em Budapeste e Viena."),
    ("7...Cxf2 (Kobenhavn 1991)", "7...Cxf2 (Copenhague 1991)"),
    ("Tampoco 14.Cd5 serve.", "Tampouco 14.Cd5 serve."),
    ("um lance malo", "um lance ruim"),
    ("a torre clavada", "a torre cravada"),
])
def test_foreign_city_names_and_spanish_left_in_the_text_are_translated(text, right):
    assert postedit(text, "pt") == right


@pytest.mark.parametrize("text", ["o London Chess Classic", "Bernstein e Berliner", "Torneio de Karlsbad 1907"])
def test_names_that_only_look_like_a_city_to_translate_stay(text):
    assert postedit(text, "pt") == text


def test_a_square_rule_covers_every_square():
    assert postedit("o peão de d4 cai", "pt") == "o peão d4 cai"
    assert postedit("o peão de h7 cai", "pt") == "o peão h7 cai"
    assert len([r for r in rules("pt") if r[0].startswith("peão de ")]) >= 64


def test_case_follows_what_was_replaced():
    assert postedit("Peão de e: um alvo.", "pt") == "Peão e: um alvo."
    assert postedit("PEÃO DE E", "pt") == "PEÃO E"


def test_a_rule_never_matches_part_of_a_word():
    assert postedit("o peão de abertura", "pt") == "o peão de abertura"  # "peão de a" + "bertura"


def test_moves_are_never_changed():
    """A rule fixes words: a translation whose moves would change is left as it was."""
    text = "Depois de 12.Bxe4 o peão de e cai."
    assert postedit(text, "pt") == "Depois de 12.Bxe4 o peão e cai."
    assert postedit("12.Bxe4 Nf6 13.Qd2", "pt") == "12.Bxe4 Nf6 13.Qd2"


def test_game_numbers_take_the_brazilian_form():
    assert postedit("Partida No. 5", "pt") == "Partida nº 5"
    assert postedit("Partida #12", "pt") == "Partida nº 12"
    assert postedit("N. 7 – Smyslov", "pt") == "Nº 7 – Smyslov"
    assert postedit("268a. No. 268. (a) Cria uma fraqueza.", "pt") == "268a. Nº 268. (a) Cria uma fraqueza."
    assert postedit("(Volume 2, n. 178) N. 505", "pt") == "(Volume 2, nº 178) Nº 505"
    assert postedit("as brancas jogam e ganham", "pt") == "as brancas jogam e ganham"  # nothing to do


def test_other_targets_are_left_alone():
    assert postedit("O peão de e avança.", "es") == "O peão de e avança."
    assert postedit("O peão de e avança.", None) == "O peão de e avança."


def test_the_book_gets_the_corrections_as_it_is_translated():
    """Made in the translation step, so the book's PDF, EPUB and pairs all have them."""
    from ratica.queue import _translate

    def translate(text, context=None):
        return "O peão de e cai e as pretas renunciaram."
    translate.target = "pt"
    assert _translate("The e-pawn falls and Black resigned.", translate, (), None) == (
        "O peão e cai e as pretas abandonaram.", "done", "")
