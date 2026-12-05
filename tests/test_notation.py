import pytest

from ratica.notation import is_notation_only, leading, spans
from ratica.protect import is_intact, protect


def kept(text):
    return [text[a:b] for a, b in spans(text)]


@pytest.mark.parametrize("text, expected", [
    # a game line is one span; moves mentioned in prose are protected too
    ("After 1.e4 e5 2.Nf3 Nc6 3.Bb5 White threatens Rc1 and Kh3.", ["1.e4 e5 2.Nf3 Nc6 3.Bb5", "Rc1", "Kh3"]),
    # black move numbers in every form, glued signs, castling with O and 0, dashes
    ("Black should play 14...Qxd4+! here, not O-O-O?!", ["14...Qxd4+!", "O-O-O?!"]),
    ("12. ... Qd5 13.Nxc5 Qxc5 14.0–0–0 Kb8 1–0", ["12. ... Qd5 13.Nxc5 Qxc5 14.0–0–0 Kb8 1–0"]),
    ("16.dxe5 0-0-0 17.Nc7", ["16.dxe5 0-0-0 17.Nc7"]),
    ("12…Nd7 13 ...Nf6", ["12…Nd7 13 ...Nf6"]),
    # numbers without a dot (Batsford, Nunn)
    ("19 ♘xd4!? cxd4 20 b3 also came into consideration.", ["19 ♘xd4!? cxd4 20 b3"]),
    ("There is now the threat of 22 ♕b7, winning a pawn.", ["22 ♕b7"]),
    # squares, pawn captures, promotion
    ("The pawn on e4 is strong; exd5 opens the c-file. Then a4 and h8=Q+.", ["e4", "exd5", "a4", "h8=Q+"]),
    ("e8Q e8(N) e8/R", ["e8Q e8(N) e8/R"]),
    # figurines, evaluation signs and a whole variation in parentheses
    ("axb5 27.♘d4 ♗c8 28.♖a8⩲) 27.♘d4 and (21.♘xh6+ ♔h8 22.♘f7+ ♔g8∆) wins",
     ["axb5 27.♘d4 ♗c8 28.♖a8⩲", "27.♘d4", "(21.♘xh6+ ♔h8 22.♘f7+ ♔g8∆)"]),
    # old notation: colon captures, descriptive moves, long algebraic
    ("1. Bc5+ K:a6 (if Kc6, then 2. a7 Kb7 3. Kc7 and Draw)", ["1. Bc5+ K:a6", "Kc6", "2. a7 Kb7 3. Kc7"]),
    ("P-K4 PxP N-KB3 is the old way", ["P-K4 PxP N-KB3"]),
    ("1. e2 – e4 e7-e5 2.Ng1-f3 Nb8—c6", ["1. e2 – e4 e7-e5 2.Ng1-f3 Nb8—c6"]),
    ("Nxe5 B:e5 B×e5", ["Nxe5 B:e5 B×e5"]),
    # evaluations on their own, check and novelty forms
    ("White is +- here, or ±, or +/=.", ["+-", "±", "+/="]),
    ("18.Rxe4+- and wins", ["18.Rxe4+-"]),
    ("35.Qe1+-+", ["35.Qe1+-+"]),
    ("12.Nf3N Nbd7", ["12.Nf3N Nbd7"]),
    ("12.Qh5† Ke7", ["12.Qh5† Ke7"]),
    # piece letters of other languages, piece placement, the diagram mark
    ("1.Cf3 Cf6 2.Tb1 Dxd4", ["1.Cf3 Cf6 2.Tb1 Dxd4"]),
    ("White: W♔d1, W♖h2", ["W♔d1", "W♖h2"]),
    ("See the position (D) now.", ["(D)"]),
])
def test_notation_spans(text, expected):
    assert kept(text) == expected


@pytest.mark.parametrize("text", [
    "A good move. Really! Yes? It's 1985, chapter 12. The B team and Mr Nf.",
    "a score of 2.5-1.5 and 3.0 points",
    "Version 2.0 of the g16 engine",
    "The index of items",
    "He won 2 games and drew 3 in 1985.",
])
def test_prose_is_left_alone(text):
    assert kept(text) == []


def test_question_mark_after_a_move_stays_with_it():
    assert kept("What about 23.Rxf7?") == ["23.Rxf7?"]


@pytest.mark.parametrize("text, only", [
    ("23.axb3 Bc8!?", True),
    ("(21.♘xh6+ ♔h8 22.♘f7+ ♔g8∆)", True),
    ("14.h4!? is the move", False),
    ("p0", False),  # no notation at all
    ("", False),
])
def test_notation_only(text, only):
    assert is_notation_only(text) is only


def test_protect_wraps_notation_and_checks_it():
    tagged, kept_spans = protect("After 1.e4 e5 2.Nf3 the knight on f3 is strong.")
    assert tagged == "After <keep>1.e4 e5 2.Nf3</keep> the knight on <keep>f3</keep> is strong."
    assert kept_spans == ["1.e4 e5 2.Nf3", "f3"]
    assert is_intact("Depois de 1.e4 e5 2.Nf3 o cavalo em f3 é forte.", kept_spans)
    assert not is_intact("Depois de 1.e4 e5 2.Cf3 o cavalo em f3 é forte.", kept_spans)


@pytest.mark.parametrize("text, rest", [
    ("23.♗b4! ♗xb4 24.axb4 One weakness on c6 may not be enough.", "One weakness on c6 may not be enough."),
    ("  14.h4!? is the move", "is the move"),
    ("The move 14.h4!? is good", None),
    ("23.axb3 Bc8!?", None),  # nothing follows: handled as notation only
    ("31...♕c7. After 32.f4 White has problems.", "After 32.f4 White has problems."),
    ("31...♕c7Then", None),
])
def test_leading_notation(text, rest):
    cut = leading(text)
    assert (text[cut:] if cut else None) == rest
