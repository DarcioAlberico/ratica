import hashlib
import json

import numpy as np
import pymupdf
import pytest

from ratica import cli, glyph_ocr, textocr
from ratica.diagram_ocr import ModelError

from test_diagram_ocr import _save_like_torch

SHAPES = {"conv1.weight": (32, 1, 3, 3), "conv1.bias": (32,), "conv2.weight": (64, 32, 3, 3), "conv2.bias": (64,),
          "conv3.weight": (128, 64, 3, 3), "conv3.bias": (128,), "fc1.weight": (256, 2048), "fc1.bias": (256,),
          "fc2.weight": (5, 256), "fc2.bias": (5,)}
CLASSES = ["a", "1", "♖", "c", "C"]


def _model_files(tmp_path, sha=None):
    rng = np.random.default_rng(0)
    state = {k: (rng.standard_normal(shape) * 0.1).astype(np.float32) for k, shape in SHAPES.items()}
    model = tmp_path / "char_classifier.pt"
    _save_like_torch(state, model, plain=True)
    meta = {"idx_to_char": {str(i): c for i, c in enumerate(CLASSES)}, "num_classes": len(CLASSES),
            "temperatura": 1.5, "modelo_sha256": sha or hashlib.sha256(model.read_bytes()).hexdigest()}
    (tmp_path / "char_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return state, model, tmp_path / "char_meta.json"


def _reference(state, x, temperature):
    """The network as ChessVisionOFF writes it: conv + ReLU + max pool three times, two dense layers."""
    for i in (1, 2, 3):
        w, b = state[f"conv{i}.weight"], state[f"conv{i}.bias"]
        n, c, h, wd = x.shape
        p = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        out = np.zeros((n, w.shape[0], h, wd))
        for di in range(3):
            for dj in range(3):
                out += np.einsum("nchw,oc->nohw", p[:, :, di:di + h, dj:dj + wd], w[:, :, di, dj])
        x = np.maximum(out + b[None, :, None, None], 0).reshape(n, -1, h // 2, 2, wd // 2, 2).max(axis=(3, 5))
    x = np.maximum(x.reshape(len(x), -1) @ state["fc1.weight"].T + state["fc1.bias"], 0)
    logits = (x @ state["fc2.weight"].T + state["fc2.bias"]) / temperature
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def test_the_glyph_classifier_runs_from_chessvisionoffs_files_without_torch(tmp_path):
    state, model, meta = _model_files(tmp_path)
    classifier = glyph_ocr.load(model, meta)
    glyphs = [np.random.default_rng(1).integers(0, 256, (32, 32)).astype(np.uint8) for _ in range(3)]
    want = _reference(state, np.stack(glyphs)[:, None].astype(np.float64) / 255, 1.5)
    assert classifier.classes == CLASSES
    assert np.allclose(classifier.probabilities(glyphs), want, atol=1e-5)


def test_a_description_of_another_model_is_refused(tmp_path):
    _, model, meta = _model_files(tmp_path, sha="0" * 64)
    with pytest.raises(ModelError):
        glyph_ocr.load(model, meta)


def test_without_the_model_files_there_is_no_glyph_reading(tmp_path):
    assert glyph_ocr.load(tmp_path / "char_classifier.pt", tmp_path / "char_meta.json") is None


# A page of move words drawn with blocks: each glyph a black block whose width says which character it is, the
# full stop a small square low in the line. The fake network reads the width.
WIDTHS = {"1": 5, "7": 7, "4": 8, "d": 9, "c": 10, "x": 13, "♗": 14, "♖": 18, "—": 4}
HEIGHT, TOP = 24, 2


class FakeGlyphs(glyph_ocr.GlyphClassifier):
    def __init__(self):
        self.classes = [*WIDTHS, "C"]

    def probabilities(self, glyphs):
        out = np.full((len(glyphs), len(self.classes)), 0.001)
        for row, g in zip(out, glyphs):
            char = min(WIDTHS, key=lambda c: abs(WIDTHS[c] - g.shape[1]))
            if abs(WIDTHS[char] - g.shape[1]) > 2:  # no glyph it knows: two touching, say
                row[self.classes.index(char)] = 0.3
            elif char == "c":  # the network cannot tell its case: more C than c, but both together are sure
                row[self.classes.index("C")], row[self.classes.index("c")] = 0.6, 0.39
            else:
                row[self.classes.index(char)] = 0.99
        return out


def _draw(gray, x, glyphs):
    """Draw a word's glyphs from ``x``; a "+" joins the next one to it by a thin stroke, as a figurine
    touching its square. Returns the word's right edge."""
    joined = False
    for g in glyphs:
        if g == "+":
            gray[TOP + 16:TOP + 18, x] = 0
            x, joined = x + 1, True
            continue
        if not joined:
            x += 3
        if g == ".":
            gray[TOP + 16:TOP + 20, x:x + 4] = 0
            x += 4
        else:
            gray[TOP:TOP + 20, x:x + WIDTHS[g]] = 0
            x += WIDTHS[g]
        joined = False
    return x


def _page(words):
    """The picture, Tesseract's hOCR and its text-only PDF for ``words``: (what Tesseract read, the glyphs)."""
    gray = np.full((HEIGHT, 400), 255, np.uint8)
    spans, x = [], 0
    for text, glyphs in words:
        end = _draw(gray, x, glyphs)
        spans.append(f"<span class='ocrx_word' id='w{len(spans)}' title='bbox {x} 0 {end + 1} {HEIGHT - 1}; "
                     f"x_wconf 90'>{text}</span>")
        x = end + 12
    hocr = "<div class='ocr_page'>" + " ".join(spans) + "</div>"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((10, 10), "x")
    tj = b"".join(b"[ <" + (t + " ").encode("utf-16-be").hex().upper().encode() + b"> ] TJ\n" for t, _ in words)
    doc.update_stream(page.get_contents()[0], b"BT /F1 10 Tf 10 10 Td\n" + tj + b"ET")
    return gray, hocr, doc.tobytes()


def _words_in(layer):
    with pymupdf.open("pdf", layer) as doc:
        stream = b"".join(doc.xref_stream(x) for x in doc[0].get_contents())
    return [bytes.fromhex(h.decode()).decode("utf-16-be").strip() for h in glyph_ocr.TJ.findall(stream)]


def test_the_figurines_tesseract_misread_are_put_back_in_its_text_layer():
    gray, hocr, layer = _page([
        ("17.2d4", ["1", "7", ".", "♗", "d", "4"]),  # ♗ read as "2"
        ("Hc7", ["♖", "+", "c", "7"]),  # ♖ read as "H", touching the "c"
        ("1l.2d4", ["1", "1", ".", "♗", "d", "4"]),  # the whole word read again: the full stop by its shape
        ("cxd4", ["c", "x", "d", "4"]),  # a pawn's capture: Tesseract saw its case, the network cannot
        ("the", ["d", "c", "x"]),  # a word without a digit is not a move: left alone whatever it looks like
    ])
    fixed, changed = glyph_ocr.fix_figurines(layer, hocr, gray, FakeGlyphs())
    assert _words_in(fixed) == ["17.♗d4", "♖c7", "11.♗d4", "cxd4", "the"]
    assert changed == 3


def test_a_word_read_unsurely_is_left_as_tesseract_read_it():
    class Unsure(FakeGlyphs):
        def probabilities(self, glyphs):
            p = super().probabilities(glyphs)
            return np.where(p > 0.5, 0.5, p)

    gray, hocr, layer = _page([("17.2d4", ["1", "7", ".", "♗", "d", "4"])])
    fixed, changed = glyph_ocr.fix_figurines(layer, hocr, gray, Unsure())
    assert _words_in(fixed) == ["17.2d4"] and changed == 0


def test_a_letter_whose_case_the_network_cannot_see_counts_both_cases():
    c = np.zeros((20, WIDTHS["c"]), np.uint8)
    chars, sure = FakeGlyphs().read([c])
    assert chars == ["C"] and sure[0] == pytest.approx(0.99)


def test_a_square_is_written_small_and_a_piece_keeps_the_case_tesseract_saw():
    assert glyph_ocr._notation_reading(list("♖C7"), "Hc7") == "♖c7"
    assert glyph_ocr._notation_reading(list("Cxd4"), "cxd4") == "cxd4"
    assert glyph_ocr._notation_reading(list("Cxd4"), "Cxd4") == "Cxd4"
    assert glyph_ocr._notation_reading(list("C4."), "c4,") == "c4."


def test_ratica_fonts_says_whether_the_figurines_of_scans_can_be_read(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RATICA_HOME", str(tmp_path))
    monkeypatch.setattr(textocr, "find_tesseract", lambda: "tesseract")
    cli.main(["fonts"])
    assert "no glyph model at" in capsys.readouterr().out
    model, meta = glyph_ocr.model_paths()
    model.parent.mkdir(parents=True)
    model.write_bytes(b"weights")
    meta.write_text("{}", encoding="utf-8")
    cli.main(["fonts"])
    assert f"Their figurines are read with {model}" in capsys.readouterr().out
