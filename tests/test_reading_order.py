"""Reading order of digital pages in two columns, and running heads of chapters."""
import pymupdf

from ratica.extract import extract

LEFT_TOP = "The first column opens the page with a paragraph that has several words in it."
LEFT_END = "This paragraph runs to the foot of the first column and goes on in the"
RIGHT_TOP = "second column, where the sentence ends."
RIGHT_END = "The second column has its own last paragraph as well."


def test_two_columns_are_read_one_after_the_other_and_a_paragraph_flows_across(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    # Written right column first, as some programs place them: the PDF's order is not the reading order.
    page.insert_textbox(pymupdf.Rect(320, 80, 540, 130), RIGHT_TOP, fontname="tiro", fontsize=10)
    page.insert_textbox(pymupdf.Rect(320, 400, 540, 450), RIGHT_END, fontname="tiro", fontsize=10)
    page.insert_textbox(pymupdf.Rect(50, 80, 270, 130), LEFT_TOP, fontname="tiro", fontsize=10)
    page.insert_textbox(pymupdf.Rect(50, 700, 270, 760), LEFT_END, fontname="tiro", fontsize=10)
    doc.save(tmp_path / "cols.pdf")
    texts = [b.text for b in extract(tmp_path / "cols.pdf").blocks if b.translatable]
    assert texts == [LEFT_TOP, f"{LEFT_END} {RIGHT_TOP}", RIGHT_END]


def test_a_label_beside_its_text_is_no_column(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    for y, label, text in ((100, "Monday", "The library opened a new reading room."),
                           (140, "Friday", "A short event in the hall downstairs.")):
        page.insert_text((60, y), label, fontname="hebo", fontsize=10)
        page.insert_text((330, y), text, fontname="tiro", fontsize=10)
    doc.save(tmp_path / "labels.pdf")
    texts = [b.text for b in extract(tmp_path / "labels.pdf").blocks if b.translatable]
    assert texts.index("Monday") < texts.index("The library opened a new reading room.") < texts.index("Friday")


def _book_with_heads(path, heads):
    """A 12-page book; ``heads`` maps a page (1-based) to the running head at its top."""
    doc = pymupdf.open()
    for pno in range(1, 13):
        page = doc.new_page(width=595, height=842)
        if pno in heads:
            page.insert_text((60, 40), heads[pno], fontname="tiro", fontsize=9)
        page.insert_textbox(pymupdf.Rect(60, 200, 530, 300), f"Body text of page {pno} with enough words in it.",
                            fontname="tiro", fontsize=11)
        page.insert_text((290, 820), str(pno), fontname="tiro", fontsize=9)
    doc.save(path)
    return path


def test_a_chapter_running_head_and_a_one_off_head_in_the_same_place_are_headers(tmp_path):
    heads = {3: "Chapter 2 - Pawns", 5: "Chapter 2 - Pawns", 7: "Chapter 2 - Pawns", 11: "Chapter 3 - Kings"}
    book = extract(_book_with_heads(tmp_path / "heads.pdf", heads))
    kinds = {b.text: b.kind for b in book.blocks}
    assert kinds["Chapter 2 - Pawns"] == "header"
    assert kinds["Chapter 3 - Kings"] == "header"  # once only, but where the others sit, in their size


def test_a_margin_line_that_repeats_without_a_word_is_no_header(tmp_path):
    heads = {3: "12. Qf5!", 5: "13. Qf5!", 7: "14. Qf5!"}
    book = extract(_book_with_heads(tmp_path / "moves.pdf", heads))
    assert all(b.kind != "header" for b in book.blocks if "Qf5" in b.text)


def _l(text, x0, x1, font="Times-Roman"):
    return {"text": text, "bbox": (x0, 0, x1, 10), "spans": [{"text": text, "font": font, "flags": 0, "size": 10}]}


def test_lines_set_apart_in_other_styles_are_blocks_of_their_own():
    from ratica.extract import _split_styles
    box = [_l("Game 25", 410, 449, "Times-Italic"), _l("Semi-Slav Defence", 393, 467),
           _l("Vladimir Kramnik – Jaan Ehlvest", 358, 501, "Times-Bold")]
    assert [[l["text"] for l in p] for p in _split_styles(box)] == [["Game 25"], ["Semi-Slav Defence"],
                                                                    ["Vladimir Kramnik – Jaan Ehlvest"]]


def test_a_bold_line_inside_running_text_stays_in_its_paragraph():
    from ratica.extract import _split_styles
    para = [_l("The first line of the paragraph reaches the right", 50, 300),
            _l("WHOLE LINE IN BOLD THAT ALSO REACHES THE RIGHT", 50, 300, "Times-Bold"),
            _l("and the paragraph ends here.", 50, 180)]
    assert len(_split_styles(para)) == 1


def test_a_line_that_ends_in_a_move_number_goes_on_in_the_next():
    from ratica.extract import _split_styles
    solution = [_l("2. ... Kf7 3. Rf8+ Kg6 7. R:d7 h2 8.", 73, 539, "Times-Bold"), _l("Rg7+ and Win.", 259, 353)]
    assert len(_split_styles(solution)) == 1


def test_two_centred_lines_of_a_heading_part_even_at_the_same_width():
    from ratica.extract import _split_styles
    heading = [_l("Julian Hodgson – Dragan Paunovic", 91, 243, "Times-Bold"),
               _l("London vs Belgrade, Telex match 1976", 88, 246)]
    assert len(_split_styles(heading)) == 1  # without the page's measure nothing tells them from a paragraph
    assert len(_split_styles(heading, measure=228)) == 2
    prose = [_l("A whole line of the paragraph in bold that is wide", 50, 278, "Times-Bold"),
             _l("and the plain line under it, as wide as the column", 50, 278)]
    assert len(_split_styles(prose, measure=228)) == 1
