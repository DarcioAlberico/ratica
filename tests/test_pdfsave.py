import pymupdf

from ratica.pdfsave import merge_copies


def _pdf(objects: list[bytes], misplaced: int) -> bytes:
    """A PDF of ``objects`` whose table gives a wrong place for object ``misplaced``: MuPDF reads it anew."""
    out, places = b"%PDF-1.7\n", []
    for number, body in enumerate(objects, 1):
        places.append(len(out))
        out += b"%d 0 obj\n%b\nendobj\n" % (number, body)
    table = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for number, place in enumerate(places, 1):
        out += b"%010d 00000 n \n" % (99999 if number == misplaced else place)
    return out + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, table)


def test_a_broken_object_is_left_as_it_is_and_the_copies_are_merged():
    """An object stream that cannot be read: the objects it claims to hold raise when read."""
    data = _pdf([b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                 b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /A 4 0 R /B 5 0 R >>",
                 b"<< /Name /Copy >>", b"<< /Name /Copy >>",
                 b"<< /Type /ObjStm /N 1 /First 4 /Length 10 >>\nstream\n7 0 <</B\nendstream"], misplaced=4)
    doc = pymupdf.open("pdf", data)
    assert merge_copies(doc) == 1
    assert doc.xref_get_key(3, "A") == doc.xref_get_key(3, "B")
