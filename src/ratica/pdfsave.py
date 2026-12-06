"""Saving a written PDF without the fonts it repeats.

Every ``insert_htmlbox`` (and a Story) embeds its fonts whole, again: a 13-page book came out with the same
serif font in it 187 times, 9 of its 10 MB. Identical copies are merged (``garbage=4``) and each font keeps only
the letters the book uses (``subset_fonts``); the pages look the same.
"""
import warnings
from pathlib import Path

import pymupdf

SAVE = {"garbage": 4, "deflate": True, "use_objstms": 1}


def _subset(doc: pymupdf.Document) -> None:
    try:
        doc.subset_fonts()
    except Exception as e:  # an odd font must not cost the translated book; merging the copies does most
        warnings.warn(f"fonts were not subset: {e}", stacklevel=3)


def save_compact(doc: pymupdf.Document, path) -> None:
    """Save ``doc`` to a new file."""
    _subset(doc)
    doc.save(path, **SAVE)


def rewrite_compact(doc: pymupdf.Document, path) -> None:
    """Save ``doc`` over the file it was opened from (which a plain save may not overwrite)."""
    _subset(doc)
    data = doc.tobytes(**SAVE)
    doc.close()
    Path(path).write_bytes(data)
