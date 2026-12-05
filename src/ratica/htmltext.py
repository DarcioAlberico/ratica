"""The HTML of a block's text, as the rewritten page, the reflowed PDF and the EPUB write it: escaped, with
its opening label in the label's own style ("<b>Resposta:</b> Trocar…") and its figurines in their font."""
import html

from . import figurines
from .docmodel import LABEL


def text_html(text: str, lead: str = "") -> str:
    """``lead`` is the style of the source's opening label (``Part.lead``): "b", "i" or "bi"."""
    label = LABEL.match(text) if lead else None
    if not label:
        return figurines.mark(html.escape(text))
    head, rest = label.group().rstrip(), text[len(label.group().rstrip()):]
    opening = "".join(f"<{t}>" for t in lead)
    closing = "".join(f"</{t}>" for t in reversed(lead))
    return f"{opening}{figurines.mark(html.escape(head))}{closing}{figurines.mark(html.escape(rest))}"
