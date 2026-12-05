"""The HTML of a block's text, as the rewritten page, the reflowed PDF and the EPUB write it: escaped, with
its opening label in the label's own style ("<b>Resposta:</b> Trocar…"), its figurines in their font and each
move kept on one line."""
import html

from . import figurines, notation
from .docmodel import LABEL

# A move never breaks across lines ("c7-" / "c5", "3." / "h7"); a line of moves still breaks between them.
CSS = ".mv { white-space: nowrap; }"
_UNBROKEN = {"move", "descriptive", "result", "placement", "broken"}


def _html(text: str) -> str:
    out, last = [], 0
    for kind, start, end in notation.tokens(text):
        if kind not in _UNBROKEN:
            continue
        out.append(figurines.mark(html.escape(text[last:start])))
        out.append(f'<span class="mv">{figurines.mark(html.escape(text[start:end]))}</span>')
        last = end
    out.append(figurines.mark(html.escape(text[last:])))
    return "".join(out)


def text_html(text: str, lead: str = "") -> str:
    """``lead`` is the style of the source's opening label (``Part.lead``): "b", "i" or "bi"."""
    label = LABEL.match(text) if lead else None
    if not label:
        return _html(text)
    head, rest = label.group().rstrip(), text[len(label.group().rstrip()):]
    opening = "".join(f"<{t}>" for t in lead)
    closing = "".join(f"</{t}>" for t in reversed(lead))
    return f"{opening}{_html(head)}{closing}{_html(rest)}"
