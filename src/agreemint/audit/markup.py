"""HTML helpers of the audit page (internal)."""
from __future__ import annotations

import html

from ..utils import fixed, is_missing

__all__ = ["number", "escape", "shorten", "number_cell", "interval", "table", "details", "lines_of"]


def number(v, digits: int = 2) -> str:
    """A number with ``digits`` decimals, or ``n/a``."""
    return "n/a" if is_missing(v) else fixed(v, digits)


def escape(s) -> str:
    """HTML-escape a value."""
    return html.escape(str(s), quote=True)


def shorten(s, n: int = 90) -> str:
    """Cut a string to ``n`` characters with an ellipsis."""
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def number_cell(v) -> str:
    """A table cell with two decimals shown and four in the tooltip."""
    return f'<span title="{number(v, 4)}">{number(v)}</span>'


def interval(ci) -> str:
    """An interval as ``low–high``."""
    return f"{number(ci[0])}–{number(ci[1])}"


def lines_of(values) -> str:
    """Values joined by line breaks (a dash if there are none)."""
    return "<br>".join(values) or "—"


def table(head, rows, cls: str = "") -> str:
    """An HTML table from a header and rows of cell markup."""
    header = "".join(f"<th>{escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return (f'<div class="table-wrap"><table class="{cls}"><thead><tr>{header}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def details(summary, inner) -> str:
    """A collapsible ``<details>`` block."""
    return f"<details><summary>{escape(summary)}</summary>{inner}</details>"
