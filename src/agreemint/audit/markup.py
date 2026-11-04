from __future__ import annotations

import html

from ..utils import is_missing

__all__ = ["number", "escape", "shorten", "number_cell", "interval", "table", "details", "lines_of"]


def number(v, digits: int = 2) -> str:
    return "n/a" if is_missing(v) else f"{v:.{digits}f}"


def escape(s) -> str:
    return html.escape(str(s), quote=True)


def shorten(s, n: int = 90) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def number_cell(v) -> str:
    return f'<span title="{number(v, 4)}">{number(v)}</span>'


def interval(ci) -> str:
    return f"{number(ci[0])}–{number(ci[1])}"


def lines_of(values) -> str:
    return "<br>".join(values) or "—"


def table(head, rows, cls: str = "") -> str:
    header = "".join(f"<th>{escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return (f'<div class="table-wrap"><table class="{cls}"><thead><tr>{header}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def details(summary, inner) -> str:
    return f"<details><summary>{escape(summary)}</summary>{inner}</details>"
