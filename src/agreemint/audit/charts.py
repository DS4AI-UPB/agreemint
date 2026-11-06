"""Inline SVG charts of the audit page (internal)."""
from __future__ import annotations

import math

import numpy as np

from ..colors import DEFAULT_RAMP, ink_on, interpolate
from ..utils import is_missing
from .markup import escape, number, shorten
from .theme import SERIES

__all__ = ["heatmap", "bars", "lines"]

TICK_LABEL = 22


def _svg(width, height, body: list[str]) -> str:
    return (f'<svg class="chart" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img">'
            + "".join(body) + "</svg>")


def _row_label(x, y, text) -> str:
    return f'<text class="tick" x="{x}" y="{y}" text-anchor="end" dominant-baseline="middle">{text}</text>'


def _heat_cell(x0, y0, size, value, t, title, fmt, stops) -> str:
    fill = interpolate(stops, t)
    return (f'<g class="mark"><title>{escape(title)}</title>'
            f'<rect x="{x0 + 1}" y="{y0 + 1}" width="{size - 2}" height="{size - 2}" rx="4" fill="{fill}"/>'
            f'<text x="{x0 + size / 2}" y="{y0 + size / 2}" text-anchor="middle" dominant-baseline="middle" '
            f'fill="{ink_on(fill)}" class="val">{escape(fmt(value))}</text></g>')


def _empty_cell(x0, y0, size) -> str:
    return f'<rect class="cell-empty" x="{x0 + 1}" y="{y0 + 1}" width="{size - 2}" height="{size - 2}" rx="4"/>'


def heatmap(rows, cols, values, *, lo=0.0, hi=1.0, fmt=number, tip=None, cell=54, label_w=None, stops=None) -> str:
    """An SVG heatmap of a matrix of values, with a tooltip per cell."""
    stops = stops or DEFAULT_RAMP
    label_w = label_w or min(170, 12 + 7 * max([len(str(r)) for r in rows] + [4]))
    longest = max([len(shorten(c, TICK_LABEL)) for c in cols] + [4])
    top = 18 + 4.6 * longest
    width, height = label_w + cell * len(cols) + 6 + 5.5 * longest, top + cell * len(rows) + 4
    body = []
    for j, c in enumerate(cols):
        x = label_w + cell * j + cell / 2
        body.append(f'<text class="tick" transform="translate({x - 4},{top - 8}) rotate(-40)">'
                    f'{escape(shorten(c, TICK_LABEL))}</text>')
    for i, r in enumerate(rows):
        body.append(_row_label(label_w - 8, top + cell * i + cell / 2, escape(shorten(r, TICK_LABEL))))
        for j in range(len(cols)):
            v = values[i][j]
            x0, y0 = label_w + cell * j, top + cell * i
            if is_missing(v):
                body.append(_empty_cell(x0, y0, cell))
                continue
            t = 0.0 if hi == lo else (v - lo) / (hi - lo)
            title = tip(i, j, v) if tip else f"{rows[i]} × {cols[j]}: {fmt(v)}"
            body.append(_heat_cell(x0, y0, cell, v, t, title, fmt, stops))
    return _svg(width, height, body)


def _vertical_grid(label_w, bar_w, height) -> list[str]:
    out = []
    for g in (0, 0.25, 0.5, 0.75, 1.0):
        x = label_w + bar_w * g
        out.append(f'<line class="grid" x1="{x}" x2="{x}" y1="0" y2="{height - 20}"/>'
                   f'<text class="tick" x="{x}" y="{height - 6}" text-anchor="middle">{g:g}</text>')
    return out


def _bar(label, value, label_w, bar_w, y) -> str:
    length = max(2.0, bar_w * max(0.0, min(1.0, value)))
    return (f'<g class="mark"><title>{escape(label)}: {number(value, 3)}</title>'
            f'<rect x="{label_w}" y="{y}" width="{length}" height="18" rx="4" fill="var(--s1)"/>'
            f'<rect x="{label_w}" y="{y - 5}" width="{bar_w}" height="28" fill="transparent"/></g>'
            f'<text class="val-ink" x="{label_w + length + 6}" y="{y + 9}" dominant-baseline="middle">'
            f'{number(value)}</text>')


def bars(items, *, width=560) -> str:
    """An SVG horizontal bar chart of ``(label, value)`` pairs on a 0-1 scale."""
    label_w = min(230, 14 + 7 * max(len(k) for k, _ in items))
    bar_w, row = width - label_w - 60, 30
    height = row * len(items) + 26
    body = _vertical_grid(label_w, bar_w, height)
    for i, (label, value) in enumerate(items):
        y = row * i + 6
        body.append(_row_label(label_w - 8, y + 9, escape(label)))
        if is_missing(value):
            body.append(f'<text class="muted" x="{label_w + 4}" y="{y + 9}" dominant-baseline="middle">n/a</text>')
        else:
            body.append(_bar(label, value, label_w, bar_w, y))
    return _svg(width, height, body)


class _LinePlot:
    LEFT, RIGHT, TOP, BOTTOM = 44, 110, 14, 34

    def __init__(self, series: dict, threshold, width, height):
        self.width, self.height = width, height
        self.plot_w = width - self.LEFT - self.RIGHT
        self.plot_h = height - self.TOP - self.BOTTOM
        self.n = max((len(v) for v in series.values()), default=0)
        finite = [y for v in series.values() for y in v if not is_missing(y)]
        self.lo = math.floor(min([0.0] + finite + ([threshold] if threshold is not None else [])) * 4) / 4
        self.hi = 1.0

    def x(self, i) -> float:
        """Horizontal position of block ``i``."""
        return self.LEFT + (self.plot_w * (i / (self.n - 1)) if self.n > 1 else self.plot_w / 2)

    def y(self, v) -> float:
        """Vertical position of value ``v``."""
        span = self.hi - self.lo if self.hi > self.lo else 1
        return self.TOP + self.plot_h * (1 - (v - self.lo) / span)

    def axes(self, xlabel) -> list[str]:
        """Grid lines, ticks and axis label."""
        left, right = self.LEFT, self.LEFT + self.plot_w
        out = [f'<line class="grid" x1="{left}" x2="{right}" y1="{self.y(g)}" y2="{self.y(g)}"/>'
               f'<text class="tick" x="{left - 6}" y="{self.y(g)}" text-anchor="end" dominant-baseline="middle">'
               f'{g:.2f}</text>' for g in np.arange(self.lo, self.hi + 1e-9, 0.25)]
        out += [f'<text class="tick" x="{self.x(i)}" y="{self.TOP + self.plot_h + 16}" text-anchor="middle">'
                f'{i + 1}</text>' for i in range(self.n)]
        out.append(f'<text class="tick" x="{left + self.plot_w / 2}" y="{self.height - 4}" '
                   f'text-anchor="middle">{escape(xlabel)}</text>')
        return out

    def threshold(self, threshold) -> str:
        """The dashed threshold line and its label."""
        left, right, y = self.LEFT, self.LEFT + self.plot_w, self.y(threshold)
        return (f'<line class="threshold" x1="{left}" x2="{right}" y1="{y}" y2="{y}"/>'
                f'<text class="muted" x="{right - 4}" y="{y + 13}" text-anchor="end">threshold {threshold:g}</text>')

    def series(self, name, ys, color, label_end: bool) -> list[str]:
        """The line, points and end label of one annotator."""
        points = [(i, self.x(i), self.y(v), v) for i, v in enumerate(ys) if not is_missing(v)]
        if not points:
            return []
        path = " ".join(f"{'M' if k == 0 else 'L'}{x:.1f},{y:.1f}" for k, (_, x, y, _) in enumerate(points))
        out = [f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>']
        out += [f'<g class="mark"><title>{escape(name)}, block {i + 1}: {number(v, 3)}</title>'
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="12" fill="transparent"/>'
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" '
                f'stroke="var(--surface)" stroke-width="2"/></g>'
                for i, x, y, v in points]
        if label_end:
            _, x, y, _ = points[-1]
            out.append(f'<text class="val-ink" x="{x + 10}" y="{y}" dominant-baseline="middle">'
                       f'{escape(shorten(name, 14))}</text>')
        return out


def _legend(names, n_colors) -> str:
    keys = "".join(f'<span class="key"><i style="background:var(--s{k + 1})"></i>{escape(n)}</span>'
                   for k, n in enumerate(names) if k < n_colors)
    return f'<div class="legend">{keys}</div>'


def lines(series: dict, *, threshold=None, width=640, height=260, xlabel="block", n_colors=SERIES) -> str:
    """An SVG line chart of one series per annotator over blocks, with an optional threshold."""
    plot = _LinePlot(series, threshold, width, height)
    body = plot.axes(xlabel)
    if threshold is not None:
        body.append(plot.threshold(threshold))
    n_colors = min(n_colors, SERIES)
    for k, (name, ys) in enumerate(series.items()):
        color = f"var(--s{k + 1})" if k < n_colors else "var(--ink-3)"
        body += plot.series(name, ys, color, label_end=len(series) <= 4)
    svg = _svg(width, height, body)
    return svg + _legend(series, n_colors) if len(series) > 1 else svg
