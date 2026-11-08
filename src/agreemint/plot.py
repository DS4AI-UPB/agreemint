"""
Publication figures with matplotlib (``pip install "agreemint[plot]"``).

Each function draws on a given ``ax`` or on a new figure, can save it with ``save=``, and returns the
axes. `figures` writes all figures that apply to a data set, as `Agreement.figures` does.
"""
from __future__ import annotations

import math
from itertools import combinations
from pathlib import Path

import numpy as np

from . import errors
from .colors import DEFAULT_COLORS, DEFAULT_RAMP, ink_on, interpolate, palette, ramp as _ramp_stops, \
    reset_colors, set_colors
from .utils import fixed, require

__all__ = ["pairwise", "confusion", "elements", "blocks", "figures", "set_colors", "reset_colors",
           "PALETTE", "SEQUENTIAL"]

PALETTE = DEFAULT_COLORS
SEQUENTIAL = DEFAULT_RAMP
INK, INK_2, INK_3, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
FORMATS = ("pdf", "png", "svg")
# Keep text as text (TrueType in PDF, real text in SVG) so figures can be edited and searched.
EDITABLE_TEXT = {"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}
ELEMENT_METRICS = (("detection F1", "detection_f1"), ("label agreement, matched", "label_agreement_matched"),
                   ("exact tuple F1", "exact_f1"), ("lenient F1", "lenient_f1"))
TITLE = {"color": INK, "fontsize": 10, "loc": "left"}
AXIS_LABEL = {"color": INK_2, "fontsize": 9}


def _pyplot():
    return require("matplotlib.pyplot", "plotting", '"agreemint[plot]"')


def _axes(ax, size):
    if ax is None:
        _, ax = _pyplot().subplots(figsize=size)
    return ax


def _finish(ax, save, dpi=300):
    if save is not None:
        ax.figure.savefig(save, bbox_inches="tight", dpi=dpi)
    return ax


def _style(ax, grid_axis=None):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_3)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=9, length=3, width=0.8)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def _cmap(stops):
    colors = require("matplotlib.colors", "plotting", '"agreemint[plot]"')
    return colors.LinearSegmentedColormap.from_list("agreemint", stops)


def _text_on(stops, value, vmin, vmax):
    t = 0 if vmax == vmin else (value - vmin) / (vmax - vmin)
    return ink_on(interpolate(stops, t))


def _label(v):
    return "not marked" if v is None else str(v)


def _cell_text(ax, i, j, text, color):
    ax.text(j, i, text, ha="center", va="center", fontsize=9, color=color)


def _matrix_ticks(ax, xlabels, ylabels, *, rotate: bool):
    ax.set_xticks(range(len(xlabels)), xlabels, rotation=45 if rotate else 0, ha="right" if rotate else "center")
    ax.set_yticks(range(len(ylabels)), ylabels)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)


def _pair_matrix(ag, metric):
    names = ag.annotators
    k = len(names)
    matrix = np.full((k, k), np.nan)
    for i, j in combinations(range(k), 2):
        if ag._pair_items(names[i], names[j]):
            matrix[i, j] = matrix[j, i] = ag._metrics(names[i], names[j]).get(metric, float("nan"))
    return matrix


def pairwise(ag, metric: str = "score", *, ax=None, vmin: float | None = None, vmax: float = 1.0, ramp=None,
             save=None):
    """
    Heatmap of a pairwise measure for every pair of annotators.

    Parameters
    ----------
    ag : Agreement
    metric : str
        Any numeric key of `Agreement.pair`, such as ``"score"`` or ``"detection_f1"``.
    ax : matplotlib.axes.Axes, optional
    vmin, vmax : float
        Color scale limits (``vmin`` defaults to ``min(0, lowest value)``).
    ramp : list of colors, optional
    save : str or path, optional
        File to save the figure to.

    Returns
    -------
    matplotlib.axes.Axes
    """
    stops = _ramp_stops(ramp)
    names = [str(n) for n in ag.annotators]
    k = len(names)
    matrix = _pair_matrix(ag, metric)
    ax = _axes(ax, (1.2 + 0.7 * k, 0.9 + 0.6 * k))
    finite = matrix[np.isfinite(matrix)]
    lo = vmin if vmin is not None else min(0.0, float(finite.min()) if finite.size else 0.0)
    image = ax.imshow(np.ma.masked_invalid(matrix), cmap=_cmap(stops), vmin=lo, vmax=vmax)
    for i in range(k):
        for j in range(k):
            if i == j:
                _cell_text(ax, i, j, "—", INK_3)
            elif np.isfinite(matrix[i, j]):
                _cell_text(ax, i, j, fixed(matrix[i, j], 2), _text_on(stops, matrix[i, j], lo, vmax))
    _matrix_ticks(ax, names, names, rotate=k > 4)
    bar = ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.set_title(f"{metric.replace('_', ' ')} by annotator pair", **TITLE)
    return _finish(ax, save)


def confusion(ag, a=None, b=None, *, matched: bool = False, normalize: bool = False, ax=None, ramp=None,
              save=None):
    """
    Heatmap of the label confusion matrix, with "not marked" as a category.

    Parameters
    ----------
    ag : Agreement
    a, b : hashable, optional
        Two annotators, or neither to pool all pairs.
    matched : bool
        Only units both annotators marked.
    normalize : bool
        Divide each row by its total.
    ax, ramp, save
        As in `pairwise`.

    Returns
    -------
    matplotlib.axes.Axes
    """
    stops = _ramp_stops(ramp)
    matrix, labels = ag.confusion(a, b, matched=matched)
    if normalize:
        with np.errstate(invalid="ignore", divide="ignore"):
            matrix = matrix / matrix.sum(axis=1, keepdims=True)
    k = len(labels)
    ax = _axes(ax, (1.6 + 0.65 * k, 1.2 + 0.55 * k))
    vmax = (float(np.nanmax(matrix)) if matrix.size else 1.0) or 1.0
    ax.imshow(matrix, cmap=_cmap(stops), vmin=0, vmax=vmax)
    for i in range(k):
        for j in range(k):
            v = matrix[i, j]
            if np.isfinite(v) and v > 0:
                _cell_text(ax, i, j, f"{v:.2f}" if normalize else f"{int(v)}", _text_on(stops, v, 0, vmax))
    names = [_label(v) for v in labels]
    _matrix_ticks(ax, names, names, rotate=True)
    ax.set_ylabel(str(a) if a is not None else "first annotator of each pair", **AXIS_LABEL)
    ax.set_xlabel(str(b) if b is not None else "second annotator", **AXIS_LABEL)
    ax.set_title("label confusion" + (" (matched units)" if matched else ""), **TITLE)
    return _finish(ax, save)


def _element_values(ag, a, b) -> dict:
    values = {}
    if not ag.scheme.single:
        for method, name in ((ag.value_set_f1, "value-set F1"), (ag.conditional_agreement, "conditional")):
            try:
                found = method(a, b)
            except ValueError:
                continue
            values.update({f"{f} ({name})": v.conditional_agreement if isinstance(v, dict) else v
                           for f, v in found.items()})
    for label, key in ELEMENT_METRICS:
        try:
            values[label] = ag._scalar(key, a, b)
        except ValueError:
            continue
    return values


def elements(ag, a=None, b=None, *, ax=None, colors=None, save=None):
    """
    Bar chart of agreement by field and by stage: value-set F1 of each identity field, conditional agreement of each
    field (on the units matched on all the other fields), detection F1, label agreement on matched units,
    exact-tuple F1 and lenient F1.

    Parameters
    ----------
    ag : Agreement
    a, b : hashable, optional
        Two annotators, or neither for means over pairs.
    ax, save
        As in `pairwise`.
    colors : list of colors, optional
        The first color fills the bars.

    Returns
    -------
    matplotlib.axes.Axes
    """
    values = _element_values(ag, a, b)
    if not values:
        raise errors.elements_need_structure()
    names = list(values)[::-1]
    scores = np.array([values[n] for n in names], dtype=float)
    ax = _axes(ax, (6, 0.45 * len(names) + 0.9))
    ax.barh(range(len(names)), np.nan_to_num(scores), height=0.55, color=palette(colors)[0])
    for i, x in enumerate(scores):
        missing = math.isnan(x)
        ax.text((0 if missing else x) + 0.01, i, "n/a" if missing else f"{x:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlim(0, 1.08)
    _style(ax, "x")
    ax.set_title("where annotators agree", **TITLE)
    return _finish(ax, save)


def _plot_block_line(ax, name, scores, color, label_end: bool):
    x = np.arange(1, len(scores) + 1)
    ax.plot(x, scores, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor="white",
            markeredgewidth=1.5, label=str(name))
    if label_end and np.isfinite(scores[-1]):
        ax.annotate(str(name), (x[-1], scores[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK)


def _plot_threshold(ax, threshold):
    ax.axhline(threshold, color=INK_3, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate(f"threshold {threshold:g}", (1, threshold), xycoords=("axes fraction", "data"),
                xytext=(-2, -4), textcoords="offset points", fontsize=8, color=INK_2, ha="right", va="top")


def blocks(ag, reference, block_size: int, *, metric: str = "score", threshold: float | None = None, ax=None,
           colors=None, save=None):
    """
    Line chart of each annotator's agreement with a reference over consecutive blocks of items.

    Parameters
    ----------
    ag : Agreement
    reference : hashable
        The reference annotator.
    block_size : int
        Items per block.
    metric : str
        Measure to plot (default the headline score).
    threshold : float, optional
        Drawn as a dashed line.
    ax, colors, save
        As in `elements`.

    Returns
    -------
    matplotlib.axes.Axes
    """
    colors = palette(colors)
    results = ag.against(reference, block_size=block_size, bootstrap=0)
    ax = _axes(ax, (6.5, 3.2))
    names = [n for n in ag.annotators if n != reference]
    for k, name in enumerate(names):
        found = results[name].get("blocks", [])
        if found:
            color = colors[k] if k < len(colors) else INK_3
            _plot_block_line(ax, name, [b.get(metric, float("nan")) for b in found], color, len(names) <= 4)
    if threshold is not None:
        _plot_threshold(ax, threshold)
    ax.set_xlabel(f"block of {block_size} items, in each annotator's order", **AXIS_LABEL)
    ax.set_ylabel(metric.replace("_", " "), **AXIS_LABEL)
    ax.xaxis.get_major_locator().set_params(integer=True)
    lo_x, hi_x = ax.get_xlim()
    ax.set_xlim(lo_x, hi_x + 0.12 * (hi_x - lo_x))
    _style(ax, "y")
    if len(names) >= 2:
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.2),
                  ncol=min(len(names), 6), handlelength=1.5)
    ax.set_title(f"agreement with {reference} over time", **TITLE)
    return _finish(ax, save)


def _formats(format) -> list[str]:
    formats = [format] if isinstance(format, str) else list(format)
    formats = [f.lower().lstrip(".") for f in formats]
    if not formats or any(f not in FORMATS for f in formats):
        raise errors.invalid_choice("format", format, FORMATS)
    return formats


def _safe(name) -> str:
    keep = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(name))
    return keep or "reference"


def _figure_jobs(ag, reference, block_size, threshold, colors, ramp) -> list[tuple]:
    jobs = []
    structured = not ag.scheme.single
    if len(ag.annotators) >= 3:
        jobs.append(("pairwise_score", lambda: pairwise(ag, "score", ramp=ramp)))
        if structured and not ag.scheme.presence:
            jobs.append(("pairwise_detection_f1", lambda: pairwise(ag, "detection_f1", ramp=ramp)))
    if len(ag.confusion()[1]) >= 2:
        jobs.append(("confusion", lambda: confusion(ag, normalize=True, ramp=ramp)))
    if structured:
        jobs.append(("elements", lambda: elements(ag, colors=colors)))
    if reference is not None and block_size:
        jobs.append((f"blocks_{_safe(reference)}",
                     lambda: blocks(ag, reference, block_size, threshold=threshold, colors=colors)))
    return jobs


def figures(ag, outdir="agreemint_figures", *, format="pdf", reference=None, block_size: int | None = None,
            threshold: float | None = None, colors=None, ramp=None, dpi: int = 300) -> list[Path]:
    """
    Write every figure that applies to a data set; see `Agreement.figures`.

    Returns
    -------
    list of pathlib.Path
    """
    plt = _pyplot()
    formats = _formats(format)
    palette(colors)
    _ramp_stops(ramp)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    with plt.rc_context(EDITABLE_TEXT):
        for name, draw in _figure_jobs(ag, reference, block_size, threshold, colors, ramp):
            ax = draw()
            for fmt in formats:
                path = out / f"{name}.{fmt}"
                ax.figure.savefig(path, bbox_inches="tight", dpi=dpi)
                written.append(path)
            plt.close(ax.figure)
    return written
