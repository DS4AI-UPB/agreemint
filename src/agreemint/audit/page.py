"""Assembling the audit page (internal; use `Agreement.audit`)."""
from __future__ import annotations

import datetime as dt
import re
from itertools import combinations

import numpy as np

from ..bootstrap import DEFAULT_CONFIDENCE
from ..colors import current_colors, palette, ramp as ramp_stops
from ..metrics import COUNT_MEASURES, ci_label, lookup, measure_name
from ..units import strip_direction
from ..utils import check_choice, is_missing
from ..version import __version__
from . import charts
from .download import SCRIPT
from .findings import WARN, field_pairs, findings
from .logo import LOGO
from .markup import details, escape, interval, lines_of, number, number_cell, shorten, table
from .theme import CSS, color_overrides

__all__ = ["audit_html"]

MAX_CONFUSION_LABELS = 25
MAX_TABLE_LABELS = 50
THEMES = ("light", "dark")
DOWNLOAD_BUTTONS = ("<div class='dl'>"
                    "<button type='button' data-format='png' title='The chart as a PNG image'>Download PNG</button>"
                    "<button type='button' data-format='svg' title='The chart as an SVG image'>Download SVG</button>"
                    "</div>")
DECOMPOSITION = (("detection_f1", "detection F1"), ("label_agreement_matched", "label agreement, matched"),
                 ("exact_f1", "exact tuple F1"), ("lenient_f1", "lenient span F1"))

PAIRS_NOTE = ("<h2>Annotator pairs</h2><p class='note'>The headline for every pair, on the items both finished, then "
              "the diagnostics, each with the signature of its settings below the table. Hover a cell for the "
              "details.</p>")
ELEMENTS_NOTE = ("<h2>Where annotators agree</h2><p class='note'>Conditional agreement is the agreement on a "
                 "field among the units that agree on every other field (tuple F1 divided by the tuple F1 that "
                 "leaves the field out), with the matched pairs behind it. Value-set F1 compares the set of values "
                 "each annotator used for an identity field (the aspects, the opinions). Detection F1 asks whether "
                 "the same units were marked; label agreement whether units both marked got the same label; exact "
                 "F1 requires the whole tuple to match; lenient F1 accepts overlapping spans. Means over annotator "
                 "pairs.</p>")
CONFUSION_NOTE = ("<h2>Label confusion</h2><p class='note'>Rows: the first annotator of each pair; columns: the "
                  "second; all pairs pooled. Each row shows how that annotator's label was labelled by the other. "
                  "\"not marked\" collects units only one of them marked.</p>")
LABELS_NOTE = ("<h2>Agreement per label</h2><p class='note'>Specific agreement: twice the units both annotators "
               "gave a label over the units each gave it, which is F1 for that label alone. Means over annotator "
               "pairs, as in the report; the last column counts every annotator's units with the label.</p>")
ONE_SIDED_NOTE = ("<h2>Argument pairs linked by one annotator</h2><p class='note'>Relations whose two arguments only "
                  "one annotator linked. Missing relations are common even in curated data, as re-annotating DocRED "
                  "showed (Huang et al. 2022); the pairs both linked are compared on their relation type and "
                  "direction above.</p>")
DISAGREEMENTS_NOTE = ("<h2>Disagreements to adjudicate</h2><p class='note'>Items where the two annotations differ: "
                      "units only one annotator marked, and units both marked with different labels.</p>")


def _file_name(text) -> str:
    """A file name made of the letters, digits, dashes and underscores of ``text``."""
    return re.sub(r"[^\w-]+", "_", str(text)).strip("_") or "chart"


def _figure(name, chart: str) -> str:
    """A chart with its download buttons; ``name`` is the file name of the downloaded image."""
    return f"<figure class='fig' data-name='{escape(_file_name(name))}'>{DOWNLOAD_BUTTONS}{chart}</figure>"


class _AuditPage:
    def __init__(self, ag, *, reference, block_size, threshold, title, max_examples, colors, ramp, theme):
        check_choice("theme", theme, THEMES)
        self.theme = theme
        self.ag, self.scheme = ag, ag.scheme
        self.reference, self.block_size, self.threshold = reference, block_size, threshold
        self.max_examples = max_examples
        self.stops = ramp_stops(ramp)
        self.n_colors = len(palette(colors))
        self.colors = colors if colors is not None else current_colors()
        self.report = ag.report()
        self.against = (ag.against(reference, block_size=block_size, threshold=threshold)
                        if reference is not None else None)
        self.title = title or f"Agreement audit: {self.scheme.name}"
        self.names = ag.annotators
        # Label of the intervals, following the confidence level chosen for the Agreement object.
        self.ci = ci_label(getattr(ag, "confidence", DEFAULT_CONFIDENCE), getattr(ag, "ci_method", "percentile"))

    def render(self) -> str:
        """The whole page as one HTML string."""
        sections = (self._head, self._tiles, self._findings, self._pairs, self._elements, self._confusion,
                    self._labels, self._reference, self._one_sided, self._disagreements, self._methods, self._footer)
        return "".join(section() for section in sections)

    def _head(self) -> str:
        s = self.scheme
        read = "".join(f"<li>{escape(line)}</li>" for line in self.ag.summary.lines()[1:])
        return (f"<!doctype html><html lang='en' data-theme='{self.theme}'><head><meta charset='utf-8'>"
                "<meta name='viewport' content='width=device-width,initial-scale=1'>"
                f"<title>{escape(self.title)}</title>"
                f"<style>{CSS}{color_overrides(self.colors)}</style></head>"
                f"<body><main><header><div><h1>{escape(self.title)}</h1>"
                f"<p class='sub'>{len(self.names)} annotators · {len(self.ag.items)} items · scheme "
                f"<code>{escape(s.name)}</code> (unit = {escape(', '.join(s.identity) or 'the item')}; "
                f"label = {escape(s.label or 'presence only')})</p>"
                f"{f'<ul class=read>{read}</ul>' if read else ''}</div><div class='brand'>{LOGO}</div></header>")

    def _tile_list(self) -> list[tuple]:
        mean, dataset = self.report.mean, self.report.dataset
        intervals = [p["score_ci"] for p in self.report.pairs.values() if "score_ci" in p]
        headline = measure_name(self.scheme.headline)
        note = (f"{self.ci} {interval(intervals[0])}" if len(intervals) == 1
                else f"over {len(self.report.pairs)} pairs")
        tiles = [(f"mean {headline}", mean.get("score"), note)]
        if self.scheme.symmetric and "argument_pair_f1" in mean:
            tiles.append(("argument-pair F1", mean.get("argument_pair_f1"), "same pairs linked"))
            tiles.append(("relation agreement", mean.get("relation_agreement"), "type, on pairs both linked"))
        elif "detection_f1" in mean and self.scheme.headline != "detection_f1":
            tiles.append(("detection F1", mean.get("detection_f1"), "same units marked"))
        if "label_agreement_matched" in mean and not self.scheme.symmetric:
            tiles.append(("label agreement", mean.get("label_agreement_matched"), "on units both marked"))
        if dataset.get("krippendorff_alpha") is not None:
            tiles.append(("Krippendorff's alpha", dataset.get("krippendorff_alpha"), "all annotators"))
        elif "observed_agreement" in mean:
            tiles.append(("observed agreement", mean.get("observed_agreement"), "no chance correction"))
        return tiles

    def _tiles(self) -> str:
        signature = (f"<p class='sig'>headline signature: <code>{escape(self.report.signature(self.scheme.headline))}"
                     f"</code></p>" if self.report.pairs else "")
        return "<div class='tiles'>" + "".join(
            f"<div class='tile'><div class='k'>{escape(k)}</div><div class='v'>{number(v)}</div>"
            f"<div class='d'>{escape(d)}</div></div>" for k, v, d in self._tile_list()) + "</div>" + signature

    def _findings(self) -> str:
        items = findings(self.ag, self.report, self.against, self.threshold)
        return "<h2>Findings</h2>" + "".join(
            f"<div class='finding {level}'><span class='tag'>{'check' if level == WARN else 'note'}</span>{text}</div>"
            for level, text in items)

    def _pairs(self) -> str:
        if not self.report.pairs:
            return ""
        heat = _figure("pairwise_score", self._pair_heatmap()) if len(self.names) > 2 else ""
        return PAIRS_NOTE + heat + self._pair_table()

    def _pair_heatmap(self) -> str:
        names, k = self.names, len(self.names)
        values = [[None] * k for _ in range(k)]
        info = {}
        for (a, b), pm in self.report.pairs.items():
            i, j = names.index(a), names.index(b)
            values[i][j] = values[j][i] = pm["score"]
            info[(i, j)] = info[(j, i)] = pm
        lo = min([0.0] + [v for row in values for v in row if not is_missing(v)])

        def tip(i, j, v):
            pm = info[(i, j)]
            extra = f", {self.ci} {interval(pm['score_ci'])}" if "score_ci" in pm else ""
            return (f"{names[i]} vs {names[j]}: {measure_name(self.scheme.headline)} {number(v, 3)}{extra}, "
                    f"{pm['n_items']} items")

        labels = [str(n) for n in names]
        return charts.heatmap(labels, labels, values, lo=lo, hi=1.0, tip=tip, stops=self.stops)

    def _pair_cell(self, pm, key: str) -> str:
        value, ci = lookup(pm, key, self.scheme.headline)
        if key.split(".")[0] in COUNT_MEASURES:
            return "n/a" if value is None else escape(f"{value:g}")
        interval_text = (f" <span class='muted-t nowrap'>[{number(ci[0])}, {number(ci[1])}]</span>"
                         if ci is not None else "")
        return number_cell(value) + interval_text

    def _pair_table(self) -> str:
        rep = self.report
        keys = [k for k, _ in rep.measures()]
        marks = {k: n for n, k in enumerate(keys[1:], start=1)}
        rows = [[f"<span class='nowrap'>{escape(a)} – {escape(b)}</span>", str(pm["n_items"])]
                + [self._pair_cell(pm, k) for k in keys] for (a, b), pm in rep.pairs.items()]
        if len(rep.pairs) > 1:
            rows.append(["mean over pairs", ""] + [self._pair_cell(rep.mean, k) for k in keys])
        head = ["pair", "items"] + [measure_name(k) + (f" [{marks[k]}]" if k in marks else " (headline)")
                                    for k in keys]
        signatures = "".join(f"<li value='{marks[k]}'><code>{escape(rep.signature(k))}</code></li>"
                             for k in keys[1:])
        return table(head, rows) + (details("Signatures of the diagnostics", f"<ol class='sigs'>{signatures}</ol>")
                                    if signatures else "")

    def _element_bars(self) -> list[tuple]:
        mean = self.report.mean
        pairs = field_pairs(self.report)
        items = [(f"{f} (conditional, {pairs.get(f, 0)} pairs)", v)
                 for f, v in mean.get("conditional_agreement", {}).items()]
        items += [(f"{f} (value-set F1)", v) for f, v in mean.get("value_set_f1", {}).items()]
        items += [(label, mean[key]) for key, label in DECOMPOSITION if key in mean]
        items += [(f"{a} agreement", mean[f"{a}_agreement"]) for a in self.scheme.attributes
                  if f"{a}_agreement" in mean]
        return items

    def _elements(self) -> str:
        if self.scheme.single:
            return ""
        items = self._element_bars()
        return ELEMENTS_NOTE + _figure("elements", charts.bars(items)) if items else ""

    def _confusion(self) -> str:
        matrix, labels = self.ag.confusion()
        k = len(labels)
        if not 2 <= k <= MAX_CONFUSION_LABELS:
            return ""
        shown = ["not marked" if v is None else str(v) for v in labels]
        totals = matrix.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(totals > 0, matrix / np.where(totals > 0, totals, 1), np.nan)
        values = [[None if matrix[i, j] == 0 else float(share[i, j]) for j in range(k)] for i in range(k)]
        heat = charts.heatmap(shown, shown, values, lo=0.0, hi=1.0, fmt=lambda v: f"{v:.0%}",
                              tip=lambda i, j, v: f"{shown[i]} → {shown[j]}: {int(matrix[i, j])} units "
                                                  f"({v:.0%} of the row)",
                              stops=self.stops)
        rows = [[escape(shown[i])] + [str(int(matrix[i, j])) for j in range(k)] for i in range(k)]
        return CONFUSION_NOTE + _figure("confusion", heat) + details("Counts as a table", table([""] + shown, rows))

    def _labels(self) -> str:
        per_label = self.report.labels
        if not per_label:
            return ""
        if not 1 <= len(per_label) <= MAX_TABLE_LABELS:
            return ""
        with_kappa = any("kappa" in m for m in per_label.values())
        head = ["label", "specific agreement", self.ci] + (["kappa", self.ci] if with_kappa else []) + ["units"]
        rows = []
        for label, m in per_label.items():
            row = [escape(label), number_cell(m["specific_agreement"]), self._interval_cell(m, "specific_agreement")]
            if with_kappa:
                row += [number_cell(m.get("kappa")), self._interval_cell(m, "kappa")]
            rows.append(row + [str(m["units"])])
        signature = f"<p class='sig'>signature: <code>{escape(self.report.signature('specific_agreement'))}</code></p>"
        return LABELS_NOTE + table(head, rows) + signature

    @staticmethod
    def _interval_cell(metrics, key: str) -> str:
        return interval(metrics[f"{key}_ci"]) if f"{key}_ci" in metrics else "—"

    def _reference_row(self, name, result) -> list[str]:
        if not result.get("n_items"):
            return [escape(name), "0"] + ["n/a"] * 3
        status = ("" if result.get("passes") is None else
                  "<span class='pass'>✓ passes</span>" if result["passes"] else "<span class='fail'>✗ below</span>")
        ci = interval(result["score_ci"]) if "score_ci" in result else "n/a"
        return [escape(name), str(result["n_items"]), number_cell(result["score"]), ci, status]

    def _reference(self) -> str:
        if not self.against:
            return ""
        rows = [self._reference_row(n, r) for n, r in self.against.items()]
        head = ["annotator", "items", measure_name(self.scheme.headline), self.ci, "status"]
        out = f"<h2>Against the reference: {escape(self.reference)}</h2>" + table(head, rows)
        return out + (self._blocks() if self.block_size else "")

    def _blocks(self) -> str:
        series = {str(n): [b["score"] for b in r.get("blocks", [])] for n, r in self.against.items()}
        if not any(len(v) >= 2 for v in series.values()):
            return ""
        size = self.block_size
        note = (f"<p class='note'>Score on consecutive blocks of {size} items, in each annotator's "
                f"order; a last block shorter than {size / 2:g} items joins the one before it. A rising line "
                f"shows learning; a falling one, drift.</p>")
        chart = charts.lines(series, threshold=self.threshold, xlabel=f"block of {size} items",
                             n_colors=self.n_colors)
        width = max(len(v) for v in series.values())
        rows = [[escape(n)] + [number(v) for v in vs] for n, vs in series.items()]
        return note + _figure(f"blocks_{self.reference}", chart) + details(
            "Blocks as a table", table(["annotator"] + [str(i + 1) for i in range(width)], rows))

    def _compared_pairs(self) -> list[tuple]:
        if self.reference is not None:
            return [(self.reference, n) for n in self.names if n != self.reference]
        return list(combinations(self.names, 2))

    def _disagreement_row(self, d, a, b) -> list[str]:
        changed = [f"{escape(k)}: {escape(d[a][k])} → {escape(d[b][k])}" for k in d["label_differs"]]
        return [escape(shorten(d["item"])),
                lines_of(f"{escape(k)} ({escape(d[a][k])})" for k in d[f"only_{a}"]),
                lines_of(f"{escape(k)} ({escape(d[b][k])})" for k in d[f"only_{b}"]),
                lines_of(changed)]

    def _disagreement_block(self, a, b) -> str:
        found = self.ag.disagreements(a, b)
        if not found:
            return ""
        rows = [self._disagreement_row(d, a, b) for d in found[:self.max_examples]]
        count = (f" (first {self.max_examples} of {len(found)})" if len(found) > self.max_examples
                 else f" ({len(found)})")
        return details(f"{a} vs {b}: items to adjudicate{count}",
                       table(["item", f"only {a}", f"only {b}", "different label"], rows))

    def _one_sided_block(self, a, b) -> str:
        rows = [[escape(shorten(d["item"])), escape(unit), escape(strip_direction(d[who][unit])), escape(who)]
                for d in self.ag.disagreements(a, b) for who in (a, b) for unit in d[f"only_{who}"]]
        if not rows:
            return ""
        count = (f"first {self.max_examples} of {len(rows)}" if len(rows) > self.max_examples else str(len(rows)))
        return details(f"{a} vs {b}: argument pairs linked by one annotator ({count})",
                       table(["item", "arguments", "relation", "linked by"], rows[:self.max_examples]))

    def _one_sided(self) -> str:
        if not (self.scheme.symmetric and self.scheme.label):
            return ""
        blocks = "".join(self._one_sided_block(a, b) for a, b in self._compared_pairs())
        return ONE_SIDED_NOTE + blocks if blocks else ""

    def _disagreements(self) -> str:
        blocks = "".join(self._disagreement_block(a, b) for a, b in self._compared_pairs())
        return DISAGREEMENTS_NOTE + blocks if blocks else ""

    def _methods(self) -> str:
        s, ag = self.scheme, self.ag
        modes = ", ".join(f"{f}: {mode}" for f, mode in ag.span_modes.items()) or "none"
        attributes = f"; attributes: <code>{escape(', '.join(s.attributes))}</code>" if s.attributes else ""
        closed = f"; closed set of {len(s.universe)} units (unchosen units count as agreement)" if s.closed else ""
        case = "; case- and whitespace-insensitive" if not s.case_sensitive else ""
        undefined = "1.0 when agreement is perfect" if ag.degenerate == "one" else "n/a"
        method = "BCa" if getattr(ag, "ci_method", "percentile") == "bca" else "percentile"
        headline = (f"<li>Headline: {escape(measure_name(s.headline))}, signature "
                    f"<code>{escape(self.report.signature(s.headline))}</code>.</li>" if self.report.pairs else "")
        return ("<h2>How these numbers were computed</h2><ul class='note'>"
                f"<li>Unit identity: <code>{escape(', '.join(s.identity) or 'item')}</code>; label: "
                f"<code>{escape(s.label or 'presence')}</code>{attributes}{closed}.</li>"
                f"<li>Spans compared by {escape(modes)}{case}.</li>"
                "<li>Two annotators are compared on the items both finished; "
                "an empty annotation counts as finished.</li>"
                f"<li>Undefined coefficients (a single category throughout): reported as {undefined}.</li>"
                f"<li>Intervals: {method} bootstrap over items, {ag.bootstrap} resamples, seed {ag.seed}.</li>"
                f"{headline}</ul>")

    def _footer(self) -> str:
        return (f"<footer>agreemint {__version__} · generated {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}</footer>"
                f"</main><script>{SCRIPT}</script></body></html>")


def audit_html(ag, *, reference=None, block_size=None, threshold=None, title=None, max_examples: int = 25,
               colors=None, ramp=None, theme: str = "light") -> str:
    """The audit page of an `Agreement` as an HTML string; see `Agreement.audit`."""
    return _AuditPage(ag, reference=reference, block_size=block_size, threshold=threshold, title=title,
                      max_examples=max_examples, colors=colors, ramp=ramp, theme=theme).render()
