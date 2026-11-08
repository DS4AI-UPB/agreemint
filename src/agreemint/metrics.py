"""
Result containers: `Metrics` (one comparison) and `Report` (all pairs and the whole data set).

A report gives the scheme's headline measure first, then its diagnostics (`Scheme.headline`, `Scheme.diagnostics`),
and every number with a signature that says how it was computed (`agreemint.signature`).
"""
from __future__ import annotations

import math
from collections.abc import Sequence

from . import errors
from .bootstrap import DEFAULT_CONFIDENCE
from .utils import NAN, counted, fixed, is_nan, nanmean, require, unique

__all__ = ["Metrics", "Report", "format_value", "passes", "mean_over_pairs", "measure_name", "measure_words",
           "MEASURE_NAMES", "FIELD_MEASURES"]

#: Short names of the measures, for tables and pages; `measure_name` names the others.
MEASURE_NAMES = {
    "score": "score", "cohen_kappa": "kappa", "weighted_kappa_quadratic": "quadratic weighted kappa",
    "weighted_kappa_linear": "linear weighted kappa", "krippendorff_alpha": "alpha", "gwet_ac1": "AC1",
    "scott_pi": "Scott's pi", "observed_agreement": "observed agreement", "macro_f1": "macro F1",
    "item_agreement": "item agreement", "detection_f1": "detection F1", "exact_f1": "exact-tuple F1",
    "lenient_f1": "lenient F1", "label_agreement_matched": "label agreement", "label_kappa_matched": "label kappa",
    "label_alpha_matched": "label alpha", "label_weighted_kappa_quadratic_matched": "label weighted kappa",
    "matched_pairs": "matched pairs", "value_set_f1": "value-set F1", "conditional_agreement": "conditional agreement",
    "conditional_pairs": "pairs", "relation_agreement": "relation agreement", "relation_kappa": "relation kappa",
    "direction_agreement": "direction agreement", "direction_pairs": "direction pairs",
    "pairs_only_one": "pairs linked by one", "mean_absolute_difference": "mean absolute difference",
    "continuous_f1": "continuous F1", "fleiss_kappa": "Fleiss' kappa", "items_all_annotators": "items done by all",
    "specific_agreement": "specific agreement", "kappa": "kappa", "units": "units", "anchored_units": "anchored units",
}
#: How measures are named in sentences, where the short name would be unclear.
MEASURE_WORDS = {"cohen_kappa": "Cohen's kappa", "krippendorff_alpha": "Krippendorff's alpha",
                 "observed_agreement": "observed agreement",
                 "label_agreement_matched": "label agreement on matched units",
                 "label_kappa_matched": "label kappa on matched units"}
#: Diagnostics with one value per field, shown in a table of their own.
FIELD_MEASURES = ("value_set_f1", "conditional_agreement")
COUNT_MEASURES = ("matched_pairs", "direction_pairs", "relation_pairs", "pairs_only_one", "conditional_pairs",
                  "anchored_units")
LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                 "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "|": r"\textbar{}",
                 "<": r"\textless{}", ">": r"\textgreater{}"}
#: Keys that describe how intervals were computed; they are not averaged or listed as metrics.
INTERVAL_KEYS = ("ci_level", "ci_method", "ci_annotators")
MEAN_ROW, ALL_ROW = "mean over pairs", "all annotators"


def measure_name(key: str) -> str:
    """
    The short name of a measure, as tables and pages print it.

    Examples
    --------
    >>> measure_name("exact_f1"), measure_name("value_set_f1.aspect"), measure_name("implicit_agreement")
    ('exact-tuple F1', 'value-set F1 (aspect)', 'implicit agreement')
    >>> measure_name("combination_f1.category+polarity")
    'F1 of category+polarity'
    """
    base, _, part = key.partition(".")
    if base == "combination_f1" and part:
        return f"F1 of {part}"
    name = MEASURE_NAMES.get(base, base.replace("_", " "))
    return f"{name} ({part})" if part else name


def measure_words(key: str) -> str:
    """How a measure is named in a sentence ("Cohen's kappa" rather than "kappa")."""
    return MEASURE_WORDS.get(key, measure_name(key))


def format_value(v) -> str:
    """Format a number, interval or dict of numbers with three decimals, as the printed results do."""
    if isinstance(v, float):
        return "nan" if math.isnan(v) else fixed(v)
    if isinstance(v, tuple) and len(v) == 2 and all(isinstance(x, float) for x in v):
        return f"[{format_value(v[0])}, {format_value(v[1])}]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {format_value(x)}" for k, x in v.items()) + "}"
    return repr(v)


def ci_label(confidence: float, method: str = "percentile") -> str:
    """Label of an interval at the given confidence level, such as ``"95% CI"`` (``"95% BCa CI"`` for BCa)."""
    return f"{100 * confidence:g}% BCa CI" if method == "bca" else f"{100 * confidence:g}% CI"


def _is_interval_key(key: str) -> bool:
    return key.endswith(("_ci", "_ci_undefined", "_ci_method")) or key in INTERVAL_KEYS


def passes(score: float, threshold: float) -> bool | None:
    """Whether a score reaches a threshold; ``None`` if the score is undefined."""
    return None if math.isnan(score) else bool(score >= threshold)


def _is_count(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def mean_over_pairs(pairs: dict) -> dict:
    """
    Mean of every numeric measure (and of every per-field dict) over pairs, ignoring ``nan``.

    Counts, such as ``matched_pairs``, are averaged too; what describes the intervals of a pair (such as the
    resamples left out, ``*_ci_undefined``) is not.

    Parameters
    ----------
    pairs : dict
        ``{(a, b): Metrics}``.

    Returns
    -------
    dict
    """
    metrics = list(pairs.values())
    mean = {}
    numeric = unique(k for m in metrics for k, v in m.items()
                     if (isinstance(v, float) or _is_count(v)) and not _is_interval_key(k))
    for key in numeric:
        mean[key] = nanmean(float(m[key]) for m in metrics if isinstance(m.get(key), (int, float)))
    for key in unique(k for m in metrics for k, v in m.items() if isinstance(v, dict) and not _is_interval_key(k)):
        fields = unique(f for m in metrics for f in m.get(key, {}))
        mean[key] = {f: nanmean(float(m.get(key, {}).get(f, NAN)) for m in metrics) for f in fields}
    return mean


def _aligned(rows: list[list[str]], indent: str = "") -> list[str]:
    """Rows of cells as lines of text, each column as wide as its widest cell."""
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return [(indent + "  ".join(cell.ljust(w) for cell, w in zip(row, widths))).rstrip() for row in rows]


def _latex(text: str) -> str:
    return "".join(LATEX_SPECIAL.get(char, char) for char in str(text))


def _cell(value, interval, digits: int, count: bool = False) -> str:
    if value is None:
        return ""
    if not isinstance(value, (int, float)):
        return str(value)
    if math.isnan(value):
        return "n/a"
    if count:
        return f"{value:.1f}" if value != int(value) else str(int(value))
    text = fixed(value, digits)
    if isinstance(interval, tuple) and not any(math.isnan(x) for x in interval):
        text += f" [{fixed(interval[0], digits)}, {fixed(interval[1], digits)}]"
    return text


class Metrics(dict):
    """
    Results of one comparison: a dict whose keys can also be read as attributes.

    Printing shows one measure per line, with its interval next to it when one was computed.

    Examples
    --------
    >>> m = Metrics(score=0.5, n_items=3)
    >>> m.score
    0.5
    """
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e

    def __repr__(self):
        if len(self) <= 3:
            return "Metrics(" + ", ".join(f"{k}={format_value(v)}" for k, v in self.items()) + ")"
        width = max(len(k) for k in self)
        lines = [f"  {k:<{width}}  {self._line(k, v)}" for k, v in self.items() if self._listed(k)]
        return "Metrics\n" + "\n".join(lines)

    @staticmethod
    def _listed(key) -> bool:
        # Intervals are printed next to their statistic, not on lines of their own.
        return not _is_interval_key(key)

    @property
    def ci_label(self) -> str:
        """Label of the intervals, such as ``"95% CI"``."""
        return ci_label(self.get("ci_level", DEFAULT_CONFIDENCE), self.get("ci_method", "percentile"))

    def _line(self, key, value) -> str:
        if isinstance(value, list):
            return f"{len(value)} entries"
        text = value if isinstance(value, str) else format_value(value)
        interval = self.get(f"{key}_ci")
        if interval is None:
            return text
        undefined = self.get(f"{key}_ci_undefined")
        note = f" ({undefined} undefined resamples left out)" if undefined else ""
        # An interval computed with another method than the others names it in <key>_ci_method.
        label = ci_label(self.get("ci_level", DEFAULT_CONFIDENCE),
                         self.get(f"{key}_ci_method", self.get("ci_method", "percentile")))
        return f"{text}   {label} {format_value(interval)}{note}"


def lookup(metrics, key: str, headline: str | None = None) -> tuple:
    """
    ``(value, interval)`` of a measure in a `Metrics`: a plain key, ``measure.part`` for one entry of a per-field
    measure, or the headline, whose interval is ``score_ci``.
    """
    base, _, part = key.partition(".")
    if part:
        values = metrics.get(base)
        if not isinstance(values, dict):
            return None, None
        return values.get(part), (metrics.get(f"{base}_ci") or {}).get(part)
    interval = metrics.get(f"{key}_ci")
    if interval is None and key == headline:
        interval = metrics.get("score_ci")
    return metrics.get(key), interval


class Report:
    """
    Results for all pairs of annotators, their means and the coefficients over all annotators.

    The headline measure comes first, then the diagnostics: the measures that explain it or allow comparison with
    other studies (`Scheme.headline`, `Scheme.diagnostics`). Every number has a signature (`signature`) with the
    settings it was computed with; text output prints the headline's signature and footnotes the others.

    Attributes
    ----------
    agreement : Agreement
        The object the report was computed from.
    pairs : dict
        ``{(a, b): Metrics}`` for every pair that shares items.
    mean : Metrics
        Mean of each measure over the pairs.
    dataset : Metrics
        Krippendorff's alpha and Fleiss' kappa over all annotators (when defined for the scheme) and
        the number of items every annotator finished.
    labels : dict or None
        ``{label: Metrics}``, the agreement on each label over pairs (`Agreement.per_label`); None for presence
        schemes and for labels on an interval or ratio scale.
    bootstrap : int
        Resamples of the intervals of the pairs (0: none).
    """
    def __init__(self, agreement, pairs: dict, mean: Metrics, dataset: Metrics, bootstrap: int | None = None,
                 labels: dict | None = None):
        self.agreement, self.pairs, self.mean, self.dataset = agreement, pairs, mean, dataset
        self.bootstrap = agreement.bootstrap if bootstrap is None else bootstrap
        self.labels = labels

    @property
    def scheme(self):
        """The annotation scheme of the report."""
        return self.agreement.scheme

    @property
    def headline(self) -> str:
        """The headline measure (`Scheme.headline`)."""
        return self.scheme.headline

    # ----------------------------------------------------------------------------------------- what is reported

    def _sample(self, key: str):
        if key in self.mean:
            return self.mean[key]
        return next((m[key] for m in self.pairs.values() if key in m), None)

    def measures(self) -> list[tuple[str, str]]:
        """
        ``(measure, role)`` of the numbers the report prints for each pair, the headline first.

        ``role`` is ``"headline"`` or ``"diagnostic"``; one entry of a measure with a value per combination of fields
        is ``"combination_f1.<fields>"``. The measures with one value per field are in `field_measures`.
        """
        out = []
        roles = [(self.headline, "headline")] + [(k, "diagnostic") for k in self.scheme.diagnostics]
        for key, role in roles:
            if key in FIELD_MEASURES:
                continue
            sample = self._sample(key)
            if isinstance(sample, dict):
                out += [(f"{key}.{part}", role) for part in sample]
            elif sample is not None:
                out.append((key, role))
        return out

    def field_measures(self) -> list[str]:
        """The diagnostics with one value per field (value-set F1, conditional agreement) this report has."""
        return [k for k in self.scheme.diagnostics if k in FIELD_MEASURES and isinstance(self._sample(k), dict)]

    def fields(self) -> list:
        """The fields of the per-field diagnostics."""
        return unique(f for k in self.field_measures() for f in self._sample(k))

    def _has_interval(self, key: str) -> bool:
        return any(lookup(m, key, self.headline)[1] is not None for m in self.pairs.values())

    def signature(self, key: str, *, scope: str | None = None) -> str:
        """
        The signature of one reported measure (see `agreemint.signature.signature`).

        Parameters
        ----------
        key : str
            A measure as `measures` names it, a per-field measure such as ``"value_set_f1.aspect"``, a label measure
            such as ``"specific_agreement"``, or a coefficient over all annotators with ``scope="all"``.
        scope : str, optional
            ``"all"`` for the coefficients over all annotators.

        Returns
        -------
        str
        """
        from .signature import signature
        if scope == "all":
            interval = f"{key}_ci" in self.dataset
        elif self.labels is not None and key in ("specific_agreement", "kappa"):
            interval = any(f"{key}_ci" in m for m in self.labels.values())
        else:
            interval = self._has_interval(key)
        return signature(self.agreement, key, interval=interval, scope=scope)

    def _footnotes(self, keys: list) -> dict:
        """Footnote number of each key whose signature is printed as a note: every key but the headline."""
        return {key: n for n, key in enumerate([k for k in unique(keys) if k != self.headline], start=1)}

    def _dataset_keys(self) -> list[str]:
        return [k for k, v in self.dataset.items() if isinstance(v, float) and not _is_interval_key(k)]

    def _label_keys(self) -> list[str]:
        if not self.labels:
            return []
        return [k for k in ("specific_agreement", "kappa") if any(k in m for m in self.labels.values())]

    # ---------------------------------------------------------------------------------------------------- text

    def _summary_lines(self) -> list[str]:
        summary = getattr(self.agreement, "summary", None)
        return summary.lines(brief=True) if summary is not None else []

    def __str__(self):
        ag = self.agreement
        measures = self.measures()
        fields, field_keys, label_keys = self.fields(), self.field_measures(), self._label_keys()
        dataset = self._dataset_keys()
        notes = self._footnotes([k for k, _ in measures] + field_keys + label_keys + [f"{k}@all" for k in dataset])
        mark = {k: f"[{n}]" for k, n in notes.items()}
        lines = [f"agreemint report - scheme {self.scheme.name}, {counted(len(ag.annotators), 'annotator')}, "
                 f"{counted(len(ag.items), 'item')}"]
        lines += [f"headline: {self.headline} ({measure_name(self.headline)})",
                  f"signature: {self.signature(self.headline)}"]
        lines += self._summary_lines() + [""]
        width = max([len(k) + 2 for k, _ in measures] + [len(str(f)) + 2 for f in fields]
                    + [len(k) + 2 for k in self.dataset] + [20])
        lines.append(f"{'mean over pairs':<{width}}  value")
        for n, (key, role) in enumerate(measures):
            if role == "diagnostic" and (n == 0 or measures[n - 1][1] == "headline"):
                lines.append("diagnostics")
            value = lookup(self.mean, key, self.headline)[0]
            count = key.split(".")[0] in COUNT_MEASURES
            text = _cell(value, None, 3, count=count) if value is not None else "n/a"
            indent = "" if role == "headline" else "  "
            lines.append(f"{indent}{key:<{width - len(indent)}}  {text:<8} {mark.get(key, '')}".rstrip())
        undefined = sum(is_nan(m.get("score")) for m in self.pairs.values())
        if undefined:
            lines.append(f"(the headline is undefined for {undefined} of {len(self.pairs)} pairs, left out of the "
                         f"means)")
        if fields:
            table = self.field_table()
            table[0] = ["per field"] + [f"{cell} {mark[key]}" if key in mark else cell
                                        for cell, key in zip(table[0][1:], field_keys + ["conditional_pairs"])]
            lines += [""] + _aligned(table[:1]) + _aligned(table, "  ")[1:]
        if label_keys:
            table = self.label_table()
            table = [[row[0]] + [cell.split(" [")[0] for cell in row[1:]] for row in table]   # intervals: see JSON
            table[0] = ["per label"] + [f"{cell} {mark[key]}" if key in mark else cell
                                        for cell, key in zip(table[0][1:], label_keys + ["units"])]
            lines += [""] + _aligned(table[:1]) + _aligned(table, "  ")[1:]
        if self.dataset:
            lines += ["", "all annotators"]
            for k, v in self.dataset.items():
                if _is_interval_key(k):
                    continue
                text = format_value(v) if isinstance(v, float) else str(v)
                lines.append(f"  {k:<{width - 2}}  {text:<8} {mark.get(f'{k}@all', '')}".rstrip())
        lines.append("")
        lines += [self._pair_line(a, b, m) for (a, b), m in self.pairs.items()]
        if notes:
            lines += ["", "signatures"]
            for key, n in notes.items():
                base, scope = (key[:-4], "all") if key.endswith("@all") else (key, None)
                lines.append(f"[{n}] {self.signature(base, scope=scope)}")
        return "\n".join(lines)

    def _pair_line(self, a, b, m) -> str:
        value, interval = lookup(m, self.headline, self.headline)
        ci = f" {format_value(interval)}" if interval is not None else ""
        return f"{a} vs {b}: {self.headline} {format_value(value)}{ci} on {counted(m['n_items'], 'item')}"

    __repr__ = __str__

    # ---------------------------------------------------------------------------------------------- tables

    def table(self, metrics: Sequence[str] | None = None, *, digits: int = 3) -> list[list[str]]:
        """
        The report as rows of text cells, header first: one row per pair, then the mean over pairs.

        Parameters
        ----------
        metrics : list of str, optional
            The measures to show, as keys of `Agreement.pair` (``"value_set_f1.aspect"`` for one field of a
            per-field measure); by default the headline, then the diagnostics (`measures`).
        digits : int
            Decimals.

        Returns
        -------
        list of list of str
            Intervals, where computed, follow their value in brackets.
        """
        if digits < 0:
            raise errors.too_small("digits", digits, 0)
        keys = list(metrics) if metrics is not None else [k for k, _ in self.measures()]
        known = set(self.mean).union(*self.pairs.values())
        unknown = [k for k in keys if k.partition(".")[0] not in known] if self.pairs else []
        if unknown:
            raise errors.unknown_name("measure", unknown[0], [k for k in known if not _is_interval_key(k)])
        rows = [["pair", "items"] + [measure_name(k) for k in keys]]
        for (a, b), m in self.pairs.items():
            rows.append([f"{a} vs {b}", str(m["n_items"])] + [self._table_cell(m, k, digits) for k in keys])
        rows.append([MEAN_ROW, ""] + [self._table_cell(self.mean, k, digits) for k in keys])
        return rows

    def _table_cell(self, metrics, key: str, digits: int) -> str:
        value, interval = lookup(metrics, key, self.headline)
        return _cell(value, interval, digits, count=key.split(".")[0] in COUNT_MEASURES)

    def field_table(self, *, digits: int = 3) -> list[list[str]]:
        """
        The per-field diagnostics as rows of text cells, header first: one row per field, with its means over pairs.

        Value-set F1 compares the sets of values each annotator used for an identity field; conditional agreement
        is the agreement on a field among the units matched on all the other fields, with the number of matched
        pairs behind it.

        Returns
        -------
        list of list of str
            Empty when the scheme has no per-field diagnostics.
        """
        keys = self.field_measures()
        if not keys:
            return []
        with_pairs = "conditional_pairs" in self.mean
        rows = [["field"] + [measure_name(k) for k in keys] + (["pairs"] if with_pairs else [])]
        for f in self.fields():
            row = [str(f)] + [_cell(self.mean.get(k, {}).get(f), None, digits) for k in keys]
            if with_pairs:
                row.append(_cell(self.mean["conditional_pairs"].get(f), None, 0, count=True))
            rows.append(row)
        return rows

    def label_table(self, *, digits: int = 3) -> list[list[str]]:
        """
        The agreement on each label (`Agreement.per_label`, means over pairs) as rows of text cells, header first.

        Returns
        -------
        list of list of str
            Empty for presence schemes and for labels on an interval or ratio scale.
        """
        keys = self._label_keys()
        if not keys:
            return []
        rows = [["label"] + [measure_name(k) for k in keys] + ["units"]]
        for label, m in self.labels.items():
            rows.append([str(label)] + [_cell(m.get(k), m.get(f"{k}_ci"), digits) for k in keys]
                        + [str(m.get("units", ""))])
        return rows

    def _notes(self, keys: list[str]) -> list[tuple[str, str]]:
        """``(mark, text)`` of the signature notes: the headline's (no mark), then one per other measure."""
        out = [("", f"{measure_name(self.headline)}: {self.signature(self.headline)}")] if self.headline in keys else []
        for key, n in self._footnotes(keys).items():
            base, scope = (key[:-4], "all") if key.endswith("@all") else (key, None)
            where = " (all annotators)" if scope else ""
            out.append((str(n), f"{measure_name(base)}{where}: {self.signature(base, scope=scope)}"))
        return out

    def _caption(self) -> str:
        ag, label = self.agreement, ci_label(getattr(self.agreement, "confidence", DEFAULT_CONFIDENCE),
                                             getattr(self.agreement, "ci_method", "percentile"))
        intervals = f"; {label} in brackets" if any("score_ci" in m for m in self.pairs.values()) else ""
        return (f"Agreement on {counted(len(ag.items), 'item')} by {counted(len(ag.annotators), 'annotator')} "
                f"(scheme {self.scheme.name}); headline: {measure_words(self.headline)}{intervals}.")

    def _all_keys(self, metrics) -> list[str]:
        keys = list(metrics) if metrics is not None else [k for k, _ in self.measures()]
        return keys + self.field_measures() + self._label_keys() + [f"{k}@all" for k in self._dataset_keys()]

    def to_markdown(self, metrics: Sequence[str] | None = None, *, digits: int = 3) -> str:
        """
        The report as Markdown: the table of `table`, the per-field and per-label tables, a caption and the
        signature of every measure.

        Parameters
        ----------
        metrics, digits
            As in `table`.

        Returns
        -------
        str
        """
        keys = self._all_keys(metrics)
        marks = self._footnotes(keys)

        def markdown(rows, marked=()):
            rows = [[cell.replace("|", "\\|") for cell in row] for row in rows]
            rows[0] = [cell + (f" [{marks[key]}]" if key in marks else "") for cell, key in
                       zip(rows[0], [None] * (len(rows[0]) - len(marked)) + list(marked))]
            rule = [":---"] + ["---:"] * (len(rows[0]) - 1)
            return ["| " + " | ".join(row) + " |" for row in [rows[0], rule, *rows[1:]]]

        shown = list(metrics) if metrics is not None else [k for k, _ in self.measures()]
        lines = markdown(self.table(metrics, digits=digits), shown) + ["", self._caption()]
        fields = self.field_table(digits=digits)
        if fields:
            lines += [""] + markdown(fields, self.field_measures() + (["conditional_pairs"] if len(fields[0]) >
                                                                      len(self.field_measures()) + 1 else []))
        labels = self.label_table(digits=digits)
        if labels:
            lines += [""] + markdown(labels, self._label_keys() + ["units"])
        if self._dataset_keys():
            lines += ["", "All annotators: " + "; ".join(
                f"{measure_name(k)} [{marks[f'{k}@all']}] {_cell(self.dataset[k], self.dataset.get(f'{k}_ci'), digits)}"
                for k in self._dataset_keys()) + "."]
        notes = [(f"[{mark}] " if mark else "", *text.split(": ", 1)) for mark, text in self._notes(keys)]
        lines += ["", "Signatures:", ""] + [f"- {mark}{name}: `{sig}`" for mark, name, sig in notes]
        return "\n".join(lines)

    def to_latex(self, metrics: Sequence[str] | None = None, *, digits: int = 3, caption: str | None = None,
                 label: str | None = None) -> str:
        """
        The report as a LaTeX table (``booktabs`` rules), ready to paste into a paper, followed by the per-field and
        per-label tables and the signatures as notes.

        Parameters
        ----------
        metrics, digits
            As in `table`.
        caption : str, optional
            Table caption; by default one that says what the headline and the brackets are.
        label : str, optional
            ``\\label`` of the table.

        Returns
        -------
        str
        """
        keys = self._all_keys(metrics)
        marks = self._footnotes(keys)
        shown = list(metrics) if metrics is not None else [k for k, _ in self.measures()]

        def tabular(rows, marked, rule_before_last=False):
            cells = [[_latex(cell) for cell in row] for row in rows]
            offset = len(cells[0]) - len(marked)
            cells[0] = [cell + (f"$^{{{marks[marked[i - offset]]}}}$" if i >= offset and marked[i - offset] in marks
                                else "") for i, cell in enumerate(cells[0])]
            out = ["\\begin{tabular}{l" + "r" * (len(cells[0]) - 1) + "}", "\\toprule", " & ".join(cells[0]) + " \\\\",
                   "\\midrule"]
            body = cells[1:]
            if rule_before_last:
                out += [" & ".join(row) + " \\\\" for row in body[:-1]] + ["\\midrule", " & ".join(body[-1]) + " \\\\"]
            else:
                out += [" & ".join(row) + " \\\\" for row in body]
            return out + ["\\bottomrule", "\\end{tabular}"]

        lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{_latex(caption or self._caption())}}}"]
        if label:
            lines.append(f"\\label{{{label}}}")
        lines += tabular(self.table(metrics, digits=digits), shown, rule_before_last=True)
        fields = self.field_table(digits=digits)
        if fields:
            marked = self.field_measures() + (["conditional_pairs"] if len(fields[0]) > len(self.field_measures()) + 1
                                              else [])
            lines += ["", "\\medskip", ""] + tabular(fields, marked)
        labels = self.label_table(digits=digits)
        if labels:
            lines += ["", "\\medskip", ""] + tabular(labels, self._label_keys() + ["units"])
        notes = []
        if self._dataset_keys():
            notes.append("All annotators: " + "; ".join(
                f"{_latex(measure_name(k))}$^{{{marks[f'{k}@all']}}}$ "
                f"{_latex(_cell(self.dataset[k], self.dataset.get(f'{k}_ci'), digits))}" for k in self._dataset_keys())
                + ".")
        for mark, text in self._notes(keys):
            name, _, sig = text.partition(": ")
            notes.append(f"{f'$^{{{mark}}}$' if mark else ''}{_latex(name)}: \\texttt{{{_latex(sig)}}}")
        lines += ["", "\\par\\smallskip\\footnotesize"] + [note + " \\\\" for note in notes]
        lines.append("\\end{table}")
        return "\n".join(lines)

    # -------------------------------------------------------------------------------------------- data

    def to_dict(self) -> dict:
        """
        The report as nested plain dicts, ready for JSON.

        ``measures`` holds the headline first, then the diagnostics, each with its role, signature, mean over pairs
        and value (with its interval) for every pair; ``per_field``, ``per_label`` and ``dataset`` hold the other
        tables in the same way. ``read`` describes how the data were read, field mapping included, when the
        `Agreement` was built with `Agreement.read` (or from what `agreemint.read` returned).
        """
        from .version import __version__
        ag = self.agreement
        out = {"agreemint": __version__, "scheme": self.scheme.name, "annotators": ag.annotators,
               "n_items": len(ag.items), "headline": self.headline}
        summary = getattr(ag, "summary", None)
        if summary is not None:
            out["read"] = summary.to_dict()
        measures = {}
        for key, role in self.measures():
            value = lookup(self.mean, key, self.headline)[0]
            pairs = {}
            for (a, b), m in self.pairs.items():
                v, ci = lookup(m, key, self.headline)
                pairs[f"{a} vs {b}"] = {"value": v, "ci": list(ci) if ci is not None else None,
                                        "n_items": m["n_items"]}
            measures[key] = {"role": role, "name": measure_name(key), "signature": self.signature(key),
                             "mean": value, "pairs": pairs}
        out["measures"] = measures
        out["per_field"] = {f: {k: {"value": self.mean.get(k, {}).get(f), "signature": self.signature(f"{k}.{f}")}
                                for k in self.field_measures()} | (
                                    {"pairs": self.mean["conditional_pairs"].get(f)}
                                    if "conditional_pairs" in self.mean else {})
                            for f in self.fields()}
        if self.labels is not None:
            def entry(m, k):
                if k not in ("specific_agreement", "kappa"):
                    return m[k]
                return {"value": m[k], "ci": list(m[f"{k}_ci"]) if f"{k}_ci" in m else None,
                        "signature": self.signature(k)}

            out["per_label"] = {str(label): {k: entry(m, k) for k in m if not _is_interval_key(k)}
                                for label, m in self.labels.items()}
        out["dataset"] = {k: ({"value": v, "ci": list(self.dataset[f"{k}_ci"]) if f"{k}_ci" in self.dataset else None,
                               "signature": self.signature(k, scope="all")} if isinstance(v, float) else v)
                          for k, v in self.dataset.items() if not _is_interval_key(k)}
        return out

    def to_frame(self):
        """
        The report as a long pandas data frame: one row per number, the headline's rows first.

        Columns: ``role`` (headline or diagnostic), ``measure``, ``field`` and ``label`` (for per-field and per-label
        numbers), ``a`` and ``b`` (the pair; empty for means and coefficients over all annotators), ``pair``,
        ``n_items``, ``value``, ``ci_low``, ``ci_high`` and ``signature``.

        Requires pandas.
        """
        pd = require("pandas", "Report.to_frame", "pandas")
        rows = []

        def add(role, measure, value, ci=None, *, field=None, label=None, a=None, b=None, pair=MEAN_ROW,
                n_items=None, signature=""):
            low, high = ci if isinstance(ci, tuple) else (NAN, NAN)
            rows.append({"role": role, "measure": measure, "field": field, "label": label, "a": a, "b": b,
                         "pair": pair, "n_items": n_items, "value": NAN if value is None else float(value),
                         "ci_low": low, "ci_high": high, "signature": signature})

        for key, role in self.measures():
            signature = self.signature(key)
            base, _, part = key.partition(".")
            for (a, b), m in self.pairs.items():
                value, ci = lookup(m, key, self.headline)
                add(role, base, value, ci, field=part or None, a=a, b=b, pair=f"{a} vs {b}", n_items=m["n_items"],
                    signature=signature)
            add(role, base, lookup(self.mean, key, self.headline)[0], field=part or None, signature=signature)
        for key in self.field_measures():
            for f in self.fields():
                signature = self.signature(f"{key}.{f}")
                for (a, b), m in self.pairs.items():
                    value, ci = lookup(m, f"{key}.{f}")
                    add("diagnostic", key, value, ci, field=f, a=a, b=b, pair=f"{a} vs {b}", n_items=m["n_items"],
                        signature=signature)
                add("diagnostic", key, self.mean.get(key, {}).get(f), field=f, signature=signature)
        for key in self._label_keys():
            signature = self.signature(key)
            for label, m in self.labels.items():
                add("diagnostic", key, m.get(key), m.get(f"{key}_ci"), label=label, signature=signature)
        for key in self._dataset_keys():
            add("diagnostic", key, self.dataset[key], self.dataset.get(f"{key}_ci"), pair=ALL_ROW,
                signature=self.signature(key, scope="all"))
        return pd.DataFrame(rows, columns=["role", "measure", "field", "label", "a", "b", "pair", "n_items", "value",
                                           "ci_low", "ci_high", "signature"])

    def methods(self, *, bootstrap: int | None = None) -> str:
        """
        A methods paragraph that says how these numbers were computed, for the paper that reports them.

        It names the unit, the label, how spans were compared, why the headline measure was chosen, how the
        intervals were computed, the mean headline score over pairs with its interval, and the headline's signature.

        Parameters
        ----------
        bootstrap : int, optional
            Resamples for the interval of the mean; defaults to those of the report's intervals.

        Returns
        -------
        str
        """
        from .methods import methods_text
        return methods_text(self, bootstrap)
