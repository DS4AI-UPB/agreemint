"""Result containers: `Metrics` (one comparison) and `Report` (all pairs and the whole data set)."""
from __future__ import annotations

import math
from collections.abc import Sequence

from . import errors
from .bootstrap import DEFAULT_CONFIDENCE
from .utils import NAN, counted, fixed, is_nan, nanmean, require, unique

__all__ = ["Metrics", "Report", "format_value", "passes", "mean_over_pairs"]

COUNT_KEYS = ("n_items", "units_a", "units_b")
#: Column names of the measures in tables.
TABLE_NAMES = {"score": "score", "cohen_kappa": "kappa", "weighted_kappa_quadratic": "weighted kappa",
               "krippendorff_alpha": "alpha", "gwet_ac1": "AC1", "observed_agreement": "observed",
               "detection_f1": "detection F1", "label_agreement_matched": "label agreement", "exact_f1": "exact F1",
               "lenient_f1": "lenient F1", "label_kappa_matched": "label kappa"}
#: How the headline measure is named in sentences.
HEADLINE_WORDS = {"cohen_kappa": "Cohen's kappa", "weighted_kappa_quadratic": "quadratic weighted kappa",
                  "exact_f1": "exact-tuple F1", "detection_f1": "detection F1"}
LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                 "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "|": r"\textbar{}",
                 "<": r"\textless{}", ">": r"\textgreater{}"}
#: Keys that describe how intervals were computed; they are not averaged or listed as metrics.
INTERVAL_KEYS = ("ci_level", "ci_method", "ci_annotators")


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


def mean_over_pairs(pairs: dict) -> dict:
    """
    Mean of every numeric measure (and of every per-field dict) over pairs, ignoring ``nan``.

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
    for key in unique(k for m in metrics for k, v in m.items() if isinstance(v, float) and k not in INTERVAL_KEYS):
        mean[key] = nanmean(m[key] for m in metrics if isinstance(m.get(key), float))
    for key in unique(k for m in metrics for k, v in m.items() if isinstance(v, dict) and not _is_interval_key(k)):
        fields = unique(f for m in metrics for f in m.get(key, {}))
        mean[key] = {f: nanmean(m.get(key, {}).get(f, NAN) for m in metrics) for f in fields}
    return mean


def _latex(text: str) -> str:
    return "".join(LATEX_SPECIAL.get(char, char) for char in str(text))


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


class Report:
    """
    Results for all pairs of annotators, their means and the coefficients over all annotators.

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
    bootstrap : int
        Resamples of the intervals of the pairs (0: none).
    """
    def __init__(self, agreement, pairs: dict, mean: Metrics, dataset: Metrics, bootstrap: int | None = None):
        self.agreement, self.pairs, self.mean, self.dataset = agreement, pairs, mean, dataset
        self.bootstrap = agreement.bootstrap if bootstrap is None else bootstrap

    @property
    def scheme(self):
        """The annotation scheme of the report."""
        return self.agreement.scheme

    def to_dict(self) -> dict:
        """The report as nested plain dicts (scheme, annotators, pairs, mean, dataset)."""
        return {"scheme": self.scheme.name, "annotators": self.agreement.annotators,
                "pairs": {f"{a} vs {b}": dict(m) for (a, b), m in self.pairs.items()},
                "mean": dict(self.mean), "dataset": dict(self.dataset)}

    def to_frame(self):
        """
        One row per pair as a pandas data frame; per-field dicts and intervals are spread over columns.

        Requires pandas.
        """
        pd = require("pandas", "Report.to_frame", "pandas")
        return pd.DataFrame([self._flat_row(a, b, m) for (a, b), m in self.pairs.items()])

    @staticmethod
    def _flat_row(a, b, metrics: dict) -> dict:
        row = {"a": a, "b": b}
        for k, v in metrics.items():
            for name, value in (v.items() if isinstance(v, dict) else [(None, v)]):
                column = k if name is None else f"{k}.{name}"
                if isinstance(value, tuple):
                    row[f"{column}_low"], row[f"{column}_high"] = value
                else:
                    row[column] = value
        return row

    def __str__(self):
        ag = self.agreement
        keys = [k for k in self.mean if k not in COUNT_KEYS]
        width = max([len(k) for k in keys] + [10])
        lines = [f"agreemint report - scheme {self.scheme.name}, {len(ag.annotators)} annotators, "
                 f"{len(ag.items)} items", f"headline: {self.scheme.headline}", "",
                 f"{'mean over pairs':<{width}}  value"]
        lines += [f"{k:<{width}}  {format_value(self.mean[k])}" for k in keys]
        undefined = sum(is_nan(m.get("score")) for m in self.pairs.values())
        if undefined:
            lines.append(f"(score undefined for {undefined} of {len(self.pairs)} pairs, left out of the means)")
        if self.dataset:
            lines.append("")
            lines += [f"{k:<{width}}  {format_value(v) if isinstance(v, float) else v}"
                      for k, v in self.dataset.items()]
        lines.append("")
        lines += [self._pair_line(a, b, m) for (a, b), m in self.pairs.items()]
        return "\n".join(lines)

    @staticmethod
    def _pair_line(a, b, m) -> str:
        interval = f" {format_value(m['score_ci'])}" if "score_ci" in m else ""
        return f"{a} vs {b}: score {format_value(m['score'])}{interval} on {m['n_items']} items"

    __repr__ = __str__

    def _table_metrics(self) -> list[str]:
        if self.scheme.single:
            extra = ("cohen_kappa", "krippendorff_alpha", "gwet_ac1", "observed_agreement")
        else:
            extra = ("detection_f1", "label_agreement_matched", "exact_f1", "lenient_f1")
        return ["score"] + [k for k in extra if k in self.mean and k != self.scheme.headline]

    @staticmethod
    def _cell(metrics, key: str, digits: int) -> str:
        value = metrics.get(key)
        if not isinstance(value, float):
            return "" if value is None else str(value)
        text = "n/a" if math.isnan(value) else fixed(value, digits)
        interval = metrics.get(f"{key}_ci")
        if isinstance(interval, tuple) and not any(math.isnan(x) for x in interval):
            text += f" [{fixed(interval[0], digits)}, {fixed(interval[1], digits)}]"
        return text

    def table(self, metrics: Sequence[str] | None = None, *, digits: int = 3) -> list[list[str]]:
        """
        The report as rows of text cells, header first: one row per pair, then the mean over pairs.

        Parameters
        ----------
        metrics : list of str, optional
            The measures to show, as keys of `Agreement.pair`; by default the score and the measures that
            explain it (detection F1, label agreement, exact and lenient F1, or kappa, alpha, AC1 and observed
            agreement for one label per item).
        digits : int
            Decimals.

        Returns
        -------
        list of list of str
            Intervals, where computed, follow their value in brackets.
        """
        if digits < 0:
            raise errors.too_small("digits", digits, 0)
        keys = list(metrics) if metrics is not None else self._table_metrics()
        known = set(self.mean).union(*self.pairs.values())
        unknown = [k for k in keys if k not in known] if self.pairs else []
        if unknown:
            raise errors.unknown_name("measure", unknown[0], [k for k in known if not _is_interval_key(k)])
        rows = [["pair", "items"] + [TABLE_NAMES.get(k, k) for k in keys]]
        for (a, b), m in self.pairs.items():
            rows.append([f"{a} vs {b}", str(m["n_items"])] + [self._cell(m, k, digits) for k in keys])
        rows.append(["mean over pairs", ""] + [self._cell(self.mean, k, digits) for k in keys])
        return rows

    def _caption(self) -> str:
        ag, label = self.agreement, ci_label(getattr(self.agreement, "confidence", DEFAULT_CONFIDENCE),
                                             getattr(self.agreement, "ci_method", "percentile"))
        intervals = f"; {label} in brackets" if any("score_ci" in m for m in self.pairs.values()) else ""
        return (f"Agreement on {counted(len(ag.items), 'item')} by {counted(len(ag.annotators), 'annotator')} "
                f"(scheme {self.scheme.name}); score: {HEADLINE_WORDS.get(self.scheme.headline, self.scheme.headline)}"
                f"{intervals}.")

    def to_markdown(self, metrics: Sequence[str] | None = None, *, digits: int = 3) -> str:
        """
        The report as a Markdown table, with a caption line under it.

        Parameters
        ----------
        metrics, digits
            As in `table`.

        Returns
        -------
        str
        """
        rows = [[cell.replace("|", "\\|") for cell in row] for row in self.table(metrics, digits=digits)]
        rule = [":---"] + ["---:"] * (len(rows[0]) - 1)
        lines = ["| " + " | ".join(row) + " |" for row in [rows[0], rule, *rows[1:]]]
        return "\n".join(lines + ["", self._caption()])

    def to_latex(self, metrics: Sequence[str] | None = None, *, digits: int = 3, caption: str | None = None,
                 label: str | None = None) -> str:
        """
        The report as a LaTeX table (``booktabs`` rules), ready to paste into a paper.

        Parameters
        ----------
        metrics, digits
            As in `table`.
        caption : str, optional
            Table caption; by default one that says what the score and the brackets are.
        label : str, optional
            ``\\label`` of the table.

        Returns
        -------
        str
        """
        rows = [[_latex(cell) for cell in row] for row in self.table(metrics, digits=digits)]
        header, body, mean = rows[0], rows[1:-1], rows[-1]
        lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{_latex(caption or self._caption())}}}"]
        if label:
            lines.append(f"\\label{{{label}}}")
        lines += ["\\begin{tabular}{l" + "r" * (len(header) - 1) + "}", "\\toprule", " & ".join(header) + " \\\\",
                  "\\midrule"]
        lines += [" & ".join(row) + " \\\\" for row in body]
        lines += ["\\midrule", " & ".join(mean) + " \\\\", "\\bottomrule", "\\end{tabular}", "\\end{table}"]
        return "\n".join(lines)

    def methods(self, *, bootstrap: int | None = None) -> str:
        """
        A methods paragraph that says how these numbers were computed, for the paper that reports them.

        It names the unit, the label, how spans were compared, why the headline measure was chosen, how the
        intervals were computed and the mean headline score over pairs with its interval.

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
