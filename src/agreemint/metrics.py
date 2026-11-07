"""Result containers: `Metrics` (one comparison) and `Report` (all pairs and the whole data set)."""
from __future__ import annotations

import math

from .bootstrap import DEFAULT_CONFIDENCE
from .utils import NAN, is_nan, nanmean, require, unique

__all__ = ["Metrics", "Report", "format_value", "passes", "mean_over_pairs"]

COUNT_KEYS = ("n_items", "units_a", "units_b")
#: Keys that describe how intervals were computed; they are not averaged or listed as metrics.
INTERVAL_KEYS = ("ci_level",)


def format_value(v) -> str:
    """Format a number, interval or dict of numbers with three decimals, as the printed results do."""
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        # A coefficient that is zero up to rounding error prints as 0.000, not -0.000.
        return f"{v:.3f}" if abs(v) >= 5e-4 else "0.000"
    if isinstance(v, tuple) and len(v) == 2 and all(isinstance(x, float) for x in v):
        return f"[{format_value(v[0])}, {format_value(v[1])}]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {format_value(x)}" for k, x in v.items()) + "}"
    return repr(v)


def ci_label(confidence: float) -> str:
    """Label of an interval at the given confidence level, such as ``"95% CI"``."""
    return f"{100 * confidence:g}% CI"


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
    for key in unique(k for m in metrics for k, v in m.items() if isinstance(v, dict)):
        fields = unique(f for m in metrics for f in m.get(key, {}))
        mean[key] = {f: nanmean(m.get(key, {}).get(f, NAN) for m in metrics) for f in fields}
    return mean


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
        return not (key.endswith("_ci") or key.endswith("_ci_undefined") or key in INTERVAL_KEYS)

    @property
    def ci_label(self) -> str:
        """Label of the intervals, such as ``"95% CI"``."""
        return ci_label(self.get("ci_level", DEFAULT_CONFIDENCE))

    def _line(self, key, value) -> str:
        if isinstance(value, list):
            return f"{len(value)} entries"
        text = value if isinstance(value, str) else format_value(value)
        interval = self.get(f"{key}_ci")
        if interval is None:
            return text
        undefined = self.get(f"{key}_ci_undefined")
        note = f" ({undefined} undefined resamples left out)" if undefined else ""
        return f"{text}   {self.ci_label} {format_value(interval)}{note}"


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
    """
    def __init__(self, agreement, pairs: dict, mean: Metrics, dataset: Metrics):
        self.agreement, self.pairs, self.mean, self.dataset = agreement, pairs, mean, dataset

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
            if isinstance(v, dict):
                row.update({f"{k}.{f}": x for f, x in v.items()})
            elif isinstance(v, tuple):
                row[f"{k}_low"], row[f"{k}_high"] = v
            else:
                row[k] = v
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
