from __future__ import annotations

import math

from .utils import NAN, nanmean, require, unique

__all__ = ["Metrics", "Report", "format_value", "passes", "mean_over_pairs"]

COUNT_KEYS = ("n_items", "units_a", "units_b")


def format_value(v) -> str:
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.3f}"
    if isinstance(v, tuple) and len(v) == 2 and all(isinstance(x, float) for x in v):
        return f"[{format_value(v[0])}, {format_value(v[1])}]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {format_value(x)}" for k, x in v.items()) + "}"
    return repr(v)


def passes(score: float, threshold: float) -> bool | None:
    return None if math.isnan(score) else bool(score >= threshold)


def mean_over_pairs(pairs: dict) -> dict:
    metrics = list(pairs.values())
    mean = {}
    for key in unique(k for m in metrics for k, v in m.items() if isinstance(v, float)):
        mean[key] = nanmean(m[key] for m in metrics if isinstance(m.get(key), float))
    for key in unique(k for m in metrics for k, v in m.items() if isinstance(v, dict)):
        fields = unique(f for m in metrics for f in m.get(key, {}))
        mean[key] = {f: nanmean(m.get(key, {}).get(f, NAN) for m in metrics) for f in fields}
    return mean


class Metrics(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e

    def __repr__(self):
        if len(self) <= 3:
            return "Metrics(" + ", ".join(f"{k}={format_value(v)}" for k, v in self.items()) + ")"
        width = max(len(k) for k in self)
        lines = [f"  {k:<{width}}  {self._line(k, v)}" for k, v in self.items() if not k.endswith("_ci")]
        return "Metrics\n" + "\n".join(lines)

    def _line(self, key, value) -> str:
        if isinstance(value, list):
            return f"{len(value)} entries"
        text = value if isinstance(value, str) else format_value(value)
        interval = self.get(f"{key}_ci")
        return text if interval is None else f"{text}   95% CI {format_value(interval)}"


class Report:
    def __init__(self, agreement, pairs: dict, mean: Metrics, dataset: Metrics):
        self.agreement, self.pairs, self.mean, self.dataset = agreement, pairs, mean, dataset

    @property
    def scheme(self):
        return self.agreement.scheme

    def to_dict(self) -> dict:
        return {"scheme": self.scheme.name, "annotators": self.agreement.annotators,
                "pairs": {f"{a} vs {b}": dict(m) for (a, b), m in self.pairs.items()},
                "mean": dict(self.mean), "dataset": dict(self.dataset)}

    def to_frame(self):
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
