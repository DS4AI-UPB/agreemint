from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from . import errors
from .utils import NAN, check_choice, sort_key, sorted_values

__all__ = [
    "observed_agreement",
    "cohen_kappa",
    "scott_pi",
    "bennett_s",
    "gwet_ac1",
    "fleiss_kappa",
    "krippendorff_alpha",
    "f1",
    "macro_f1",
    "confusion_matrix",
    "sort_key",
]

DEGENERATE = ("nan", "one")
LEVELS = ("nominal", "ordinal", "interval", "ratio")
WEIGHTS = (None, "linear", "quadratic")


def validate_degenerate(degenerate: str) -> None:
    check_choice("degenerate", degenerate, DEGENERATE)


def undefined(perfect: bool, degenerate: str) -> float:
    return 1.0 if (degenerate == "one" and perfect) else NAN


def chance_corrected(observed: float, expected: float, degenerate: str) -> float:
    if expected >= 1:
        return undefined(observed == 1, degenerate)
    return float((observed - expected) / (1 - expected))


def _pair(a: Iterable, b: Iterable) -> tuple[list, list]:
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise errors.length_mismatch(len(a), len(b))
    return a, b


def confusion_matrix(a: Sequence, b: Sequence, labels: Sequence | None = None) -> tuple[np.ndarray, list]:
    a, b = _pair(a, b)
    used = set(a) | set(b)
    labels = sorted_values(used) if labels is None else list(labels)
    index = {label: k for k, label in enumerate(labels)}
    unknown = used - set(index)
    if unknown:
        raise errors.labels_not_listed(unknown)
    k = len(labels)
    if not k:
        return np.zeros((0, 0)), labels
    codes_a = np.fromiter((index[v] for v in a), dtype=np.int64, count=len(a))
    codes_b = np.fromiter((index[v] for v in b), dtype=np.int64, count=len(b))
    matrix = np.bincount(codes_a * k + codes_b, minlength=k * k).reshape(k, k).astype(float)
    return matrix, labels


def observed_agreement(a: Sequence, b: Sequence) -> float:
    a, b = _pair(a, b)
    return float(np.mean([x == y for x, y in zip(a, b)])) if a else NAN


def _disagreement_weights(k: int, weights: str | None) -> np.ndarray:
    i, j = np.indices((k, k))
    if weights is None:
        return (i != j).astype(float)
    if weights == "linear":
        return np.abs(i - j).astype(float)
    return ((i - j) ** 2).astype(float)


def cohen_kappa(a: Sequence, b: Sequence, *, labels: Sequence | None = None, weights: str | None = None,
                degenerate: str = "nan") -> float:
    validate_degenerate(degenerate)
    check_choice("weights", weights, WEIGHTS)
    matrix, labels = confusion_matrix(a, b, labels)
    n = matrix.sum()
    if n == 0:
        return NAN
    w = _disagreement_weights(len(labels), weights)
    expected = np.outer(matrix.sum(axis=1), matrix.sum(axis=0)) / n
    observed_disagreement, expected_disagreement = float((w * matrix).sum()), float((w * expected).sum())
    if expected_disagreement == 0:
        return undefined(observed_disagreement == 0, degenerate)
    return float(1.0 - observed_disagreement / expected_disagreement)


def _observed_and_pooled(a: list, b: list, labels):
    matrix, labels = confusion_matrix(a, b, labels)
    n = matrix.sum()
    pooled = (matrix.sum(axis=0) + matrix.sum(axis=1)) / (2 * n)
    return np.trace(matrix) / n, pooled, len(labels)


def scott_pi(a: Sequence, b: Sequence, *, labels: Sequence | None = None, degenerate: str = "nan") -> float:
    validate_degenerate(degenerate)
    a, b = _pair(a, b)
    if not a:
        return NAN
    po, pooled, _ = _observed_and_pooled(a, b, labels)
    return chance_corrected(po, float((pooled ** 2).sum()), degenerate)


def bennett_s(a: Sequence, b: Sequence, *, n_categories: int | None = None, labels: Sequence | None = None,
              degenerate: str = "nan") -> float:
    validate_degenerate(degenerate)
    a, b = _pair(a, b)
    if not a:
        return NAN
    po, _, k = _observed_and_pooled(a, b, labels)
    q = n_categories or k
    if q < 2:
        return undefined(po == 1, degenerate)
    return chance_corrected(po, 1 / q, degenerate)


def gwet_ac1(a: Sequence, b: Sequence, *, labels: Sequence | None = None, degenerate: str = "nan") -> float:
    validate_degenerate(degenerate)
    a, b = _pair(a, b)
    if not a:
        return NAN
    po, pooled, q = _observed_and_pooled(a, b, labels)
    if q < 2:
        return undefined(po == 1, degenerate)
    return chance_corrected(po, float((pooled * (1 - pooled)).sum() / (q - 1)), degenerate)


def _count_table(ratings: Sequence[Sequence]) -> np.ndarray:
    rows = [list(r) for r in ratings]
    categories = sorted_values(v for r in rows for v in r)
    index = {c: k for k, c in enumerate(categories)}
    table = np.zeros((len(rows), len(categories)))
    for n, row in enumerate(rows):
        for v in row:
            table[n, index[v]] += 1
    return table


def fleiss_kappa(ratings: Sequence[Sequence], *, counts: bool = False, degenerate: str = "nan") -> float:
    validate_degenerate(degenerate)
    table = np.asarray(ratings, dtype=float) if counts else _count_table(ratings)
    if table.size == 0:
        return NAN
    raters = table.sum(axis=1)
    if not np.all(raters == raters[0]) or raters[0] < 2:
        raise errors.unequal_raters()
    m = raters[0]
    per_item = ((table ** 2).sum(axis=1) - m) / (m * (m - 1))
    shares = table.sum(axis=0) / table.sum()
    return chance_corrected(float(per_item.mean()), float((shares ** 2).sum()), degenerate)


def _value_order(seen: set, level: str, order: Sequence | None) -> list:
    if level != "ordinal" or order is None:
        return sorted_values(seen)
    extra = seen - set(order)
    if extra:
        raise errors.values_not_in_order(extra)
    return [v for v in order if v in seen]


def _coincidences(groups: list[list], index: dict, k: int) -> np.ndarray:
    matrix = np.zeros((k, k))
    for group in groups:
        counts = np.bincount([index[v] for v in group], minlength=k).astype(float)
        used = np.flatnonzero(counts)
        sub = counts[used]
        matrix[np.ix_(used, used)] += (np.outer(sub, sub) - np.diag(sub)) / (len(group) - 1)
    return matrix


def _ordinal_distance(marginals: np.ndarray) -> np.ndarray:
    k = len(marginals)
    cumulative = np.concatenate([[0.0], np.cumsum(marginals)])
    i, j = np.indices((k, k))
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    return (cumulative[hi + 1] - cumulative[lo] - (marginals[i] + marginals[j]) / 2) ** 2


def _metric_distance(values: list, level: str) -> np.ndarray:
    try:
        x = np.array(values, dtype=float)
    except (TypeError, ValueError) as e:
        raise errors.non_numeric_alpha(level) from e
    diff = x[:, None] - x[None, :]
    if level == "interval":
        return diff ** 2
    total = x[:, None] + x[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total == 0, 0.0, (diff / total) ** 2)


def _distance(level: str, values: list, marginals: np.ndarray) -> np.ndarray:
    if level == "nominal":
        return 1.0 - np.eye(len(values))
    if level == "ordinal":
        return _ordinal_distance(marginals)
    return _metric_distance(values, level)


def krippendorff_alpha(units: Iterable[Iterable], *, level: str = "nominal", order: Sequence | None = None,
                       degenerate: str = "nan") -> float:
    validate_degenerate(degenerate)
    check_choice("level", level, LEVELS)
    groups = [[v for v in u if v is not None] for u in units]
    groups = [g for g in groups if len(g) >= 2]
    if not groups:
        return NAN
    values = _value_order({v for g in groups for v in g}, level, order)
    index = {v: k for k, v in enumerate(values)}
    coincidences = _coincidences(groups, index, len(values))
    marginals = coincidences.sum(axis=1)
    distance = _distance(level, values, marginals)
    observed = float((coincidences * distance).sum())
    expected = float((np.outer(marginals, marginals) * distance).sum())
    if expected == 0:
        return undefined(observed == 0, degenerate)
    return float(1.0 - (marginals.sum() - 1) * observed / expected)


def f1(tp: float, n_a: float, n_b: float) -> float:
    return (2 * tp / (n_a + n_b)) if (n_a + n_b) else NAN


def _label_f1(a: list, b: list, label) -> float:
    tp = sum(x == label and y == label for x, y in zip(a, b))
    denominator = sum(x == label for x in a) + sum(y == label for y in b)
    return 2 * tp / denominator if denominator else 0.0


def macro_f1(a: Sequence, b: Sequence, labels: Sequence) -> float:
    a, b = _pair(a, b)
    labels = list(labels)
    if not labels:
        return NAN
    return float(np.mean([_label_f1(a, b, label) for label in labels]))
