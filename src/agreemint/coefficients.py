"""
Chance-corrected agreement coefficients on plain label sequences.

These functions work on two equal-length sequences of labels (one per unit) or, for Fleiss' kappa
and Krippendorff's alpha, on the values of each unit. `Agreement` builds those sequences from the
units a scheme defines; the functions can also be used on their own.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from . import errors
from .utils import NAN, check_choice, is_missing, sort_key, sorted_values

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
    """Check the ``degenerate`` option; raise `OptionError` if it is not "nan" or "one"."""
    check_choice("degenerate", degenerate, DEGENERATE)


def undefined(perfect: bool, degenerate: str) -> float:
    """The value of an undefined coefficient: 1 if ``degenerate`` is "one" and agreement is perfect, else nan."""
    return 1.0 if (degenerate == "one" and perfect) else NAN


def chance_corrected(observed: float, expected: float, degenerate: str) -> float:
    """``(p_o - p_e) / (1 - p_e)``, or the value for an undefined coefficient when ``p_e`` is 1."""
    if expected >= 1:
        return undefined(observed == 1, degenerate)
    return float((observed - expected) / (1 - expected))


def _pair(a: Iterable, b: Iterable) -> tuple[list, list]:
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise errors.length_mismatch(len(a), len(b))
    return a, b


def confusion_matrix(a: Sequence, b: Sequence, labels: Sequence | None = None) -> tuple[np.ndarray, list]:
    """
    Confusion matrix of two label sequences.

    Parameters
    ----------
    a, b : sequence
        Labels of the same units by two annotators.
    labels : sequence, optional
        Row and column order; by default the labels used, sorted.

    Returns
    -------
    tuple
        ``(matrix, labels)``, with ``matrix[i, j]`` the number of units labeled ``labels[i]`` in ``a``
        and ``labels[j]`` in ``b``.

    Examples
    --------
    >>> m, labels = confusion_matrix(["x", "y", "x"], ["x", "x", "x"])
    >>> labels, m.tolist()
    (['x', 'y'], [[2.0, 0.0], [1.0, 0.0]])
    """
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
    """
    Proportion of units with the same label in both sequences.

    Examples
    --------
    >>> observed_agreement(["x", "y", "x", "y"], ["x", "y", "y", "y"])
    0.75
    """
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
    """
    Cohen's kappa (Cohen 1960), optionally weighted for ordered categories (Cohen 1968).

    Parameters
    ----------
    a, b : sequence
        Labels of the same units by two annotators.
    labels : sequence, optional
        The categories, in order; required for weighted kappa unless the sorted labels are in order.
    weights : {None, "linear", "quadratic"}
        Disagreement weights ``|j - k|`` or ``(j - k)^2``; None for unweighted kappa.
    degenerate : {"nan", "one"}
        Value when the coefficient is undefined because one category was used throughout (expected
        agreement 1): ``nan``, or 1 when the observed agreement is perfect.

    Returns
    -------
    float

    Examples
    --------
    >>> cohen_kappa(["pos", "neg", "neu", "pos"], ["pos", "pos", "neu", "pos"])
    0.5555555555555556
    """
    validate_degenerate(degenerate)
    check_choice("weights", weights, WEIGHTS)
    matrix, labels = confusion_matrix(a, b, labels)
    n = matrix.sum()
    if n == 0:
        return NAN
    # Kappa as 1 - observed/expected disagreement; with 0/1 weights this equals (p_o - p_e) / (1 - p_e).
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
    """
    Scott's pi (Scott 1955): chance agreement from the pooled category proportions.

    Parameters
    ----------
    a, b : sequence
        Labels of the same units by two annotators.
    labels : sequence, optional
        The categories.
    degenerate : {"nan", "one"}
        Value when the coefficient is undefined because one category was used throughout (expected
        agreement 1): ``nan``, or 1 when the observed agreement is perfect.

    Returns
    -------
    float
    """
    validate_degenerate(degenerate)
    a, b = _pair(a, b)
    if not a:
        return NAN
    po, pooled, _ = _observed_and_pooled(a, b, labels)
    return chance_corrected(po, float((pooled ** 2).sum()), degenerate)


def bennett_s(a: Sequence, b: Sequence, *, n_categories: int | None = None, labels: Sequence | None = None,
              degenerate: str = "nan") -> float:
    """
    Bennett, Alpert and Goldstein's S: chance agreement ``1/q`` for ``q`` categories.

    Parameters
    ----------
    a, b : sequence
        Labels of the same units by two annotators.
    n_categories : int, optional
        Number of possible categories ``q``; by default the number of labels used (or listed).
    labels : sequence, optional
        The categories.
    degenerate : {"nan", "one"}
        Value when the coefficient is undefined because one category was used throughout (expected
        agreement 1): ``nan``, or 1 when the observed agreement is perfect.

    Returns
    -------
    float
    """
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
    """
    Gwet's AC1 (Gwet 2008), less affected than kappa when one category dominates.

    Parameters
    ----------
    a, b : sequence
        Labels of the same units by two annotators.
    labels : sequence, optional
        The categories.
    degenerate : {"nan", "one"}
        Value when the coefficient is undefined because one category was used throughout (expected
        agreement 1): ``nan``, or 1 when the observed agreement is perfect.

    Returns
    -------
    float
    """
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
    """
    Fleiss' kappa (Fleiss 1971) for any fixed number of raters per unit.

    Parameters
    ----------
    ratings : sequence of sequences
        The labels each unit received, one inner sequence per unit, all of the same length; or, with
        ``counts=True``, a units-by-categories table of counts.
    counts : bool
        Whether ``ratings`` is a table of counts.
    degenerate : {"nan", "one"}
        Value when the coefficient is undefined because one category was used throughout (expected
        agreement 1): ``nan``, or 1 when the observed agreement is perfect.

    Returns
    -------
    float

    Examples
    --------
    >>> round(fleiss_kappa([["a", "a", "a"], ["b", "b", "a"], ["b", "b", "b"]]), 3)
    0.55
    """
    validate_degenerate(degenerate)
    table = np.asarray(ratings, dtype=float) if counts else _count_table(ratings)
    if table.size == 0:
        return NAN
    raters = table.sum(axis=1)
    if not np.all(raters == raters[0]) or raters[0] < 2:
        raise errors.unequal_raters()
    m = raters[0]
    # Proportion of agreeing rater pairs within each unit, then averaged over units.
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


# Coincidence matrix of Krippendorff's alpha: every ordered pair of values from different coders of a unit adds
# 1 / (m - 1), with m the number of values of that unit.
def _coincidences(groups: list[list], index: dict, k: int) -> np.ndarray:
    matrix = np.zeros((k, k))
    for group in groups:
        counts = np.bincount([index[v] for v in group], minlength=k).astype(float)
        used = np.flatnonzero(counts)
        sub = counts[used]
        matrix[np.ix_(used, used)] += (np.outer(sub, sub) - np.diag(sub)) / (len(group) - 1)
    return matrix


# Ordinal distance: squared number of values between two categories, counting each end category half.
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
    if (total == 0).any():
        # The ratio distance ((a - b) / (a + b))^2 is undefined when a + b = 0: a ratio scale has a true zero and
        # positive values.
        raise errors.ratio_needs_positive([v for v in values if float(v) <= 0])
    return (diff / total) ** 2


def _distance(level: str, values: list, marginals: np.ndarray) -> np.ndarray:
    if level == "nominal":
        return 1.0 - np.eye(len(values))
    if level == "ordinal":
        return _ordinal_distance(marginals)
    return _metric_distance(values, level)


def krippendorff_alpha(units: Iterable[Iterable], *, level: str = "nominal", order: Sequence | None = None,
                       degenerate: str = "nan") -> float:
    """
    Krippendorff's alpha (Krippendorff 2004, 2011) for any number of coders and missing values.

    Parameters
    ----------
    units : iterable of iterables
        The values each unit received; ``None`` or NaN (as in NumPy arrays and pandas data frames) marks a
        missing value. Units with fewer than two values are not pairable and are skipped.
    level : {"nominal", "ordinal", "interval", "ratio"}
        Level of measurement, which sets the distance between values.
    order : sequence, optional
        Order of the values for the ordinal level (default: sorted).
    degenerate : {"nan", "one"}
        Value when the coefficient is undefined because one category was used throughout (expected
        agreement 1): ``nan``, or 1 when the observed agreement is perfect.

    Returns
    -------
    float

    Examples
    --------
    >>> round(krippendorff_alpha([["a", "a"], ["b", "b"], ["a", "b"], ["b", None]]), 3)
    0.444
    """
    validate_degenerate(degenerate)
    check_choice("level", level, LEVELS)
    groups = [[v for v in u if not is_missing(v)] for u in units]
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
    # alpha = 1 - (n - 1) * sum(o_ck * d_ck) / sum(n_c * n_k * d_ck), with n the number of pairable values.
    return float(1.0 - (marginals.sum() - 1) * observed / expected)


def f1(tp: float, n_a: float, n_b: float) -> float:
    """
    F1 from counts: ``2 tp / (n_a + n_b)``, the positive specific agreement of two annotators.

    Parameters
    ----------
    tp : float
        Units both annotators marked.
    n_a, n_b : float
        Units each annotator marked.

    Returns
    -------
    float
        ``nan`` if neither annotator marked anything.

    Examples
    --------
    >>> f1(2, 2, 3)
    0.8
    """
    return (2 * tp / (n_a + n_b)) if (n_a + n_b) else NAN


def _label_f1(a: list, b: list, label) -> float:
    tp = sum(x == label and y == label for x, y in zip(a, b))
    denominator = sum(x == label for x in a) + sum(y == label for y in b)
    return 2 * tp / denominator if denominator else 0.0


def macro_f1(a: Sequence, b: Sequence, labels: Sequence) -> float:
    """
    F1 per label, averaged over the given labels (each label in turn treated as the positive class).

    Parameters
    ----------
    a, b : sequence
        Labels of the same units by two annotators.
    labels : sequence
        The labels to average over.

    Returns
    -------
    float
    """
    a, b = _pair(a, b)
    labels = list(labels)
    if not labels:
        return NAN
    return float(np.mean([_label_f1(a, b, label) for label in labels]))
