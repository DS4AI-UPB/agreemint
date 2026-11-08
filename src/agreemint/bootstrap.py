"""Bootstrap intervals that resample items and, for means over pairs, annotators.

The units of one item are not independent, so every interval in agreemint resamples whole items. Each
pairwise statistic is a function of sums over items (a confusion matrix for kappa and alpha, two counts for
F1 and for proportions of agreement), so a resample is a vector of multinomial item counts and its statistic
is computed from weighted sums, without copying the data. Intervals are percentile intervals or
bias-corrected and accelerated (BCa) intervals (Efron 1987), whose acceleration comes from the jackknife
over items.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from statistics import NormalDist

import numpy as np

from .coefficients import _disagreement_weights, _metric_distance
from .utils import NAN, sorted_values

__all__ = ["DEFAULT_CONFIDENCE", "CI_METHODS", "Statistic", "interval", "kappa_samples", "f1_samples",
           "kappa_interval", "f1_interval", "item_samples", "item_jackknife", "mean_samples", "pair_mean_samples",
           "pair_mean_jackknife", "f1_statistic", "proportion_statistic", "kappa_statistic", "alpha_statistic"]

#: Resamples drawn at once; bounds the memory used by one batch of weighted sums.
BATCH = 200
#: Tolerance below which ``1 - p_e`` counts as zero (kappa undefined).
EPSILON = 1e-12
#: Confidence level of the intervals unless another one is chosen.
DEFAULT_CONFIDENCE = 0.95
#: Interval methods: percentile, and bias-corrected and accelerated.
CI_METHODS = ("percentile", "bca")
#: Largest item-by-cell table kept in memory to sum confusion matrices by a matrix product.
DENSE_CELLS = 4_000_000


def interval(samples, confidence: float = DEFAULT_CONFIDENCE, *, method: str = "percentile",
             estimate: float | None = None, jackknife=None) -> tuple[tuple[float, float], int]:
    """
    Percentile or BCa interval of bootstrap samples.

    Parameters
    ----------
    samples : array-like of float
        The statistic computed on each resample; ``nan`` marks a resample in which it is undefined.
    confidence : float
        Confidence level, between 0 and 1.
    method : {"percentile", "bca"}
        ``"bca"`` corrects the percentiles for the bias and skewness of the bootstrap distribution; it
        needs ``estimate`` and ``jackknife``, and falls back to the percentile interval when the estimate
        lies outside the bootstrap distribution.
    estimate : float, optional
        The statistic on the data as they are (for ``"bca"``).
    jackknife : array-like of float, optional
        The statistic with each item left out in turn (for ``"bca"``).

    Returns
    -------
    tuple
        ``((low, high), undefined)``: the interval, computed from the defined resamples only, and the
        number of resamples left out because the statistic was undefined. The interval is
        ``(nan, nan)`` when no resample is defined.

    Examples
    --------
    >>> interval([0.1, 0.2, 0.3, float("nan")], confidence=0.5)
    ((0.15000000000000002, 0.25), 1)
    """
    values = np.asarray(samples, dtype=float)
    finite = values[~np.isnan(values)]
    undefined = int(values.size - finite.size)
    if not finite.size:
        return (NAN, NAN), undefined
    # Rounding keeps the 95% tails at exactly 2.5 and 97.5 despite floating-point error in 1 - 0.95.
    tail = round(50.0 * (1.0 - confidence), 10)
    tails = [tail, 100.0 - tail]
    if method == "bca":
        tails = _bca_tails(finite, estimate, jackknife, confidence) or tails
    lo, hi = np.percentile(finite, tails)
    return (float(lo), float(hi)), undefined


def _bca_tails(finite: np.ndarray, estimate, jackknife, confidence: float) -> list[float] | None:
    """Percentiles of the BCa interval, or None when the correction is not defined."""
    if estimate is None or jackknife is None or np.isnan(estimate):
        return None
    normal = NormalDist()
    below = (np.sum(finite < estimate) + 0.5 * np.sum(finite == estimate)) / finite.size
    if not 0.0 < below < 1.0:
        return None
    bias = normal.inv_cdf(below)
    values = np.asarray(jackknife, dtype=float)
    values = values[~np.isnan(values)]
    spread = values.mean() - values if values.size else values
    scale = 6.0 * float((spread ** 2).sum()) ** 1.5
    acceleration = float((spread ** 3).sum()) / scale if scale > 0 else 0.0
    tails = []
    for z in (normal.inv_cdf((1.0 - confidence) / 2), normal.inv_cdf((1.0 + confidence) / 2)):
        denominator = 1.0 - acceleration * (bias + z)
        if denominator <= 0:
            return None
        tails.append(100.0 * normal.cdf(bias + (bias + z) / denominator))
    return tails


def _resampled_counts(n_items: int, rounds: int, rng):
    """Yield batches of multinomial item counts, one row per resample."""
    probabilities = np.full(n_items, 1.0 / n_items)
    done = 0
    while done < rounds:
        size = min(BATCH, rounds - done)
        yield rng.multinomial(n_items, probabilities, size=size).astype(float)
        done += size


def _leave_one_out_counts(n_items: int):
    """Yield batches of item counts that leave out one item each, for the jackknife."""
    for start in range(0, n_items, BATCH):
        stop = min(start + BATCH, n_items)
        counts = np.ones((stop - start, n_items))
        counts[np.arange(stop - start), np.arange(start, stop)] = 0.0
        yield counts


class Statistic:
    """
    A statistic of per-item data that the bootstrap recomputes from item counts.

    Row ``r`` of the counts says how often each item is drawn in resample ``r``; a row of ones gives the
    statistic on the data as they are, and a row with one zero leaves that item out.

    Parameters
    ----------
    n_items : int
        Number of items.
    compute : callable
        Function of a 2-D array of item counts (one row per resample) returning one value per row.
    """
    def __init__(self, n_items: int, compute: Callable[[np.ndarray], np.ndarray]):
        self.n_items = n_items
        self._compute = compute

    def values(self, counts: np.ndarray) -> np.ndarray:
        """The statistic for each row of item counts."""
        return np.asarray(self._compute(counts), dtype=float)

    def samples(self, rounds: int, seed: int) -> np.ndarray:
        """The statistic on ``rounds`` item resamples drawn with the given seed."""
        rng = np.random.default_rng(seed)
        batches = [self.values(counts) for counts in _resampled_counts(self.n_items, rounds, rng)]
        return np.concatenate(batches) if batches else np.array([])

    def jackknife(self) -> np.ndarray:
        """The statistic with each item left out in turn."""
        batches = [self.values(counts) for counts in _leave_one_out_counts(self.n_items)]
        return np.concatenate(batches) if batches else np.array([])


def _ratio(numerator: np.ndarray, denominator: np.ndarray, empty: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, numerator / denominator, empty)


def f1_statistic(per_item: Sequence[tuple[int, int]], degenerate: str = "nan") -> Statistic:
    """
    F1 as a `Statistic`: twice the shared units over all units.

    Parameters
    ----------
    per_item : list of (shared, total) pairs
        For each item, the number of units both annotators marked and the sum of the numbers each marked.
    degenerate : {"nan", "one"}
        With ``"one"``, a resample in which nobody marked anything counts as perfect agreement.
    """
    doubled_tp, totals = _f1_sums(per_item)
    empty = 1.0 if degenerate == "one" else np.nan
    return Statistic(len(per_item), lambda counts: _ratio(counts @ doubled_tp, counts @ totals, empty))


def proportion_statistic(per_item: Sequence[tuple[int, int]]) -> Statistic:
    """
    A proportion of agreement as a `Statistic`.

    Parameters
    ----------
    per_item : list of (agreeing, compared) pairs
        For each item, the number of comparisons that agree and the number of comparisons.
    """
    agreeing = np.array([float(a) for a, _ in per_item])
    compared = np.array([float(n) for _, n in per_item])
    return Statistic(len(per_item), lambda counts: _ratio(counts @ agreeing, counts @ compared, np.nan))


class _LabelPairs:
    """The label pairs of each item as counts of the cells of one confusion matrix over ``labels``."""
    def __init__(self, per_item: Sequence[list], labels: Sequence):
        code = {label: k for k, label in enumerate(labels)}
        self.size, self.n_items = len(labels), len(per_item)
        item_index, cells = [], []
        for n, item in enumerate(per_item):
            for a, b in item:
                if a in code and b in code:
                    item_index.append(n)
                    cells.append(code[a] * self.size + code[b])
        self.item_index, self.cells = np.array(item_index, dtype=int), np.array(cells, dtype=int)
        self.dense = None
        if self.n_items * self.size ** 2 <= DENSE_CELLS:
            self.dense = np.zeros((self.n_items, self.size ** 2))
            np.add.at(self.dense, (self.item_index, self.cells), 1.0)

    def confusions(self, counts: np.ndarray) -> np.ndarray:
        """One confusion matrix per row of item counts."""
        if self.dense is not None:
            flat = counts @ self.dense
        else:
            # Each label pair is weighted by how often its item was drawn in the resample.
            weights = counts[:, self.item_index]
            flat = np.stack([np.bincount(self.cells, weights=row, minlength=self.size ** 2) for row in weights])
        return flat.reshape(-1, self.size, self.size)


def _kappa_from_confusions(confusions: np.ndarray, degenerate: str) -> np.ndarray:
    """Cohen's kappa of a stack of confusion matrices (one per resample), vectorized."""
    n = confusions.sum(axis=(1, 2))
    safe = np.where(n > 0, n, 1.0)
    observed = np.trace(confusions, axis1=1, axis2=2) / safe
    expected = (confusions.sum(axis=2) * confusions.sum(axis=1)).sum(axis=1) / (safe * safe)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = (observed - expected) / (1.0 - expected)
    # p_e = 1 (one category throughout): kappa is undefined, or 1 for perfect agreement if asked.
    undefined = 1.0 - expected <= EPSILON
    fill = np.where(observed >= 1.0 - EPSILON, 1.0, np.nan) if degenerate == "one" else np.nan
    kappa = np.where(undefined, fill, kappa)
    return np.where(n > 0, kappa, np.nan)


def _weighted_kappa_from_confusions(confusions: np.ndarray, weights: np.ndarray, degenerate: str) -> np.ndarray:
    """Weighted kappa, 1 - observed / expected disagreement, of a stack of confusion matrices."""
    n = confusions.sum(axis=(1, 2))
    safe = np.where(n > 0, n, 1.0)
    expected = confusions.sum(axis=2)[:, :, None] * confusions.sum(axis=1)[:, None, :] / safe[:, None, None]
    observed_disagreement = (weights * confusions).sum(axis=(1, 2))
    expected_disagreement = (weights * expected).sum(axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = 1.0 - observed_disagreement / expected_disagreement
    undefined = expected_disagreement <= EPSILON * safe
    fill = np.where(observed_disagreement <= EPSILON * safe, 1.0, np.nan) if degenerate == "one" else np.nan
    kappa = np.where(undefined, fill, kappa)
    return np.where(n > 0, kappa, np.nan)


def _alpha_from_confusions(confusions: np.ndarray, level: str, values: Sequence, degenerate: str) -> np.ndarray:
    """Krippendorff's alpha for two coders from a stack of confusion matrices (no missing values)."""
    coincidences = confusions + confusions.transpose(0, 2, 1)
    marginals = coincidences.sum(axis=2)
    n = marginals.sum(axis=1)
    k = len(values)
    if level == "nominal":
        distance = np.broadcast_to(1.0 - np.eye(k), coincidences.shape)
    elif level == "ordinal":
        # Squared number of values between two categories, counting each end category half.
        cumulative = np.concatenate([np.zeros((len(n), 1)), np.cumsum(marginals, axis=1)], axis=1)
        i, j = np.indices((k, k))
        lo, hi = np.minimum(i, j), np.maximum(i, j)
        distance = (cumulative[:, hi + 1] - cumulative[:, lo] - (marginals[:, i] + marginals[:, j]) / 2) ** 2
    else:
        distance = np.broadcast_to(_metric_distance(list(values), level), coincidences.shape)
    observed = (coincidences * distance).sum(axis=(1, 2))
    expected = (marginals[:, :, None] * marginals[:, None, :] * distance).sum(axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = 1.0 - (n - 1.0) * observed / expected
    fill = np.where(observed == 0, 1.0, np.nan) if degenerate == "one" else np.nan
    alpha = np.where(expected == 0, fill, alpha)
    return np.where(n > 0, alpha, np.nan)


def _labels_of(per_item: Sequence[list]) -> list:
    return sorted_values(label for item in per_item for pair in item for label in pair)


def kappa_statistic(per_item: Sequence[list], degenerate: str = "nan", *, labels: Sequence | None = None,
                    weights: str | None = None) -> Statistic | None:
    """
    Cohen's kappa, optionally weighted, as a `Statistic`.

    Parameters
    ----------
    per_item : list of lists of (label_a, label_b) pairs
        The label pairs of each item, in item order.
    degenerate : {"nan", "one"}
        What kappa is when it is undefined in a resample.
    labels : sequence, optional
        The categories, in order; pairs with a label outside them are left out. By default, every label
        that occurs.
    weights : {None, "linear", "quadratic"}
        Disagreement weights of weighted kappa.

    Returns
    -------
    Statistic or None
        None when there are no labels at all.
    """
    labels = _labels_of(per_item) if labels is None else list(labels)
    if not labels:
        return None
    pairs = _LabelPairs(per_item, labels)
    if weights is None:
        return Statistic(len(per_item), lambda counts: _kappa_from_confusions(pairs.confusions(counts), degenerate))
    w = _disagreement_weights(len(labels), weights)
    return Statistic(len(per_item),
                     lambda counts: _weighted_kappa_from_confusions(pairs.confusions(counts), w, degenerate))


def alpha_statistic(per_item: Sequence[list], level: str = "nominal", degenerate: str = "nan", *,
                    order: Sequence | None = None) -> Statistic | None:
    """
    Krippendorff's alpha of two coders as a `Statistic`.

    Parameters
    ----------
    per_item : list of lists of (value_a, value_b) pairs
        The value pairs of each item, in item order.
    level : {"nominal", "ordinal", "interval", "ratio"}
        Level of measurement.
    degenerate : {"nan", "one"}
        What alpha is when it is undefined in a resample.
    order : sequence, optional
        Order of the values for the ordinal level; pairs with a value outside it are left out.

    Returns
    -------
    Statistic or None
        None when there are no values at all.
    """
    values = list(order) if (level == "ordinal" and order is not None) else _labels_of(per_item)
    if not values:
        return None
    pairs = _LabelPairs(per_item, values)
    return Statistic(len(per_item),
                     lambda counts: _alpha_from_confusions(pairs.confusions(counts), level, values, degenerate))


def kappa_samples(kappa_items: Sequence[list], rounds: int, seed: int, degenerate: str) -> np.ndarray:
    """
    Cohen's kappa on ``rounds`` item resamples.

    Parameters
    ----------
    kappa_items : list of lists of (label_a, label_b) pairs
        The label pairs of each item, in item order.
    rounds : int
        Number of resamples.
    seed : int
        Seed of the random number generator.
    degenerate : {"nan", "one"}
        What kappa is when it is undefined in a resample.

    Returns
    -------
    numpy.ndarray
        One value per resample (empty if there are no label pairs).
    """
    statistic = kappa_statistic(kappa_items, degenerate)
    return np.array([]) if statistic is None else statistic.samples(rounds, seed)


def f1_samples(per_item: Sequence[tuple[int, int]], rounds: int, seed: int,
               degenerate: str = "nan") -> np.ndarray:
    """
    F1 on ``rounds`` item resamples.

    Parameters
    ----------
    per_item : list of (shared, total) pairs
        For each item, the number of units both annotators marked and the sum of the numbers each marked.
    rounds, seed, degenerate
        As in `kappa_samples`. With ``degenerate="one"``, a resample in which nobody marked anything
        counts as perfect agreement.

    Returns
    -------
    numpy.ndarray
        One value per resample.
    """
    return f1_statistic(per_item, degenerate).samples(rounds, seed)


def _f1_sums(per_item: Sequence[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Twice the shared units and the total units of each item."""
    return (np.array([2.0 * tp for tp, _ in per_item], dtype=float),
            np.array([float(total) for _, total in per_item], dtype=float))


def item_samples(per_item: Sequence, statistic: Callable[[list], float], rounds: int, seed: int) -> np.ndarray:
    """
    A statistic of pooled item data on ``rounds`` item resamples.

    Used for coefficients that are not ratios of item sums, such as Krippendorff's alpha and Fleiss'
    kappa over all annotators. Each resample repeats every item as often as it was drawn and calls
    ``statistic`` on the pooled list.

    Parameters
    ----------
    per_item : list of lists
        The data of each item (for example the units of analysis of that item).
    statistic : callable
        Function of the pooled list of item data, returning a float (``nan`` if undefined).
    rounds, seed
        Number of resamples and seed of the random number generator.

    Returns
    -------
    numpy.ndarray
        One value per resample.
    """
    rng = np.random.default_rng(seed)
    samples = []
    for counts in _resampled_counts(len(per_item), rounds, rng):
        for row in counts.astype(int):
            pooled = [u for data, times in zip(per_item, row) for _ in range(times) for u in data]
            samples.append(statistic(pooled))
    return np.array(samples, dtype=float)


def item_jackknife(per_item: Sequence, statistic: Callable[[list], float]) -> np.ndarray:
    """The statistic of pooled item data with each item left out in turn (see `item_samples`)."""
    return np.array([statistic([u for k, data in enumerate(per_item) if k != left_out for u in data])
                     for left_out in range(len(per_item))], dtype=float)


def _pair_values(parts: Sequence[tuple[Statistic, np.ndarray]], counts: np.ndarray) -> np.ndarray:
    """The statistic of every pair for a batch of item counts: one row per resample, one column per pair."""
    values = np.full((counts.shape[0], len(parts)), np.nan)
    for k, (statistic, positions) in enumerate(parts):
        if statistic is not None:
            values[:, k] = statistic.values(counts[:, positions])
    return values


def _weighted_means(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Means over the defined pairs of each row, with a weight per pair (or per row and pair)."""
    defined = ~np.isnan(values) & (weights > 0)
    total = np.where(defined, weights, 0.0).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        means = np.where(defined, values * weights, 0.0).sum(axis=1) / total
    return np.where(total > 0, means, np.nan)


def pair_mean_samples(parts: Sequence[tuple[Statistic | None, Sequence[int]]], n_items: int, rounds: int,
                      seed: int, *, annotators: tuple[int, Sequence[tuple[int, int]]] | None = None) -> np.ndarray:
    """
    The mean of a pairwise statistic over pairs of annotators on ``rounds`` resamples.

    Each resample draws the items once and applies the same draw to every pair, so pairs that share items
    are resampled together and the dependence between them is kept. In each resample, pairs on which the
    statistic is undefined are left out of the mean, as they are from the mean itself.

    Parameters
    ----------
    parts : list of (Statistic, positions)
        One entry per pair: its statistic (None if it has no data) and, for each item of the pair, its index
        among the ``n_items`` items that are resampled.
    n_items : int
        Number of items that are resampled.
    rounds, seed
        Number of resamples and seed of the random number generator.
    annotators : (n_annotators, pair_annotators), optional
        Also resample the annotators: each resample draws ``n_annotators`` annotators with replacement and
        weighs each pair by the product of how often its two annotators were drawn, so that pairs of an
        annotator with itself never count. ``pair_annotators`` gives the indices of the two annotators of
        each pair, in the order of ``parts``. The item draws are the same as without this option.

    Returns
    -------
    numpy.ndarray
        One value per resample (``nan`` where the statistic is undefined for every pair drawn).
    """
    parts = [(statistic, np.asarray(positions, dtype=int)) for statistic, positions in parts]
    rng = np.random.default_rng(seed)
    if annotators is not None:
        n_annotators, pair_annotators = annotators
        first, second = (np.array([p[k] for p in pair_annotators], dtype=int) for k in (0, 1))
        annotator_rng = np.random.default_rng([seed, 1])
    samples = []
    for counts in _resampled_counts(n_items, rounds, rng):
        values = _pair_values(parts, counts)
        if annotators is None:
            weights = np.ones_like(values)
        else:
            drawn = annotator_rng.multinomial(n_annotators, np.full(n_annotators, 1.0 / n_annotators),
                                              size=counts.shape[0]).astype(float)
            weights = drawn[:, first] * drawn[:, second]
        samples.extend(_weighted_means(values, weights))
    return np.array(samples)


def pair_mean_jackknife(parts: Sequence[tuple[Statistic | None, Sequence[int]]], n_items: int) -> np.ndarray:
    """The mean of a pairwise statistic over pairs with each item left out in turn (see `pair_mean_samples`)."""
    parts = [(statistic, np.asarray(positions, dtype=int)) for statistic, positions in parts]
    out = []
    for counts in _leave_one_out_counts(n_items):
        values = _pair_values(parts, counts)
        out.extend(_weighted_means(values, np.ones_like(values)))
    return np.array(out)


def mean_samples(parts: Sequence[tuple[str, Sequence[int], Sequence]], n_items: int, rounds: int, seed: int,
                 degenerate: str = "nan") -> np.ndarray:
    """
    The mean of a pairwise statistic over pairs of annotators on ``rounds`` item resamples.

    Each resample draws the items once and applies the same draw to every pair, so pairs that share items
    are resampled together and the dependence between them is kept. In each resample, pairs on which the
    statistic is undefined are left out of the mean, as they are from the mean itself.

    Parameters
    ----------
    parts : list of (kind, positions, per_item)
        One entry per pair. ``kind`` is ``"kappa"`` or ``"f1"``; ``positions`` gives, for each item of the
        pair, its index among the ``n_items`` items that are resampled; ``per_item`` holds the label
        pairs of each item (kappa, as in `kappa_samples`) or its (shared, total) counts (F1, as in
        `f1_samples`).
    n_items : int
        Number of items that are resampled.
    rounds, seed, degenerate
        As in `kappa_samples`.

    Returns
    -------
    numpy.ndarray
        One value per resample (``nan`` where the statistic is undefined for every pair).

    Examples
    --------
    >>> parts = [("f1", [0, 1], [(1, 2), (0, 2)]), ("f1", [1, 2], [(1, 2), (1, 2)])]
    >>> mean_samples(parts, 3, rounds=4, seed=1).shape
    (4,)
    """
    statistics = [(kappa_statistic(per_item, degenerate) if kind == "kappa" else f1_statistic(per_item, degenerate),
                   positions) for kind, positions, per_item in parts]
    return pair_mean_samples(statistics, n_items, rounds, seed)


def kappa_interval(kappa_items: Sequence[list], rounds: int, seed: int, degenerate: str,
                   confidence: float = DEFAULT_CONFIDENCE) -> tuple[float, float]:
    """Percentile interval of Cohen's kappa over item resamples; see `kappa_samples`."""
    return interval(kappa_samples(kappa_items, rounds, seed, degenerate), confidence)[0]


def f1_interval(per_item: Sequence[tuple[int, int]], rounds: int, seed: int, degenerate: str = "nan",
                confidence: float = DEFAULT_CONFIDENCE) -> tuple[float, float]:
    """Percentile interval of F1 over item resamples; see `f1_samples`."""
    return interval(f1_samples(per_item, rounds, seed, degenerate), confidence)[0]
