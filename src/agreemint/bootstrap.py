"""Percentile bootstrap intervals that resample items.

The units of one item are not independent, so every interval in agreemint resamples whole items. Each
statistic is a ratio of sums over items (a confusion matrix for kappa, two counts for F1), so a resample
is a vector of multinomial item counts and its statistic is computed from weighted sums, without
copying the data.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .utils import NAN, sorted_values

__all__ = ["DEFAULT_CONFIDENCE", "interval", "kappa_samples", "f1_samples", "kappa_interval", "f1_interval",
           "item_samples", "mean_samples"]

#: Resamples drawn at once; bounds the memory used by one batch of weighted sums.
BATCH = 200
#: Tolerance below which ``1 - p_e`` counts as zero (kappa undefined).
EPSILON = 1e-12
#: Confidence level of the intervals unless another one is chosen.
DEFAULT_CONFIDENCE = 0.95


def interval(samples, confidence: float = DEFAULT_CONFIDENCE) -> tuple[tuple[float, float], int]:
    """
    Percentile interval of bootstrap samples.

    Parameters
    ----------
    samples : array-like of float
        The statistic computed on each resample; ``nan`` marks a resample in which it is undefined.
    confidence : float
        Confidence level, between 0 and 1.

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
    lo, hi = np.percentile(finite, [tail, 100.0 - tail])
    return (float(lo), float(hi)), undefined


def _resampled_counts(n_items: int, rounds: int, rng):
    """Yield batches of multinomial item counts, one row per resample."""
    probabilities = np.full(n_items, 1.0 / n_items)
    done = 0
    while done < rounds:
        size = min(BATCH, rounds - done)
        yield rng.multinomial(n_items, probabilities, size=size).astype(float)
        done += size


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


def _encode_cells(kappa_items: Sequence[list]) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Encode every label pair as a cell index of the confusion matrix, remembering its item."""
    labels = sorted_values(label for item in kappa_items for pair in item for label in pair)
    if not labels:
        return None
    code = {label: k for k, label in enumerate(labels)}
    size = len(labels)
    item_index, cells = [], []
    for n, item in enumerate(kappa_items):
        for a, b in item:
            item_index.append(n)
            cells.append(code[a] * size + code[b])
    return np.array(item_index), np.array(cells), size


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
    encoded = _encode_cells(kappa_items)
    if encoded is None:
        return np.array([])
    rng = np.random.default_rng(seed)
    samples = []
    for counts in _resampled_counts(len(kappa_items), rounds, rng):
        samples.extend(_kappa_of_counts(encoded, counts, degenerate))
    return np.array(samples)


def _kappa_of_counts(encoded: tuple[np.ndarray, np.ndarray, int], counts: np.ndarray, degenerate: str) -> np.ndarray:
    """Kappa for a batch of item counts (one row per resample), from the encoded label pairs."""
    item_index, cells, size = encoded
    # Each label pair is weighted by how often its item was drawn in the resample.
    weights = counts[:, item_index]
    confusions = np.stack([np.bincount(cells, weights=row, minlength=size * size) for row in weights])
    return _kappa_from_confusions(confusions.reshape(-1, size, size), degenerate)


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
    sums = _f1_sums(per_item)
    rng = np.random.default_rng(seed)
    samples = []
    for counts in _resampled_counts(len(per_item), rounds, rng):
        samples.extend(_f1_of_counts(sums, counts, degenerate))
    return np.array(samples)


def _f1_sums(per_item: Sequence[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Twice the shared units and the total units of each item."""
    return (np.array([2.0 * tp for tp, _ in per_item], dtype=float),
            np.array([float(total) for _, total in per_item], dtype=float))


def _f1_of_counts(sums: tuple[np.ndarray, np.ndarray], counts: np.ndarray, degenerate: str) -> np.ndarray:
    """F1 for a batch of item counts (one row per resample)."""
    doubled_tp, totals = sums
    numerator, denominator = counts @ doubled_tp, counts @ totals
    nothing_marked = 1.0 if degenerate == "one" else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, numerator / denominator, nothing_marked)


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
    prepared = []
    for kind, positions, per_item in parts:
        positions = np.asarray(positions, dtype=int)
        if kind == "kappa":
            prepared.append((kind, positions, _encode_cells(per_item)))
        else:
            prepared.append((kind, positions, _f1_sums(per_item)))
    rng = np.random.default_rng(seed)
    samples = []
    for counts in _resampled_counts(n_items, rounds, rng):
        values = np.full((counts.shape[0], len(prepared)), np.nan)
        for k, (kind, positions, data) in enumerate(prepared):
            if data is None:
                continue
            pair_counts = counts[:, positions]
            values[:, k] = (_kappa_of_counts(data, pair_counts, degenerate) if kind == "kappa"
                            else _f1_of_counts(data, pair_counts, degenerate))
        defined = ~np.isnan(values)
        with np.errstate(divide="ignore", invalid="ignore"):
            means = np.where(defined, values, 0.0).sum(axis=1) / defined.sum(axis=1)
        samples.extend(np.where(defined.any(axis=1), means, np.nan))
    return np.array(samples)


def kappa_interval(kappa_items: Sequence[list], rounds: int, seed: int, degenerate: str,
                   confidence: float = DEFAULT_CONFIDENCE) -> tuple[float, float]:
    """Percentile interval of Cohen's kappa over item resamples; see `kappa_samples`."""
    return interval(kappa_samples(kappa_items, rounds, seed, degenerate), confidence)[0]


def f1_interval(per_item: Sequence[tuple[int, int]], rounds: int, seed: int, degenerate: str = "nan",
                confidence: float = DEFAULT_CONFIDENCE) -> tuple[float, float]:
    """Percentile interval of F1 over item resamples; see `f1_samples`."""
    return interval(f1_samples(per_item, rounds, seed, degenerate), confidence)[0]
