from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .utils import NAN, sorted_values

__all__ = ["kappa_interval", "f1_interval"]

BATCH = 200
EPSILON = 1e-12


def _percentile_interval(values) -> tuple[float, float]:
    finite = np.array([v for v in values if v is not None and not np.isnan(v)])
    if not len(finite):
        return (NAN, NAN)
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return (float(lo), float(hi))


def _resampled_counts(n_items: int, rounds: int, rng):
    probabilities = np.full(n_items, 1.0 / n_items)
    done = 0
    while done < rounds:
        size = min(BATCH, rounds - done)
        yield rng.multinomial(n_items, probabilities, size=size).astype(float)
        done += size


def _kappa_from_confusions(confusions: np.ndarray, degenerate: str) -> np.ndarray:
    n = confusions.sum(axis=(1, 2))
    safe = np.where(n > 0, n, 1.0)
    observed = np.trace(confusions, axis1=1, axis2=2) / safe
    expected = (confusions.sum(axis=2) * confusions.sum(axis=1)).sum(axis=1) / (safe * safe)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = (observed - expected) / (1.0 - expected)
    undefined = 1.0 - expected <= EPSILON
    fill = np.where(observed >= 1.0 - EPSILON, 1.0, np.nan) if degenerate == "one" else np.nan
    kappa = np.where(undefined, fill, kappa)
    return np.where(n > 0, kappa, np.nan)


def _encode_cells(kappa_items: Sequence[list]) -> tuple[np.ndarray, np.ndarray, int] | None:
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


def kappa_interval(kappa_items: Sequence[list], rounds: int, seed: int, degenerate: str) -> tuple[float, float]:
    encoded = _encode_cells(kappa_items)
    if encoded is None:
        return (NAN, NAN)
    item_index, cells, size = encoded
    rng = np.random.default_rng(seed)
    samples = []
    for counts in _resampled_counts(len(kappa_items), rounds, rng):
        weights = counts[:, item_index]
        confusions = np.stack([np.bincount(cells, weights=row, minlength=size * size) for row in weights])
        samples.extend(_kappa_from_confusions(confusions.reshape(-1, size, size), degenerate))
    return _percentile_interval(samples)


def f1_interval(per_item: Sequence[tuple[int, int]], rounds: int, seed: int,
                degenerate: str = "nan") -> tuple[float, float]:
    doubled_tp = np.array([2.0 * tp for tp, _ in per_item])
    totals = np.array([float(total) for _, total in per_item])
    nothing_marked = 1.0 if degenerate == "one" else np.nan
    rng = np.random.default_rng(seed)
    samples = []
    for counts in _resampled_counts(len(per_item), rounds, rng):
        numerator, denominator = counts @ doubled_tp, counts @ totals
        with np.errstate(divide="ignore", invalid="ignore"):
            samples.extend(np.where(denominator > 0, numerator / denominator, nothing_marked))
    return _percentile_interval(samples)
