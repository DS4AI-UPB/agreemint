"""
Pairwise comparison of two annotators' units: every measure of `Agreement.pair`.

`compare` tallies, item by item, the label sequences on the union of units, the matched units,
the counts for detection, exact, lenient and per-field F1, and then computes the coefficients and,
optionally, the bootstrap intervals, recomputed from the same per-item data.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np

from . import coefficients as co
from .bootstrap import (DEFAULT_CONFIDENCE, Statistic, alpha_statistic, f1_statistic, interval, kappa_statistic,
                        proportion_statistic)
from .schemes import ItemUnits, Scheme
from .units import FORWARD, REVERSE, strip_direction
from .utils import NAN, is_number, max_matching, mean_or_nan, sorted_keys, sorted_values

__all__ = ["compare", "score_samples", "pair_statistic", "label_data", "label_group", "annotation_distance",
           "MISSING", "NOT_MARKED", "DEFAULT_SEED", "label_of", "as_coded", "INTERVALS", "INTERVAL_METRICS"]

MISSING = None
# Category used for 'not marked' where a coefficient needs a value; the NUL character keeps it apart from any
# real label.
NOT_MARKED = "\0none"
DEFAULT_SEED = 20261007
#: Which measures get intervals: the headline ones (score, detection F1 and, when exact-tuple F1 is the headline,
#: kappa), or every measure the bootstrap can recompute.
INTERVALS = ("headline", "all")
#: The measures the bootstrap can recompute, in the order their intervals are added.
INTERVAL_METRICS = ("cohen_kappa", "weighted_kappa_linear", "weighted_kappa_quadratic", "krippendorff_alpha",
                    "observed_agreement", "detection_f1", "exact_f1", "lenient_f1", "label_agreement_matched",
                    "label_kappa_matched", "label_weighted_kappa_linear_matched",
                    "label_weighted_kappa_quadratic_matched", "label_alpha_matched", "element_f1")


def label_of(units: dict, identity):
    """The label of a unit in ``units``, or `MISSING` if the annotator did not mark it."""
    return units[identity].cls if identity in units else MISSING


def as_coded(values) -> list:
    """Replace `MISSING` by the explicit category `NOT_MARKED`, for coefficients that need a value."""
    return [NOT_MARKED if v is MISSING else v for v in values]


def _joined(values) -> str | None:
    return "|".join(map(str, sorted_values(values))) if values else MISSING


def _or_nan(compute, values):
    return compute() if values else NAN


class _Counts:
    def __init__(self):
        self.tp = self.a = self.b = 0

    def add(self, tp: int, a: int, b: int) -> None:
        """Add the shared and per-annotator counts of one item."""
        self.tp += tp
        self.a += a
        self.b += b

    def f1(self, empty: float = NAN) -> float:
        """F1 of the accumulated counts; ``empty`` when neither annotator marked anything."""
        return co.f1(self.tp, self.a, self.b) if self.a + self.b else empty


class _PairTally:
    def __init__(self, scheme: Scheme, span_modes: dict, min_overlap: float = 0.0):
        self.scheme = scheme
        self.span_modes = span_modes
        self.min_overlap = min_overlap
        self.universe = scheme.universe or frozenset()
        self.span_fields = scheme.span_identity
        self.fixed_positions = [i for i, f in enumerate(scheme.identity) if f not in scheme.spans]
        self.kappa_a, self.kappa_b, self.kappa_items = [], [], []
        self.union_a, self.union_b, self.union_items = [], [], []
        self.matched_a, self.matched_b, self.matched_items = [], [], []
        self.attributes = {a: ([], []) for a in scheme.attributes}
        self.detection_items, self.exact_items, self.lenient_items, self.item_equal = [], [], [], []
        self.detection, self.exact, self.lenient = _Counts(), _Counts(), _Counts()
        self.elements = {f: _Counts() for f in scheme.fields}
        self.element_items = {f: [] for f in scheme.fields}
        self.undirected_same = self.undirected_total = 0
        self.ratings_a, self.ratings_b = [], []

    # Add one item: label sequences on the union of units, detection and exact counts, matched units, per-field
    # counts and, for span schemes, the lenient matching.
    def add(self, ua: ItemUnits, ub: ItemUnits) -> None:
        """Add one item shared by the two annotators."""
        a, b = ua.units, ub.units
        self._add_label_sequences(a, b)
        common = set(a) & set(b)
        self.detection.add(len(common), len(a), len(b))
        self.detection_items.append((len(common), len(a) + len(b)))
        shared_tuples = len(ua.tuples & ub.tuples)
        self.exact.add(shared_tuples, len(ua.tuples), len(ub.tuples))
        self.exact_items.append((shared_tuples, len(ua.tuples) + len(ub.tuples)))
        self.matched_items.append([])
        for identity in sorted_keys(common):
            self._add_matched(a[identity], b[identity])
        self.item_equal.append({i: u.cls for i, u in a.items()} == {i: u.cls for i, u in b.items()})
        self._add_elements(ua, ub)
        if self.span_fields:
            self._add_lenient(a, b)

    def _add_label_sequences(self, a: dict, b: dict) -> None:
        union = set(a) | set(b)
        self.union_items.append([(label_of(a, i), label_of(b, i)) for i in sorted_keys(union)])
        for x, y in self.union_items[-1]:
            self.union_a.append(x)
            self.union_b.append(y)
        item = [(label_of(a, i), label_of(b, i)) for i in sorted_keys(union | self.universe)]
        for x, y in item:
            self.kappa_a.append(x)
            self.kappa_b.append(y)
        self.kappa_items.append(item)

    def _add_matched(self, unit_a, unit_b) -> None:
        self.matched_a.append(unit_a.cls)
        self.matched_b.append(unit_b.cls)
        self.matched_items[-1].append((unit_a.cls, unit_b.cls))
        for name, (seq_a, seq_b) in self.attributes.items():
            va, vb = unit_a.attributes.get(name), unit_b.attributes.get(name)
            if va or vb:
                seq_a.append(_joined(va))
                seq_b.append(_joined(vb))
        if self.scheme.rating is not None and unit_a.rating is not None and unit_b.rating is not None:
            self.ratings_a.append(unit_a.rating)
            self.ratings_b.append(unit_b.rating)
        if self.scheme.symmetric:
            self.undirected_total += 1
            self.undirected_same += unit_a.undirected_classes() == unit_b.undirected_classes()

    def _add_elements(self, ua: ItemUnits, ub: ItemUnits) -> None:
        for f, counts in self.elements.items():
            ea, eb = ua.elements.get(f, frozenset()), ub.elements.get(f, frozenset())
            counts.add(len(ea & eb), len(ea), len(eb))
            self.element_items[f].append((len(ea & eb), len(ea) + len(eb)))

    def _add_lenient(self, a: dict, b: dict) -> None:
        # Lenient F1 relaxes exact-tuple F1, so it works on the same labeled tuples (one per unit and label) and
        # is never below it; a tuple whose spans are all implicit matches only a tuple with the same identity.
        tuples_a = [(u, c) for u in a.values() for c in sorted_values(u.classes)]
        tuples_b = [(u, c) for u in b.values() for c in sorted_values(u.classes)]
        # A maximum bipartite matching, so that the count does not depend on the order of the units.
        matched = max_matching(tuples_a, tuples_b, self._overlapping)
        self.lenient.add(matched, len(tuples_a), len(tuples_b))
        self.lenient_items.append((matched, len(tuples_a) + len(tuples_b)))

    def _overlapping(self, x, y) -> bool:
        (u, label_u), (v, label_v) = x, y
        if self.scheme.symmetric:
            return self._overlapping_relations(u, label_u, v, label_v)
        if label_u != label_v or any(u.identity[k] != v.identity[k] for k in self.fixed_positions):
            return False
        return self._spans_overlap(u.spans, v.spans)

    def _spans_overlap(self, spans_u, spans_v) -> bool:
        for f, p, q in zip(self.span_fields, spans_u, spans_v):
            if (p is None) != (q is None):
                return False
            if p is not None and not p.overlaps(q, self.span_modes.get(f, "text"), self.scheme.case_sensitive,
                                                self.min_overlap):
                return False
        return True

    # Relations are compared with their arguments in the order the annotators wrote them: the stored order follows
    # the keys, which differ when the boundaries do.
    def _overlapping_relations(self, u, label_u, v, label_v) -> bool:
        relation_u, spans_u, directed_u = _as_written(u, label_u)
        relation_v, spans_v, directed_v = _as_written(v, label_v)
        if relation_u != relation_v:
            return False
        if directed_u and directed_v:
            return self._spans_overlap(spans_u, spans_v)
        # Without a direction, either order matches.
        return self._spans_overlap(spans_u, spans_v) or self._spans_overlap(spans_u, spans_v[::-1])


def _as_written(unit, label) -> tuple:
    """
    ``(relation, spans, directed)`` of a relation unit: the label without its direction suffix, the argument spans
    in the order the annotator wrote them, and whether the label has a direction.
    """
    if isinstance(label, str) and label.endswith(f":{REVERSE}"):
        return label[:-len(REVERSE) - 1], unit.spans[::-1], True
    if isinstance(label, str) and label.endswith(f":{FORWARD}"):
        return label[:-len(FORWARD) - 1], unit.spans, True
    return label, unit.spans, False


def _scale_with(scheme: Scheme, a: list, b: list) -> list | None:
    """
    The categories Gwet's AC1 counts: the scheme's scale, if it has one, followed by any other label used
    (a combined label such as "a|b", or 'not marked'); None to count only the labels used.
    """
    if scheme.scale is None:
        return None
    return list(scheme.scale) + sorted_values((set(a) | set(b)) - set(scheme.scale))


def _on_the_scale(label, order) -> bool:
    """Whether a label is on the ordered scale: one of ``order`` or, without an order, a number."""
    return label in order if order is not None else is_number(label)


def _on_scale(a: list, b: list, order) -> tuple[list, list]:
    """The label pairs whose labels are both on the ordered scale (see `_on_the_scale`)."""
    pairs = [(x, y) for x, y in zip(a, b) if _on_the_scale(x, order) and _on_the_scale(y, order)]
    return [x for x, _ in pairs], [y for _, y in pairs]


def _scaled_items(per_item: list, order) -> list:
    """The label pairs of each item whose labels are both on the ordered scale (see `_on_the_scale`)."""
    return [[(x, y) for x, y in item if _on_the_scale(x, order) and _on_the_scale(y, order)] for item in per_item]


def _used(per_item: list) -> set:
    """The labels in the label pairs of each item."""
    return {label for item in per_item for pair in item for label in pair}


def _weighted_scale(scheme: Scheme, used) -> list | None:
    """
    The categories weighted kappa spaces one step apart, lowest first: the scheme's order or, on a scale of numbers,
    its categories with any other number used, so that a point of the scale nobody used still keeps its neighbours
    apart; None for the labels used only.
    """
    if scheme.order is not None:
        return list(scheme.order)
    if scheme.categories is None:
        return None
    return sorted_values(set(scheme.categories) | set(used))


def _kappa_metrics(t: _PairTally, degenerate: str, kappa: float) -> dict:
    scheme, ka, kb = t.scheme, t.kappa_a, t.kappa_b
    # Weighted kappa and ordinal alpha need every label on the scale; an item with a label off it is left out.
    ordinal = scheme.single and scheme.level == "ordinal"
    order = list(scheme.order) if scheme.order else None
    oa, ob = _on_scale(ka, kb, order) if ordinal else (ka, kb)
    res = {
        "cohen_kappa": kappa,
        "scott_pi": _or_nan(lambda: co.scott_pi(ka, kb, degenerate=degenerate), ka),
        "gwet_ac1": _or_nan(lambda: co.gwet_ac1(ka, kb, labels=_scale_with(scheme, ka, kb), degenerate=degenerate),
                            ka),
        "krippendorff_alpha": _or_nan(lambda: co.krippendorff_alpha(
            [as_coded(u) for u in zip(oa, ob)], level=scheme.level if scheme.single else "nominal",
            order=scheme.order, degenerate=degenerate), oa),
    }
    if ordinal:
        scale = _weighted_scale(scheme, oa + ob)
        for w in ("linear", "quadratic"):
            res[f"weighted_kappa_{w}"] = _or_nan(
                lambda w=w: co.cohen_kappa(oa, ob, labels=scale, weights=w, degenerate=degenerate), oa)
    return res


def _ordered_label_metrics(t: _PairTally, degenerate: str) -> dict:
    scheme = t.scheme
    order = list(scheme.order) if scheme.order else None
    # Weighted kappa and alpha need every label on the scale; a unit given two labels ("a|b") is left out.
    xa, xb = _on_scale(t.matched_a, t.matched_b, order)
    res = {}
    if scheme.level == "ordinal":
        scale = _weighted_scale(scheme, xa + xb)
        for w in ("linear", "quadratic"):
            res[f"label_weighted_kappa_{w}_matched"] = _or_nan(
                lambda w=w: co.cohen_kappa(xa, xb, labels=scale, weights=w, degenerate=degenerate), xa)
    res["label_alpha_matched"] = _or_nan(lambda: co.krippendorff_alpha(
        list(zip(xa, xb)), level=scheme.level, order=order, degenerate=degenerate), xa)
    return res


def _rating_metrics(t: _PairTally, degenerate: str) -> dict:
    scheme, dims = t.scheme, t.scheme.rating_dims
    a, b = np.array(t.ratings_a, dtype=float), np.array(t.ratings_b, dtype=float)
    res = {}
    if not len(a):
        res[f"{scheme.rating}_rmse"] = NAN
        res.update({f"{d}_{m}": NAN for d in dims for m in ("rmse", "alpha", "correlation")})
    else:
        diff = a - b
        # RMSE over all dimensions together, as the RMSE_VA of DimABSA: sqrt(mean of squared distances).
        res[f"{scheme.rating}_rmse"] = float(np.sqrt(np.mean((diff ** 2).sum(axis=1))))
        for k, d in enumerate(dims):
            res[f"{d}_rmse"] = float(np.sqrt(np.mean(diff[:, k] ** 2)))
            res[f"{d}_alpha"] = co.krippendorff_alpha(list(zip(a[:, k], b[:, k])), level="interval",
                                                      degenerate=degenerate)
            res[f"{d}_correlation"] = _correlation(a[:, k], b[:, k])
    if scheme.rating_range is not None:
        res["continuous_f1"] = _continuous_f1(t, a, b)
    return res


def _correlation(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return NAN
    return float(np.corrcoef(x, y)[0, 1])


def _continuous_f1(t: _PairTally, a: np.ndarray, b: np.ndarray) -> float:
    # Each matched unit counts 1 - d / d_max instead of 1, where d is the Euclidean distance of the two
    # ratings and d_max the largest possible one; with one annotator as gold this is DimABSA's cF1.
    low, high = t.scheme.rating_range
    total = t.detection.a + t.detection.b
    if not total:
        return NAN
    d_max = (high - low) * np.sqrt(len(t.scheme.rating_dims))
    credit = np.clip(1.0 - np.sqrt(((a - b) ** 2).sum(axis=1)) / d_max, 0.0, 1.0).sum() if len(a) else 0.0
    return float(2.0 * credit / total)


def _structured_metrics(t: _PairTally, degenerate: str, detection: float, exact: float, empty: float) -> dict:
    scheme = t.scheme
    res = {"detection_f1": detection, "exact_f1": exact}
    if not scheme.presence:
        ma, mb = t.matched_a, t.matched_b
        res["label_agreement_matched"] = _or_nan(lambda: co.observed_agreement(ma, mb), ma)
        res["label_kappa_matched"] = _or_nan(lambda: co.cohen_kappa(ma, mb, degenerate=degenerate), ma)
        if scheme.level != "nominal":
            res.update(_ordered_label_metrics(t, degenerate))
    if t.span_fields:
        res["lenient_f1"] = t.lenient.f1(empty)
    if len(scheme.fields) > 1:
        res["element_f1"] = {f: t.elements[f].f1(empty) for f in scheme.compared_fields}
    for name, (xa, xb) in t.attributes.items():
        res[f"{name}_agreement"] = _or_nan(lambda: co.observed_agreement(xa, xb), xa)
        res[f"{name}_kappa"] = _or_nan(lambda: co.cohen_kappa(xa, xb, degenerate=degenerate), xa)
    if scheme.symmetric and scheme.directed:
        res["label_agreement_ignoring_direction"] = (
            t.undirected_same / t.undirected_total if t.undirected_total else NAN)
    if scheme.rating is not None:
        res.update(_rating_metrics(t, degenerate))
    return res


def _agreements(per_item: list) -> list[tuple[int, int]]:
    """``(agreeing, compared)`` for the label pairs of each item."""
    return [(sum(x == y for x, y in item), len(item)) for item in per_item]


def _statistic(t: _PairTally, key: str, degenerate: str, field: str | None = None) -> Statistic | None:
    """The bootstrap statistic of one measure, built from the per-item data of the tally."""
    scheme = t.scheme
    order = list(scheme.order) if scheme.order else None
    if key in ("detection_f1", "exact_f1"):
        return f1_statistic(t.detection_items if key == "detection_f1" else t.exact_items, degenerate)
    if key == "lenient_f1":
        return f1_statistic(t.lenient_items, degenerate)
    if key == "element_f1":
        return f1_statistic(t.element_items[field], degenerate)
    if key in ("observed_agreement", "label_agreement_matched"):
        return proportion_statistic(_agreements(t.union_items if key == "observed_agreement" else t.matched_items))
    if key in ("cohen_kappa", "label_kappa_matched"):
        return kappa_statistic(t.kappa_items if key == "cohen_kappa" else t.matched_items, degenerate)
    if key.startswith("weighted_kappa_"):
        return kappa_statistic(t.kappa_items, degenerate, labels=_weighted_scale(scheme, _used(t.kappa_items)),
                               weights=key.rsplit("_", 1)[1])
    if key.startswith("label_weighted_kappa_"):
        items = _scaled_items(t.matched_items, order)
        return kappa_statistic(items, degenerate, labels=_weighted_scale(scheme, _used(items)),
                               weights=key.split("_")[3])
    if key == "krippendorff_alpha":
        return alpha_statistic(t.kappa_items, scheme.level if scheme.single else "nominal", degenerate, order=order)
    return alpha_statistic(_scaled_items(t.matched_items, order), scheme.level, degenerate, order=order)


def _interval_keys(t: _PairTally, res: dict, intervals: str) -> list[str]:
    keys = ["score"] if t.scheme.single else ["score", "detection_f1"]
    if t.scheme.headline == "exact_f1":
        # Kappa on the union of units is not the headline here, but many annotation papers report it.
        keys.append("cohen_kappa")
    if intervals == "all":
        keys += [k for k in INTERVAL_METRICS if k in res and k not in keys]
    return keys


def _interval_of(statistic: Statistic | None, estimate: float, rounds: int, seed: int, confidence: float,
                 method: str) -> tuple[tuple[float, float], int]:
    if statistic is None:
        return interval(np.full(rounds, NAN), confidence)
    jackknife = statistic.jackknife() if method == "bca" else None
    return interval(statistic.samples(rounds, seed), confidence, method=method, estimate=estimate,
                    jackknife=jackknife)


def _interval_metrics(t: _PairTally, res: dict, rounds: int, seed: int, degenerate: str, confidence: float,
                      intervals: str, method: str) -> dict:
    out = {}
    for key in _interval_keys(t, res, intervals):
        if key == "element_f1":
            cis, undefined = {}, {}
            for f, value in res[key].items():
                cis[f], undefined[f] = _interval_of(_statistic(t, key, degenerate, f), value, rounds, seed,
                                                    confidence, method)
            out["element_f1_ci"] = cis
            if any(undefined.values()):
                out["element_f1_ci_undefined"] = {f: n for f, n in undefined.items() if n}
            continue
        measure = t.scheme.headline if key == "score" else key
        ci, undefined = _interval_of(_statistic(t, measure, degenerate), res[key], rounds, seed, confidence, method)
        out[f"{key}_ci"] = ci
        # Resamples in which the statistic is undefined are left out of the interval; say how many.
        if undefined:
            out[f"{key}_ci_undefined"] = undefined
    if confidence != DEFAULT_CONFIDENCE:
        out["ci_level"] = confidence
    if method != "percentile":
        out["ci_method"] = method
    return out


def _tally(pairs: Sequence[tuple[ItemUnits, ItemUnits]], scheme: Scheme, span_modes: dict | None,
           min_overlap: float = 0.0) -> _PairTally:
    tally = _PairTally(scheme, span_modes or {}, min_overlap)
    for ua, ub in pairs:
        tally.add(ua, ub)
    return tally


def score_samples(pairs: Sequence[tuple[ItemUnits, ItemUnits]], scheme: Scheme, *, rounds: int, seed: int,
                  degenerate: str = "nan", span_modes: dict | None = None) -> np.ndarray:
    """
    The headline score (see `Scheme.headline`) on ``rounds`` item resamples.

    Used to compare blocks of items: two blocks resampled independently give the bootstrap
    distribution of the change between them.

    Returns
    -------
    numpy.ndarray
        One value per resample (``nan`` where the score is undefined).
    """
    statistic = _statistic(_tally(pairs, scheme, span_modes), scheme.headline, degenerate)
    return np.full(rounds, NAN) if statistic is None else statistic.samples(rounds, seed)


def pair_statistic(pairs: Sequence[tuple[ItemUnits, ItemUnits]], scheme: Scheme, metric: str, *,
                   degenerate: str = "nan", span_modes: dict | None = None, min_overlap: float = 0.0,
                   field: str | None = None) -> Statistic | None:
    """
    The bootstrap statistic of a pairwise measure, recomputed from the items of one pair.

    Parameters
    ----------
    pairs : list of (ItemUnits, ItemUnits)
        The units of the two annotators on each item both finished.
    scheme : Scheme
        The annotation scheme.
    metric : str
        ``"score"`` (the headline) or one of `INTERVAL_METRICS`.
    degenerate : {"nan", "one"}
        Value of a coefficient that is undefined because one category was used throughout.
    span_modes : dict, optional
        ``{field: "offsets" or "text"}`` for the span fields.
    min_overlap : float
        Minimum overlap for lenient F1, as in `compare`.
    field : str, optional
        The field, for ``"element_f1"``.

    Returns
    -------
    Statistic or None
        None when the pair has no labels for a kappa or alpha.
    """
    tally = _tally(pairs, scheme, span_modes, min_overlap)
    return _statistic(tally, scheme.headline if metric == "score" else metric, degenerate, field)


def _same(label):
    return label


def label_group(scheme: Scheme):
    """The function that groups labels for the agreement on each label: relation types lose their direction."""
    return strip_direction if scheme.symmetric else _same


def label_data(pairs: Sequence[tuple[ItemUnits, ItemUnits]], scheme: Scheme) -> dict:
    """
    Per-item data for the agreement on each label.

    Relation labels are grouped by relation type, without their direction; a tuple still matches only a
    tuple with the same direction.

    Parameters
    ----------
    pairs : list of (ItemUnits, ItemUnits)
        The units of the two annotators on each item both finished.
    scheme : Scheme
        The annotation scheme.

    Returns
    -------
    dict
        ``{label: (counts, flags)}``. ``counts`` holds, for each item, the labeled units both annotators gave
        the label and the numbers each gave it, as ``(both, a, b)``. ``flags`` holds, for each item, the
        pairs of "gave the label" flags over the union of units (and the universe), for schemes where kappa
        has true negatives (one label per item, or a universe); it is None otherwise.
    """
    group = label_group(scheme)
    universe = scheme.universe or frozenset()
    with_kappa = scheme.single or scheme.closed
    per_item = []
    for ua, ub in pairs:
        both = Counter(group(label) for _, label in ua.tuples & ub.tuples)
        in_a, in_b = (Counter(group(label) for _, label in u.tuples) for u in (ua, ub))
        identities = sorted_keys(set(ua.units) | set(ub.units) | universe) if with_kappa else []
        classes = [({group(c) for c in ua.units[i].classes} if i in ua.units else set(),
                    {group(c) for c in ub.units[i].classes} if i in ub.units else set()) for i in identities]
        per_item.append((both, in_a, in_b, classes))
    labels = sorted_values({label for _, in_a, in_b, _ in per_item for label in (*in_a, *in_b)})
    out = {}
    for label in labels:
        counts = [(both[label], in_a[label], in_b[label]) for both, in_a, in_b, _ in per_item]
        flags = [[(label in x, label in y) for x, y in classes] for *_, classes in per_item] if with_kappa else None
        out[label] = (counts, flags)
    return out


def annotation_distance(ua: ItemUnits, ub: ItemUnits, scheme: Scheme, kind: str = "exact", *,
                        span_modes: dict | None = None, min_overlap: float = 0.0) -> float:
    """
    One minus the F1 of two whole annotations, which may belong to different items; 0 when both are empty.

    Parameters
    ----------
    ua, ub : ItemUnits
        The two annotations.
    scheme : Scheme
        The annotation scheme.
    kind : {"detection", "exact", "lenient"}
        Which F1: unit identities, whole labeled tuples, or labeled units whose spans overlap.
    span_modes : dict, optional
        ``{field: "offsets" or "text"}`` for the span fields.
    min_overlap : float
        Minimum overlap for lenient F1, as in `compare`.
    """
    if kind == "lenient" and scheme.span_identity:
        tally = _PairTally(scheme, span_modes or {}, min_overlap)
        tally._add_lenient(ua.units, ub.units)
        shared, total = tally.lenient.tp, tally.lenient.a + tally.lenient.b
    elif kind == "detection":
        shared, total = len(set(ua.units) & set(ub.units)), len(ua.units) + len(ub.units)
    else:
        shared, total = len(ua.tuples & ub.tuples), len(ua.tuples) + len(ub.tuples)
    return 1.0 - 2.0 * shared / total if total else 0.0


def compare(pairs: Sequence[tuple[ItemUnits, ItemUnits]], scheme: Scheme, *, degenerate: str = "nan",
            bootstrap: int = 0, seed: int = DEFAULT_SEED, span_modes: dict | None = None,
            confidence: float = DEFAULT_CONFIDENCE, min_overlap: float = 0.0, intervals: str = "headline",
            ci_method: str = "percentile") -> dict:
    """
    Every pairwise measure for two annotators.

    Parameters
    ----------
    pairs : list of (ItemUnits, ItemUnits)
        The units of the two annotators on each item both finished.
    scheme : Scheme
        The annotation scheme.
    degenerate : {"nan", "one"}
        Value of a coefficient that is undefined because one category was used throughout.
    bootstrap : int
        Number of item resamples for the intervals (0: none).
    seed : int
        Seed of the bootstrap.
    span_modes : dict, optional
        ``{field: "offsets" or "text"}`` for the span fields.
    confidence : float
        Confidence level of the intervals.
    min_overlap : float
        Minimum overlap (intersection over union) for two spans to match leniently; 0 means any
        overlap.
    intervals : {"headline", "all"}
        Which measures get intervals (see `INTERVALS`).
    ci_method : {"percentile", "bca"}
        Interval method.

    Returns
    -------
    dict
        The measures listed in `Agreement.pair`.
    """
    co.validate_degenerate(degenerate)
    tally = _tally(pairs, scheme, span_modes, min_overlap)

    kappa = _or_nan(lambda: co.cohen_kappa(tally.kappa_a, tally.kappa_b, degenerate=degenerate), tally.kappa_a)
    # Nobody marked anything on any shared item: F1 is undefined (or 1 with degenerate='one').
    empty = co.undefined(True, degenerate) if pairs else NAN
    detection, exact = tally.detection.f1(empty), tally.exact.f1(empty)
    # Kappa and the other coefficients on the union of units are reported for every scheme with labels or a
    # universe; for open presence tasks 'not marked' is the only other category and kappa cannot be positive.
    coefficients = _kappa_metrics(tally, degenerate, kappa) if scheme.headline != "detection_f1" else {}
    headline = {"cohen_kappa": kappa, "exact_f1": exact, "detection_f1": detection, **coefficients}[scheme.headline]
    res = {
        "n_items": len(pairs),
        "units_a": tally.detection.a,
        "units_b": tally.detection.b,
        "score_metric": scheme.headline,
        "score": headline,
    }
    res.update(coefficients)
    la, lb = tally.union_a, tally.union_b
    res["observed_agreement"] = _or_nan(lambda: co.observed_agreement(la, lb), la)
    observed_labels = sorted_values(v for v in la + lb if v is not MISSING)
    if not scheme.presence and observed_labels:
        res["macro_f1"] = co.macro_f1(la, lb, observed_labels)
    if not scheme.single:
        res.update(_structured_metrics(tally, degenerate, detection, exact, empty))
    res["item_agreement"] = mean_or_nan(tally.item_equal)
    if bootstrap and len(pairs) >= 2:
        res.update(_interval_metrics(tally, res, bootstrap, seed, degenerate, confidence, intervals, ci_method))
    return res
