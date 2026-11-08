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
from .matching import LABEL, MatchedUnits
from .schemes import ItemUnits, Scheme
from .spans import Span
from .text import anchor
from .units import direction_of, strip_direction
from .utils import NAN, is_number, mean_or_nan, sorted_keys, sorted_values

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
                    "label_weighted_kappa_quadratic_matched", "label_alpha_matched", "argument_pair_f1",
                    "relation_agreement", "direction_agreement",
                    "value_set_f1", "conditional_agreement", "combination_f1", "mean_absolute_difference")
#: Measures with one value per field, or per combination of fields.
PER_FIELD = ("value_set_f1", "conditional_agreement", "combination_f1")


def label_of(units: dict, identity):
    """The label of a unit in ``units``, or `MISSING` if the annotator did not mark it."""
    return units[identity].cls if identity in units else MISSING


def as_coded(values) -> list:
    """Replace `MISSING` by the explicit category `NOT_MARKED`, for coefficients that need a value."""
    return [NOT_MARKED if v is MISSING else v for v in values]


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
    def __init__(self, scheme: Scheme, span_modes: dict, min_overlap: float = 0.0, lenient: str = "containment",
                 texts: Sequence | None = None):
        self.scheme = scheme
        self.span_modes = span_modes
        self.min_overlap = min_overlap
        self.lenient = lenient
        self.texts = texts
        self._anchors: dict = {}
        self.universe = sorted_keys(scheme.universe or ())
        self.span_fields = scheme.span_identity
        # Positions of the fields in the rows, looked up once for the lenient predicate.
        position = {f: k for k, f in enumerate(scheme.fields)}
        self._label_at = position.get(scheme.label)
        self._fixed_at = [position[f] for f in scheme.identity if f not in scheme.spans]
        self._spans_at = [(position[f], span_modes.get(f, "text")) for f in self.span_fields]
        self._swaps = [(position[x], position[y]) for x, y in zip(*scheme.symmetric)] if scheme.symmetric else []
        self.pairs: list = []
        self.kappa_a, self.kappa_b, self.kappa_items = [], [], []
        self.union_a, self.union_b, self.union_items = [], [], []
        self.detection_items, self.exact_items, self.item_equal = [], [], []
        self.detection, self.exact = _Counts(), _Counts()
        self.elements = {f: _Counts() for f in scheme.value_set_fields}
        self.element_items = {f: [] for f in scheme.value_set_fields}
        self.ratings_a, self.ratings_b = [], []
        self._conditional = None

    # Add one item: label sequences on the union of units, detection and exact counts, the ratings of matched units
    # and the counts of value-set F1. The measures on matched units come from the matched-units core (`finish`).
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
        if self.scheme.rating is not None:
            for identity in sorted_keys(common):
                self._add_matched(a[identity], b[identity])
        self.item_equal.append({i: u.cls for i, u in a.items()} == {i: u.cls for i, u in b.items()})
        self._add_elements(ua, ub)
        self.pairs.append((ua, ub))

    def finish(self) -> _PairTally:
        """Match the units with the matched-units core, once every item is added."""
        scheme = self.scheme
        self.core = MatchedUnits(self.pairs, scheme)
        self.matched_items = self.core.value_pairs(LABEL)
        self.matched_a = [x for item in self.matched_items for x, _ in item]
        self.matched_b = [y for item in self.matched_items for _, y in item]
        self.attributes = {a: self.core.value_pairs(a) for a in scheme.attributes}
        self.lenient_core = (MatchedUnits(self.pairs, scheme, lenient_identity(scheme), mode="lenient",
                                          overlaps=self._overlapping, candidates=self._candidates)
                             if self.span_fields else None)
        return self

    def conditional(self) -> dict:
        """``{field: per-item (agreeing, matched)}``: each field on the units matched on all the other fields."""
        if self._conditional is None:
            fields = self.scheme.conditional_fields
            self._conditional = {f: MatchedUnits(self.pairs, self.scheme, [g for g in fields if g != f])
                                 .agreement_items(f) for f in fields}
        return self._conditional

    def combination(self, name: str) -> MatchedUnits:
        """The units matched on one combination of fields (named by its fields joined with "+")."""
        return MatchedUnits(self.pairs, self.scheme, name.split("+"))

    def relation_types(self) -> list[list[tuple]]:
        """
        The relation types, without their direction, of the argument pairs both annotators linked, item by item; a
        pair given several types gets them joined (``"a|b"``).
        """
        def types(rows):
            found = {strip_direction(r.label) for r in rows}
            return next(iter(found)) if len(found) == 1 else "|".join(sorted(map(str, found)))

        return [[(types(x), types(y)) for x, y in matched] for matched, _, _ in self.core.items]

    def directions(self) -> list[tuple[int, int]]:
        """
        ``(same, compared)`` for each item: of the argument pairs both annotators linked with the same directed
        relation type, how many have their arguments in the same order.
        """
        out = []
        for matched, _, _ in self.core.items:
            same = compared = 0
            for x, y in matched:
                la, lb = {r.label for r in x}, {r.label for r in y}
                if len(la) == len(lb) == 1:
                    la, lb = next(iter(la)), next(iter(lb))
                    if strip_direction(la) == strip_direction(lb) and direction_of(la) and direction_of(lb):
                        compared += 1
                        same += direction_of(la) == direction_of(lb)
            out.append((same, compared))
        return out

    # The units of the first annotator in their order, then those only the second marked, then the rest of a closed
    # scheme's units: the order within an item changes no count, and it does not depend on hashing.
    def _add_label_sequences(self, a: dict, b: dict) -> None:
        union = list(a) + [i for i in b if i not in a]
        self.union_items.append([(label_of(a, i), label_of(b, i)) for i in union])
        for x, y in self.union_items[-1]:
            self.union_a.append(x)
            self.union_b.append(y)
        rest = [i for i in self.universe if i not in a and i not in b]
        item = self.union_items[-1] + [(label_of(a, i), label_of(b, i)) for i in rest]
        for x, y in item:
            self.kappa_a.append(x)
            self.kappa_b.append(y)
        self.kappa_items.append(item)

    def _add_matched(self, unit_a, unit_b) -> None:
        if self.scheme.rating is not None and unit_a.rating is not None and unit_b.rating is not None:
            self.ratings_a.append(unit_a.rating)
            self.ratings_b.append(unit_b.rating)

    def _add_elements(self, ua: ItemUnits, ub: ItemUnits) -> None:
        for f, counts in self.elements.items():
            ea, eb = ua.elements.get(f, frozenset()), ub.elements.get(f, frozenset())
            counts.add(len(ea & eb), len(ea), len(eb))
            self.element_items[f].append((len(ea & eb), len(ea) + len(eb)))

    # Lenient F1 relaxes exact-tuple F1, so it matches the same labeled tuples (one per unit and label) and is never
    # below it; a tuple whose spans are all implicit matches only a tuple with the same identity. The matching is a
    # maximum bipartite one, so that the count does not depend on the order of the units.
    def _overlapping(self, item: int, rows_a, rows_b) -> bool:
        x, y = rows_a[0], rows_b[0]
        label = x.keys[self._label_at] if self._label_at is not None else None
        if label != (y.keys[self._label_at] if self._label_at is not None else None):
            return False
        text = self.texts[item] if self.texts is not None else None
        if self._swaps and not self.scheme.is_directed(label):
            # Without a direction, either order of the arguments matches: the canonical orders of two annotators
            # differ when their boundaries do, so the other order swaps the arguments with what goes with them.
            return (self._same_unit(x.keys, x.spans, y.keys, y.spans, text)
                    or self._same_unit(x.keys, x.spans, self._swapped(y.keys), self._swapped(y.spans), text))
        return self._same_unit(x.keys, x.spans, y.keys, y.spans, text)

    def _same_unit(self, keys_x: tuple, spans_x: tuple, keys_y: tuple, spans_y: tuple, text: str | None) -> bool:
        return (all(keys_x[k] == keys_y[k] for k in self._fixed_at)
                and self._spans_overlap(spans_x, spans_y, text))

    def _swapped(self, values: tuple) -> tuple:
        out = list(values)
        for i, j in self._swaps:
            out[i], out[j] = values[j], values[i]
        return tuple(out)

    def _candidates(self, item: int, units_a: list, units_b: list) -> list[list[int]] | None:
        """
        For each unit of the first annotator, the units of the second whose first span can overlap it, found by
        sorting character ranges; None (every pair) when spans are compared by text or arguments may swap.
        """
        if not self._spans_at or self._spans_at[0][1] != "offsets" or self._swaps:
            return None
        k = self._spans_at[0][0]

        def ranges(units):
            out = []
            for rows in units:
                span = rows[0].spans[k]
                found = [(v.start, v.end) for v in span.variants if v.has_offsets] if span is not None else []
                out.append((min(s for s, _ in found), max(e for _, e in found)) if found else None)
            return out

        return overlapping_ranges(ranges(units_a), ranges(units_b))

    def _anchor(self, text: str, span: Span):
        key = (text, span.text)
        if key not in self._anchors:
            self._anchors[key] = anchor(text, span.text)
        return self._anchors[key]

    def _spans_overlap(self, spans_u: tuple, spans_v: tuple, text: str | None = None) -> bool:
        for k, mode in self._spans_at:
            p, q = spans_u[k], spans_v[k]
            if (p is None) != (q is None):
                return False
            if p is not None and not self._span_overlap(p, q, mode, text):
                return False
        return True

    # Two spans match if any of their variants do (a span and its alternatives).
    def _span_overlap(self, p: Span, q: Span, mode: str, text: str | None) -> bool:
        if not (p.alternatives or q.alternatives):
            return self._variant_overlap(p, q, mode, text)
        return any(self._variant_overlap(x, y, mode, text) for x in p.variants for y in q.variants)

    # Without offsets, a span found exactly once in the item text gets those offsets: two anchored spans match by the
    # offset rule; otherwise one must contain the other (or overlap it, with lenient="overlap").
    def _variant_overlap(self, p: Span, q: Span, mode: str, text: str | None) -> bool:
        if mode == "offsets" and not (p.has_offsets and q.has_offsets):
            return False                              # an alternative without offsets
        if mode == "text" and (p.text is None or q.text is None):
            return False
        if mode == "text" and text is not None:
            at_p, at_q = self._anchor(text, p), self._anchor(text, q)
            if at_p is not None and at_q is not None:
                return Span(None, *at_p).overlaps(Span(None, *at_q), "offsets", min_overlap=self.min_overlap)
        return p.overlaps(q, mode, min_overlap=self.min_overlap, rule=self.lenient,
                          normalize=self.scheme.normalize_text)


def overlapping_ranges(left: list, right: list) -> list[list[int]]:
    """
    For each range of ``left`` (``(start, end)`` or None), the indices of the ``right`` ranges it may match: the ranges
    it overlaps, found by a sweep over the sorted ranges so that long items do not try every pair; any range with an
    empty one (whose matches the span rule decides); and, for None, the other None ranges.
    """
    nones = [j for j, r in enumerate(right) if r is None]
    empties = [j for j, r in enumerate(right) if r is not None and r[0] >= r[1]]
    ranged = [j for j, r in enumerate(right) if r is not None]
    out: list[list[int]] = []
    for r in left:
        out.append(list(nones) if r is None else list(ranged) if r[0] >= r[1] else list(empties))
    events = sorted([(r[0], 0, i, r[1]) for i, r in enumerate(left) if r is not None and r[0] < r[1]]
                    + [(r[0], 1, j, r[1]) for j, r in enumerate(right) if r is not None and r[0] < r[1]])
    active: tuple = ([], [])
    for start, side, index, end in events:
        for group in active:
            group[:] = [(e, n) for e, n in group if e > start]
        if side == 0:
            out[index] += [n for _, n in active[1]]
        else:
            for _, n in active[0]:
                out[n].append(index)
        active[side].append((end, index))
    return [sorted(set(c)) for c in out]


def lenient_identity(scheme: Scheme) -> tuple:
    """The fields lenient F1 matches on: the identity and the label, as exact-tuple F1 compares them."""
    return scheme.identity + ((scheme.label,) if scheme.label is not None else ())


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
    if scheme.single and scheme.level in ("interval", "ratio"):
        # The raw size of the disagreements, in the units of the scale.
        res["mean_absolute_difference"] = _proportion(_absolute_differences(t.kappa_items))
    return res


def _absolute_differences(per_item: list) -> list[tuple[float, int]]:
    """``(sum of |a - b|, pairs)`` for the label pairs of each item."""
    return [(sum(abs(float(x) - float(y)) for x, y in item), len(item)) for item in per_item]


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


def _proportion(per_item: list) -> float:
    compared = sum(n for _, n in per_item)
    return sum(k for k, _ in per_item) / compared if compared else NAN


def _relation_metrics(t: _PairTally, degenerate: str, empty: float) -> dict:
    # Relation agreement given the arguments (Prodigy's advice for relations): the argument pairs both annotators
    # linked, the relation type on those pairs, the direction of directed types, and the pairs only one linked.
    types = [pair for item in t.relation_types() for pair in item]
    ta, tb = [x for x, _ in types], [y for _, y in types]
    res = {"argument_pair_f1": t.core.f1(empty),
           "relation_agreement": _or_nan(lambda: co.observed_agreement(ta, tb), ta),
           "relation_kappa": _or_nan(lambda: co.cohen_kappa(ta, tb, degenerate=degenerate), ta),
           "relation_pairs": len(types)}
    if t.scheme.directed:
        directions = t.directions()
        res["direction_agreement"] = _proportion(directions)
        res["direction_pairs"] = sum(n for _, n in directions)
    res["pairs_only_one"] = t.core.only_a + t.core.only_b
    return res


def has_value_sets(scheme: Scheme) -> bool:
    """Whether value-set F1 tells more than detection F1: several identity fields, or the arguments of relations."""
    return bool(scheme.symmetric) or len(scheme.value_set_fields) > 1


def _structured_metrics(t: _PairTally, degenerate: str, detection: float, exact: float, empty: float) -> dict:
    scheme = t.scheme
    res = {"detection_f1": detection, "exact_f1": exact, "matched_pairs": t.core.matched}
    if not scheme.presence:
        ma, mb = t.matched_a, t.matched_b
        res["label_agreement_matched"] = _or_nan(lambda: co.observed_agreement(ma, mb), ma)
        res["label_kappa_matched"] = _or_nan(lambda: co.cohen_kappa(ma, mb, degenerate=degenerate), ma)
        if scheme.level != "nominal":
            res.update(_ordered_label_metrics(t, degenerate))
    if t.span_fields:
        res["lenient_f1"] = t.lenient_core.f1(empty)
    if has_value_sets(scheme):
        res["value_set_f1"] = {f: t.elements[f].f1(empty) for f in scheme.value_set_fields}
    for name, per_item in t.attributes.items():
        xa, xb = [x for item in per_item for x, _ in item], [y for item in per_item for _, y in item]
        res[f"{name}_agreement"] = _or_nan(lambda: co.observed_agreement(xa, xb), xa)
        res[f"{name}_kappa"] = _or_nan(lambda: co.cohen_kappa(xa, xb, degenerate=degenerate), xa)
        res[f"{name}_pairs"] = len(xa)
    if scheme.symmetric and scheme.label is not None:
        res.update(_relation_metrics(t, degenerate, empty))
    if len(scheme.conditional_fields) > 1:
        conditional = t.conditional()
        res["conditional_agreement"] = {f: _proportion(per_item) for f, per_item in conditional.items()}
        res["conditional_pairs"] = {f: sum(n for _, n in per_item) for f, per_item in conditional.items()}
    if scheme.rating is not None:
        res.update(_rating_metrics(t, degenerate))
    if scheme.combinations:
        names = ["+".join(group) for group in scheme.combinations]
        res["combination_f1"] = {name: t.combination(name).f1(empty) for name in names}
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
        return f1_statistic(t.lenient_core.f1_items(), degenerate)
    if key == "value_set_f1":
        return f1_statistic(t.element_items[field], degenerate)
    if key == "conditional_agreement":
        return proportion_statistic(t.conditional()[field])
    if key == "combination_f1":
        return f1_statistic(t.combination(field).f1_items(), degenerate)
    if key == "direction_agreement":
        return proportion_statistic(t.directions())
    if key == "argument_pair_f1":
        return f1_statistic(t.core.f1_items(), degenerate)
    if key == "relation_agreement":
        return proportion_statistic(_agreements(t.relation_types()))
    if key == "mean_absolute_difference":
        return proportion_statistic(_absolute_differences(t.kappa_items))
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
    if t.scheme.headline == "exact_f1" and "cohen_kappa" in res:
        # Kappa on the union of units is not the headline here, but many annotation papers report it (it is
        # computed except for open presence tasks, whose headline may still be set to exact-tuple F1).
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
        if key in PER_FIELD:
            cis, undefined = {}, {}
            for f, value in res[key].items():
                cis[f], undefined[f] = _interval_of(_statistic(t, key, degenerate, f), value, rounds, seed,
                                                    confidence, method)
            out[f"{key}_ci"] = cis
            if any(undefined.values()):
                out[f"{key}_ci_undefined"] = {f: n for f, n in undefined.items() if n}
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
           min_overlap: float = 0.0, lenient: str = "containment", texts: Sequence | None = None) -> _PairTally:
    tally = _PairTally(scheme, span_modes or {}, min_overlap, lenient, texts)
    for ua, ub in pairs:
        tally.add(ua, ub)
    return tally.finish()


def score_samples(pairs: Sequence[tuple[ItemUnits, ItemUnits]], scheme: Scheme, *, rounds: int, seed: int,
                  degenerate: str = "nan", span_modes: dict | None = None, min_overlap: float = 0.0,
                  lenient: str = "containment", texts: Sequence | None = None) -> np.ndarray:
    """
    The headline score (see `Scheme.headline`) on ``rounds`` item resamples.

    Used to compare blocks of items: two blocks resampled independently give the bootstrap
    distribution of the change between them.

    Returns
    -------
    numpy.ndarray
        One value per resample (``nan`` where the score is undefined).
    """
    statistic = _statistic(_tally(pairs, scheme, span_modes, min_overlap, lenient, texts), scheme.headline, degenerate)
    return np.full(rounds, NAN) if statistic is None else statistic.samples(rounds, seed)


def pair_statistic(pairs: Sequence[tuple[ItemUnits, ItemUnits]], scheme: Scheme, metric: str, *,
                   degenerate: str = "nan", span_modes: dict | None = None, min_overlap: float = 0.0,
                   field: str | None = None, lenient: str = "containment",
                   texts: Sequence | None = None) -> Statistic | None:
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
        The field, for the measures with one value per field (``"value_set_f1"``, ``"conditional_agreement"``).
    lenient, texts
        The lenient rule without offsets and the item texts, as in `compare`.

    Returns
    -------
    Statistic or None
        None when the pair has no labels for a kappa or alpha.
    """
    tally = _tally(pairs, scheme, span_modes, min_overlap, lenient, texts)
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
                        span_modes: dict | None = None, min_overlap: float = 0.0,
                        lenient: str = "containment") -> float:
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
    lenient : {"containment", "overlap"}
        The lenient rule for spans without offsets, as in `compare`; the annotations may belong to different items,
        so spans are not anchored in an item text.
    """
    if kind == "lenient" and scheme.span_identity:
        tally = _tally([(ua, ub)], scheme, span_modes, min_overlap, lenient)
        (shared, total), = tally.lenient_core.f1_items()
    elif kind == "detection":
        shared, total = len(set(ua.units) & set(ub.units)), len(ua.units) + len(ub.units)
    else:
        shared, total = len(ua.tuples & ub.tuples), len(ua.tuples) + len(ub.tuples)
    return 1.0 - 2.0 * shared / total if total else 0.0


def compare(pairs: Sequence[tuple[ItemUnits, ItemUnits]], scheme: Scheme, *, degenerate: str = "nan",
            bootstrap: int = 0, seed: int = DEFAULT_SEED, span_modes: dict | None = None,
            confidence: float = DEFAULT_CONFIDENCE, min_overlap: float = 0.0, intervals: str = "headline",
            ci_method: str = "percentile", lenient: str = "containment", texts: Sequence | None = None) -> dict:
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
    lenient : {"containment", "overlap"}
        Lenient matching of spans without offsets: one contains the other (default), or also overlaps it at its end
        or start.
    texts : sequence of str, optional
        The text of each item, in the order of ``pairs`` (None for an item without one): spans compared by text that
        occur exactly once in it are matched leniently by their offsets there.

    Returns
    -------
    dict
        The measures listed in `Agreement.pair`.
    """
    co.validate_degenerate(degenerate)
    tally = _tally(pairs, scheme, span_modes, min_overlap, lenient, texts)

    kappa = _or_nan(lambda: co.cohen_kappa(tally.kappa_a, tally.kappa_b, degenerate=degenerate), tally.kappa_a)
    # Nobody marked anything on any shared item: F1 is undefined (or 1 with degenerate='one').
    empty = co.undefined(True, degenerate) if pairs else NAN
    detection, exact = tally.detection.f1(empty), tally.exact.f1(empty)
    # Kappa and the other coefficients on the union of units are reported for every scheme with labels or a
    # universe; for open presence tasks 'not marked' is the only other category and kappa cannot be positive.
    coefficients = _kappa_metrics(tally, degenerate, kappa) if scheme.closed or not scheme.presence else {}
    res = {
        "n_items": len(pairs),
        "units_a": tally.detection.a,
        "units_b": tally.detection.b,
        "score_metric": scheme.headline,
        "score": NAN,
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
    res["score"] = res[scheme.headline]
    if bootstrap and len(pairs) >= 2:
        res.update(_interval_metrics(tally, res, bootstrap, seed, degenerate, confidence, intervals, ci_method))
    return res
