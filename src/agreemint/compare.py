from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from . import coefficients as co
from .bootstrap import f1_interval, kappa_interval
from .schemes import ItemUnits, Scheme
from .utils import NAN, max_matching, mean_or_nan, sorted_keys, sorted_values

__all__ = ["compare", "MISSING", "NOT_MARKED", "DEFAULT_SEED", "label_of", "as_coded"]

MISSING = None
NOT_MARKED = "\0none"
DEFAULT_SEED = 20261007


def label_of(units: dict, identity):
    return units[identity].cls if identity in units else MISSING


def as_coded(values) -> list:
    return [NOT_MARKED if v is MISSING else v for v in values]


def _joined(values) -> str | None:
    return "|".join(map(str, sorted_values(values))) if values else MISSING


def _or_nan(compute, values):
    return compute() if values else NAN


class _Counts:
    def __init__(self):
        self.tp = self.a = self.b = 0

    def add(self, tp: int, a: int, b: int) -> None:
        self.tp += tp
        self.a += a
        self.b += b

    def f1(self) -> float:
        return co.f1(self.tp, self.a, self.b)


class _PairTally:
    def __init__(self, scheme: Scheme, span_modes: dict):
        self.scheme = scheme
        self.span_modes = span_modes
        self.universe = scheme.universe or frozenset()
        self.span_fields = scheme.span_identity
        self.fixed_positions = [i for i, f in enumerate(scheme.identity) if f not in scheme.spans]
        self.kappa_a, self.kappa_b, self.kappa_items = [], [], []
        self.union_a, self.union_b = [], []
        self.matched_a, self.matched_b = [], []
        self.attributes = {a: ([], []) for a in scheme.attributes}
        self.detection_items, self.item_equal = [], []
        self.detection, self.exact, self.lenient = _Counts(), _Counts(), _Counts()
        self.elements = {f: _Counts() for f in scheme.fields}
        self.undirected_same = self.undirected_total = 0

    def add(self, ua: ItemUnits, ub: ItemUnits) -> None:
        a, b = ua.units, ub.units
        self._add_label_sequences(a, b)
        common = set(a) & set(b)
        self.detection.add(len(common), len(a), len(b))
        self.detection_items.append((len(common), len(a) + len(b)))
        self.exact.add(len(ua.tuples & ub.tuples), len(ua.tuples), len(ub.tuples))
        for identity in sorted_keys(common):
            self._add_matched(a[identity], b[identity])
        self.item_equal.append({i: u.cls for i, u in a.items()} == {i: u.cls for i, u in b.items()})
        self._add_elements(ua, ub)
        if self.span_fields:
            self._add_lenient(a, b)

    def _add_label_sequences(self, a: dict, b: dict) -> None:
        union = set(a) | set(b)
        for identity in sorted_keys(union):
            self.union_a.append(label_of(a, identity))
            self.union_b.append(label_of(b, identity))
        item = [(label_of(a, i), label_of(b, i)) for i in sorted_keys(union | self.universe)]
        for x, y in item:
            self.kappa_a.append(x)
            self.kappa_b.append(y)
        self.kappa_items.append(item)

    def _add_matched(self, unit_a, unit_b) -> None:
        self.matched_a.append(unit_a.cls)
        self.matched_b.append(unit_b.cls)
        for name, (seq_a, seq_b) in self.attributes.items():
            va, vb = unit_a.attributes.get(name), unit_b.attributes.get(name)
            if va or vb:
                seq_a.append(_joined(va))
                seq_b.append(_joined(vb))
        if self.scheme.symmetric:
            self.undirected_total += 1
            self.undirected_same += unit_a.undirected_classes() == unit_b.undirected_classes()

    def _add_elements(self, ua: ItemUnits, ub: ItemUnits) -> None:
        for f, counts in self.elements.items():
            ea, eb = ua.elements.get(f, frozenset()), ub.elements.get(f, frozenset())
            counts.add(len(ea & eb), len(ea), len(eb))

    def _add_lenient(self, a: dict, b: dict) -> None:
        spans_a = [u for u in a.values() if u.has_span]
        spans_b = [u for u in b.values() if u.has_span]
        self.lenient.add(max_matching(spans_a, spans_b, self._overlapping), len(spans_a), len(spans_b))

    def _overlapping(self, u, v) -> bool:
        if u.cls != v.cls or any(u.identity[k] != v.identity[k] for k in self.fixed_positions):
            return False
        for f, p, q in zip(self.span_fields, u.spans, v.spans):
            if (p is None) != (q is None):
                return False
            if p is not None and not p.overlaps(q, self.span_modes.get(f, "text"), self.scheme.case_sensitive):
                return False
        return True


def _kappa_metrics(t: _PairTally, degenerate: str, kappa: float) -> dict:
    scheme, ka, kb = t.scheme, t.kappa_a, t.kappa_b
    res = {
        "cohen_kappa": kappa,
        "scott_pi": _or_nan(lambda: co.scott_pi(ka, kb, degenerate=degenerate), ka),
        "gwet_ac1": _or_nan(lambda: co.gwet_ac1(ka, kb, degenerate=degenerate), ka),
        "krippendorff_alpha": _or_nan(lambda: co.krippendorff_alpha(
            [as_coded(u) for u in zip(ka, kb)], level=scheme.level if scheme.single else "nominal",
            order=scheme.order, degenerate=degenerate), ka),
    }
    if scheme.single and scheme.level == "ordinal":
        order = list(scheme.order) if scheme.order else None
        for w in ("linear", "quadratic"):
            res[f"weighted_kappa_{w}"] = co.cohen_kappa(ka, kb, labels=order, weights=w, degenerate=degenerate)
    return res


def _structured_metrics(t: _PairTally, degenerate: str, detection: float) -> dict:
    scheme = t.scheme
    res = {"detection_f1": detection, "exact_f1": t.exact.f1()}
    if not scheme.presence:
        ma, mb = t.matched_a, t.matched_b
        res["label_agreement_matched"] = _or_nan(lambda: co.observed_agreement(ma, mb), ma)
        res["label_kappa_matched"] = _or_nan(lambda: co.cohen_kappa(ma, mb, degenerate=degenerate), ma)
    if t.span_fields:
        res["lenient_f1"] = t.lenient.f1()
    if len(scheme.fields) > 1:
        res["element_f1"] = {f: t.elements[f].f1() for f in scheme.compared_fields}
    for name, (xa, xb) in t.attributes.items():
        res[f"{name}_agreement"] = _or_nan(lambda: co.observed_agreement(xa, xb), xa)
        res[f"{name}_kappa"] = _or_nan(lambda: co.cohen_kappa(xa, xb, degenerate=degenerate), xa)
    if scheme.symmetric and scheme.directed:
        res["label_agreement_ignoring_direction"] = (
            t.undirected_same / t.undirected_total if t.undirected_total else NAN)
    return res


def _interval_metrics(t: _PairTally, rounds: int, seed: int, degenerate: str) -> dict:
    detection_ci = f1_interval(t.detection_items, rounds, seed, degenerate)
    if t.scheme.headline == "f1":
        res = {"score_ci": detection_ci}
    else:
        res = {"score_ci": kappa_interval(t.kappa_items, rounds, seed, degenerate)}
    if not t.scheme.single:
        res["detection_f1_ci"] = detection_ci
    return res


def compare(pairs: Sequence[tuple[ItemUnits, ItemUnits]], scheme: Scheme, *, degenerate: str = "nan",
            bootstrap: int = 0, seed: int = DEFAULT_SEED, span_modes: dict | None = None) -> dict:
    co.validate_degenerate(degenerate)
    tally = _PairTally(scheme, span_modes or {})
    for ua, ub in pairs:
        tally.add(ua, ub)

    kappa = _or_nan(lambda: co.cohen_kappa(tally.kappa_a, tally.kappa_b, degenerate=degenerate), tally.kappa_a)
    detection = tally.detection.f1()
    if np.isnan(detection) and pairs:
        detection = co.undefined(True, degenerate)
    res = {
        "n_items": len(pairs),
        "units_a": tally.detection.a,
        "units_b": tally.detection.b,
        "score_metric": scheme.headline,
        "score": detection if scheme.headline == "f1" else kappa,
    }
    if scheme.headline == "cohen_kappa":
        res.update(_kappa_metrics(tally, degenerate, kappa))
    la, lb = tally.union_a, tally.union_b
    res["observed_agreement"] = _or_nan(lambda: co.observed_agreement(la, lb), la)
    observed_labels = sorted_values(v for v in la + lb if v is not MISSING)
    if not scheme.presence and observed_labels:
        res["macro_f1"] = co.macro_f1(la, lb, observed_labels)
    if not scheme.single:
        res.update(_structured_metrics(tally, degenerate, detection))
    res["item_agreement"] = mean_or_nan(tally.item_equal)
    if bootstrap and len(pairs) >= 2:
        res.update(_interval_metrics(tally, bootstrap, seed, degenerate))
    return res
