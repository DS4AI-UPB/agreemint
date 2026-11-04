from __future__ import annotations

from collections.abc import Hashable, Mapping
from itertools import combinations
from pathlib import Path

import numpy as np

from . import coefficients as co
from . import errors
from .compare import DEFAULT_SEED, MISSING, as_coded, compare, label_of
from .metrics import Metrics, Report, mean_over_pairs, passes
from .schemes import ItemUnits, Scheme, resolve_scheme
from .utils import NAN, check_choice, is_missing, nanmean, sorted_keys, sorted_values

__all__ = ["Agreement", "Metrics", "Report"]

DEFAULT_BOOTSTRAP = 1000
F1_KINDS = ("detection", "exact", "lenient")


class Agreement:
    """
    Inter-annotator agreement for one annotation scheme.

    Parameters
    ----------
    data : ``{annotator: {item: annotation}}``, or an iterable of ``(annotator, item, annotation)``.
        An item's annotation is a label (``am.labels()``) or a list of tuples / dicts / values (every
        other scheme). ``[]`` means "finished, nothing to mark"; ``None`` or a missing item means
        the annotator did not do the item, and it is left out of their comparisons.
    scheme : a `Scheme` (``am.aste()``, ``am.spans()``, ...) or a preset name; default single labels.
    degenerate : "nan" (default) or "one": what a coefficient returns when it is undefined because a
        single category was used throughout. "one" reports 1.0 when the agreement is perfect.
    bootstrap : resamples for the 95% intervals in `pair`, `against` and `report` (0 turns them off).
    seed : seed of the bootstrap, so the same data always give the same interval.

    Examples
    --------
    >>> ag = Agreement({"ann1": {"d1": "pos", "d2": "neg"}, "ann2": {"d1": "pos", "d2": "pos"}})
    >>> round(ag.observed(), 2)
    0.5
    """

    def __init__(self, data, scheme: Scheme | str | None = None, *, degenerate: str = "nan",
                 bootstrap: int = DEFAULT_BOOTSTRAP, seed: int = DEFAULT_SEED):
        co.validate_degenerate(degenerate)
        self.scheme = resolve_scheme(scheme)
        self.degenerate = degenerate
        self.bootstrap = int(bootstrap)
        self.seed = seed
        self._cache: dict = {}
        self._rows: dict[Hashable, dict[Hashable, list[dict]]] = {}
        for annotator, item, annotation in self._triples(data):
            self._add(annotator, item, annotation)
        self.span_modes = self._decide_span_modes()
        self._units: dict[Hashable, dict[Hashable, ItemUnits]] = {
            annotator: {item: self.scheme.units(rows, self.span_modes) for item, rows in items.items()}
            for annotator, items in self._rows.items()}

    @staticmethod
    def _triples(data):
        if not isinstance(data, Mapping):
            yield from data
            return
        for annotator, items in data.items():
            if not isinstance(items, Mapping):
                raise errors.annotations_not_mapping(annotator)
            for item, annotation in items.items():
                yield annotator, item, annotation

    def _add(self, annotator, item, annotation) -> None:
        done = self._rows.setdefault(annotator, {})
        if is_missing(annotation):
            return
        try:
            rows = [self.scheme.normalize(r) for r in self.scheme.rows(annotation)]
        except ValueError as e:
            raise errors.in_annotation(annotator, item, e) from None
        if self.scheme.single and rows[0][self.scheme.label] is None:
            return
        if item in done:
            raise errors.duplicate_item(annotator, item)
        done[item] = rows

    def _decide_span_modes(self) -> dict[str, str]:
        return {f: self._span_mode(f) for f in self.scheme.spans}

    def _span_mode(self, field: str) -> str:
        if self.scheme.span_key != "auto":
            return self.scheme.span_key
        spans = [r[field] for items in self._rows.values() for rows in items.values() for r in rows
                 if r.get(field) is not None]
        if all(s.has_offsets for s in spans):
            return "offsets"
        if all(s.text is not None for s in spans):
            return "text"
        raise errors.mixed_span_modes(field)

    @classmethod
    def from_long(cls, records, scheme=None, *, annotator="annotator", item="item", annotation="annotation", **kw):
        if hasattr(records, "to_dict"):
            records = records.to_dict("records")
        return cls(((r[annotator], r[item], r[annotation]) for r in records), scheme, **kw)

    @classmethod
    def read(cls, source, scheme=None, *, degenerate: str = "nan", bootstrap: int = DEFAULT_BOOTSTRAP,
             seed: int = DEFAULT_SEED, **layout):
        from .io import read
        scheme = resolve_scheme(scheme)
        return cls(read(source, scheme, **layout), scheme, degenerate=degenerate, bootstrap=bootstrap, seed=seed)

    @property
    def annotators(self) -> list:
        return list(self._units)

    @property
    def items(self) -> list:
        return sorted_values(i for items in self._units.values() for i in items)

    def __repr__(self):
        return f"Agreement({self.scheme.name}, {len(self.annotators)} annotators, {len(self.items)} items)"

    def _check_annotators(self, *names) -> None:
        for name in names:
            if name not in self._units:
                raise errors.unknown_annotator(name)

    def _pair_items(self, a, b) -> list:
        self._check_annotators(a, b)
        other = self._units[b]
        return [i for i in self._units[a] if i in other]

    def _pairs(self, a, b, items=None) -> list[tuple[ItemUnits, ItemUnits]]:
        items = self._pair_items(a, b) if items is None else items
        return [(self._units[a][i], self._units[b][i]) for i in items]

    def _annotator_pairs(self, a=None, b=None) -> list[tuple]:
        if (a is None) != (b is None):
            raise errors.one_annotator_given()
        return [(a, b)] if a is not None else list(combinations(self.annotators, 2))

    def _metrics(self, a, b, bootstrap=0, items=None) -> dict:
        key = (a, b, bootstrap)
        if items is None and key in self._cache:
            return self._cache[key]
        res = compare(self._pairs(a, b, items), self.scheme, degenerate=self.degenerate,
                      bootstrap=bootstrap, seed=self.seed, span_modes=self.span_modes)
        if items is None:
            self._cache[key] = res
        return res

    def pair(self, a, b, *, bootstrap: int | None = None) -> Metrics:
        return Metrics(self._metrics(a, b, self._rounds(bootstrap)))

    def pairs(self, *, bootstrap: int = 0) -> dict[tuple, Metrics]:
        return {(a, b): self.pair(a, b, bootstrap=bootstrap) for a, b in combinations(self.annotators, 2)}

    def _rounds(self, bootstrap: int | None) -> int:
        return self.bootstrap if bootstrap is None else bootstrap

    def _scalar(self, key, a=None, b=None, sub=None) -> float:
        pairs = self._annotator_pairs(a, b)
        if not pairs:
            raise errors.too_few_annotators()
        values = []
        for x, y in pairs:
            if not self._pair_items(x, y):
                continue
            metrics = self._metrics(x, y)
            if key not in metrics:
                raise errors.metric_not_applicable(key, self.scheme.name)
            values.append(metrics[key] if sub is None else metrics[key].get(sub, NAN))
        return nanmean(values)

    def score(self, a=None, b=None) -> float:
        return self._scalar("score", a, b)

    def cohen(self, a=None, b=None) -> float:
        return self._scalar("cohen_kappa", a, b)

    kappa = cohen

    def weighted_kappa(self, a=None, b=None, weights: str = "quadratic") -> float:
        return self._scalar(f"weighted_kappa_{weights}", a, b)

    def scott_pi(self, a=None, b=None) -> float:
        return self._scalar("scott_pi", a, b)

    def gwet_ac1(self, a=None, b=None) -> float:
        return self._scalar("gwet_ac1", a, b)

    def observed(self, a=None, b=None) -> float:
        return self._scalar("observed_agreement", a, b)

    def f1(self, a=None, b=None, kind: str = "detection") -> float:
        check_choice("kind", kind, F1_KINDS)
        return self._scalar(f"{kind}_f1", a, b)

    def macro_f1(self, a=None, b=None) -> float:
        return self._scalar("macro_f1", a, b)

    def label_kappa(self, a=None, b=None) -> float:
        return self._scalar("label_kappa_matched", a, b)

    def element_f1(self, a=None, b=None) -> dict[str, float]:
        return {f: self._scalar("element_f1", a, b, sub=f) for f in self.scheme.compared_fields}

    def _finished_by_all(self) -> list:
        return [i for i in self.items if all(i in self._units[a] for a in self.annotators)]

    def _unit_values(self, items) -> list[list]:
        universe = self.scheme.universe or frozenset()
        out = []
        for item in items:
            coders = [self._units[a][item].units for a in self.annotators if item in self._units[a]]
            if len(coders) < 2:
                continue
            for identity in sorted_keys(set().union(*coders) | universe):
                out.append([label_of(c, identity) for c in coders])
        return out

    def alpha(self, level: str | None = None) -> float:
        values = self._unit_values(self.items)
        if not values:
            return NAN
        level = level or (self.scheme.level if self.scheme.single else "nominal")
        if level != "nominal":
            values = [[v for v in u if v is not MISSING] for u in values]
        else:
            values = [as_coded(u) for u in values]
        return co.krippendorff_alpha(values, level=level, order=self.scheme.order, degenerate=self.degenerate)

    def fleiss(self) -> float:
        rows = [as_coded(u) for u in self._unit_values(self._finished_by_all())]
        return co.fleiss_kappa(rows, degenerate=self.degenerate) if rows else NAN

    def against(self, reference, *, block_size: int | None = None, threshold: float | None = None,
                bootstrap: int | None = None) -> dict[Hashable, Metrics]:
        rounds = self._rounds(bootstrap)
        return {name: self._against_one(reference, name, rounds, block_size, threshold)
                for name in self.annotators if name != reference}

    def _against_one(self, reference, name, rounds, block_size, threshold) -> Metrics:
        items = self._pair_items(name, reference)
        metrics = Metrics(self._metrics(reference, name, rounds, items)) if items else Metrics(n_items=0)
        if threshold is not None and items:
            metrics["passes"] = passes(metrics["score"], threshold)
        if block_size:
            metrics["blocks"] = self._blocks(reference, name, items, block_size, threshold)
        return metrics

    def _blocks(self, reference, name, items, block_size, threshold) -> list[Metrics]:
        blocks = []
        for start in range(0, len(items), block_size):
            chunk = items[start:start + block_size]
            block = Metrics(self._metrics(reference, name, 0, chunk))
            block["range"] = (start + 1, start + len(chunk))
            if threshold is not None:
                block["passes"] = passes(block["score"], threshold)
            blocks.append(block)
        return blocks

    def disagreements(self, a, b) -> list[dict]:
        out = []
        for item in self._pair_items(a, b):
            ua, ub = self._units[a][item].units, self._units[b][item].units
            shown = {i: self._show(ua.get(i) or ub[i]) for i in set(ua) | set(ub)}
            both = set(ua) & set(ub)
            differs = sorted(shown[i] for i in both if ua[i].cls != ub[i].cls)
            only_a = sorted(shown[i] for i in set(ua) - both)
            only_b = sorted(shown[i] for i in set(ub) - both)
            if differs or only_a or only_b:
                out.append({"item": item, a: {shown[i]: u.cls for i, u in ua.items()},
                            b: {shown[i]: u.cls for i, u in ub.items()},
                            f"only_{a}": only_a, f"only_{b}": only_b, "label_differs": differs})
        return out

    def confusion(self, a=None, b=None, *, matched: bool = False) -> tuple[np.ndarray, list]:
        universe = self.scheme.universe or frozenset()
        seq_a, seq_b = [], []
        for x, y in self._annotator_pairs(a, b):
            for ux, uy in self._pairs(x, y):
                units_x, units_y = ux.units, uy.units
                identities = (set(units_x) & set(units_y)) if matched else (set(units_x) | set(units_y) | universe)
                for i in sorted_keys(identities):
                    seq_a.append(label_of(units_x, i))
                    seq_b.append(label_of(units_y, i))
        return co.confusion_matrix(seq_a, seq_b, self._label_order(set(seq_a) | set(seq_b)))

    def _label_order(self, used: set) -> list:
        labels = sorted_values(used)
        order = self.scheme.order
        if not (self.scheme.single and order):
            return labels
        return [v for v in order if v in used] + [v for v in labels if v not in order]

    def _show(self, unit) -> str:
        spans = iter(unit.spans)
        parts = []
        for f, v in zip(self.scheme.identity, unit.identity):
            value = next(spans) if f in self.scheme.spans else v
            parts.append("NULL" if value is None else str(value))
        return ", ".join(parts) if parts else "(item)"

    def report(self, *, bootstrap: int | None = None) -> Report:
        rounds = self._rounds(bootstrap)
        pairs = {(a, b): self.pair(a, b, bootstrap=rounds) for a, b in combinations(self.annotators, 2)
                 if self._pair_items(a, b)}
        return Report(self, pairs, Metrics(mean_over_pairs(pairs)), self._dataset_metrics())

    def _dataset_metrics(self) -> Metrics:
        if self.scheme.presence and not self.scheme.closed:
            dataset = Metrics()
        else:
            fleiss = self.fleiss() if len(self.annotators) >= 2 else NAN
            dataset = Metrics(krippendorff_alpha=self.alpha(), fleiss_kappa=fleiss)
        dataset["items_all_annotators"] = len(self._finished_by_all())
        return dataset

    def audit(self, path=None, *, reference=None, block_size: int | None = None, threshold: float | None = None,
              title: str | None = None, colors=None, ramp=None) -> str | Path:
        from .audit import audit_html
        html = audit_html(self, reference=reference, block_size=block_size, threshold=threshold, title=title,
                          colors=colors, ramp=ramp)
        if path is None:
            return html
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")
        return path

    def figures(self, outdir="agreemint_figures", *, format="pdf", reference=None, block_size: int | None = None,
                threshold: float | None = None, colors=None, ramp=None, dpi: int = 300) -> list:
        from .plot import figures
        return figures(self, outdir, format=format, reference=reference, block_size=block_size,
                       threshold=threshold, colors=colors, ramp=ramp, dpi=dpi)
