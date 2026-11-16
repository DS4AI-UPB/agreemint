"""The `Agreement` class: all agreement measures for one set of annotations and one scheme."""
from __future__ import annotations

import warnings
from collections.abc import Hashable, Mapping
from itertools import combinations
from pathlib import Path

import numpy as np

from . import coefficients as co
from . import errors
from .bootstrap import (CI_METHODS, DEFAULT_CONFIDENCE, Statistic, f1_statistic, interval, item_jackknife,
                        item_samples, kappa_statistic, pair_mean_jackknife, pair_mean_samples)
from .compare import (DEFAULT_SEED, INTERVAL_METRICS, INTERVALS, MISSING, PER_FIELD, annotation_distance, as_coded,
                      compare, label_data, label_group, label_of, pair_statistic, score_samples)
from .metrics import Metrics, Report, mean_over_pairs, passes
from .schemes import ItemUnits, Scheme, resolve_scheme
from .spans import LENIENT_RULES
from .text import anchor
from .utils import NAN, check_choice, is_missing, is_number, nanmean, sort_key, sorted_keys, sorted_values

__all__ = ["Agreement", "Metrics", "Report"]

DEFAULT_BOOTSTRAP = 1000
F1_KINDS = ("detection", "exact", "lenient")
#: Pairs of annotations of different items that `Agreement.distance_alpha` draws to estimate chance distance.
EXPECTED_PAIRS = 20_000
#: How `Agreement.mean_interval` treats the annotators: as fixed, or as a sample that is resampled too.
ANNOTATOR_DESIGNS = ("fixed", "sampled")


def _specific_agreement(per_item: list) -> float:
    """Twice the units both annotators gave a label over the units each gave it."""
    total = sum(n for _, n in per_item)
    return 2.0 * sum(both for both, _ in per_item) / total if total else NAN


def _reads_as_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _resamples(bootstrap) -> int:
    if bootstrap < 0:
        raise errors.too_small("bootstrap", bootstrap, 0)
    return int(bootstrap)


def block_bounds(n: int, size: int) -> list[tuple[int, int]]:
    """
    ``(start, stop)`` of consecutive blocks of ``size`` items out of ``n``.

    A last block shorter than half of ``size`` joins the block before it, so that no block rests on a
    handful of items.

    Examples
    --------
    >>> block_bounds(105, 20)
    [(0, 20), (20, 40), (40, 60), (60, 80), (80, 105)]
    >>> block_bounds(50, 20)
    [(0, 20), (20, 40), (40, 50)]
    """
    bounds = [(start, min(start + size, n)) for start in range(0, n, size)]
    if len(bounds) > 1 and bounds[-1][1] - bounds[-1][0] < size / 2:
        bounds[-2:] = [(bounds[-2][0], n)]
    return bounds


class Agreement:
    """
    Inter-annotator agreement for one annotation scheme.

    Parameters
    ----------
    data : dict or iterable
        ``{annotator: {item: annotation}}``, or an iterable of ``(annotator, item, annotation)`` triples.
        An item's annotation is a label (``am.labels()``) or a list of tuples, dicts or values (every other
        scheme). ``[]`` means "finished, nothing to mark"; ``None`` or a missing item means the annotator
        did not do the item, and it is left out of their comparisons.
    scheme : Scheme or str, optional
        A `Scheme` (``am.aste()``, ``am.spans()``, ...) or a preset name; by default single labels.
    degenerate : {"nan", "one"}
        What a coefficient returns when it is undefined because a single category was used throughout:
        ``nan`` (default), or 1.0 when the agreement is perfect.
    bootstrap : int
        Item resamples for the intervals of `pair`, `against` and `report` (0 turns them off).
    seed : int
        Seed of the bootstrap, so that the same data always give the same interval.
    confidence : float
        Confidence level of the intervals, between 0 and 1 (default 0.95).
    min_overlap : float
        For lenient F1: the smallest overlap, as intersection over union of the two spans, for spans to
        match. 0 (default) accepts any overlap.
    intervals : {"headline", "all"}
        Which pairwise measures get intervals: the headline ones (default; the score, detection F1 and,
        when exact-tuple F1 is the headline, kappa) or every measure the bootstrap can recompute (label
        agreement and label kappa on matched units, lenient and per-field F1, weighted kappa, alpha, ...).
    ci_method : {"percentile", "bca"}
        Percentile intervals (default) or bias-corrected and accelerated intervals (Efron 1987), which
        correct for the bias and skewness of the bootstrap distribution, for example near 0 or 1.
    lenient : {"containment", "overlap"}
        How lenient F1 matches spans compared by text, without offsets: one must contain the other (default), or
        with ``"overlap"`` the end of one may also be the start of the other. Lenient schemes are defined on
        positions (SemEval-2013 Task 9.1; Tsai et al. 2006), and without them an overlap of words may be no overlap
        in the text, so containment is the conservative default; relaxed matching alone can accept non-matches
        (REGen 2025).
    texts : dict, optional
        ``{item: text}``. Lenient matching looks up span text in it, exactly and case-sensitively: when both spans
        occur there exactly once, their offsets there decide, by the offset rule; otherwise containment applies (see
        `anchoring`). By default, the item texts `agreemint.read` found.
    min_shared : float
        Warn when two annotators share fewer than this share of the items of whichever of them annotated fewer
        (default 0.5, half); their agreement then rests on few items, often because item ids differ. 0 turns the
        warning off.

    Examples
    --------
    >>> ag = Agreement({"ann1": {"d1": "pos", "d2": "neg"}, "ann2": {"d1": "pos", "d2": "pos"}})
    >>> round(ag.observed(), 2)
    0.5
    """

    def __init__(self, data, scheme: Scheme | str | None = None, *, degenerate: str = "nan",
                 bootstrap: int = DEFAULT_BOOTSTRAP, seed: int = DEFAULT_SEED,
                 confidence: float = DEFAULT_CONFIDENCE, min_overlap: float = 0.0, intervals: str = "headline",
                 ci_method: str = "percentile", lenient: str = "containment", texts: Mapping | None = None,
                 min_shared: float = 0.5):
        co.validate_degenerate(degenerate)
        if not 0.0 < confidence < 1.0:
            raise errors.out_of_range("confidence", confidence, "(0, 1)")
        if not 0.0 <= min_overlap <= 1.0:
            raise errors.out_of_range("min_overlap", min_overlap, "[0, 1]")
        check_choice("intervals", intervals, INTERVALS)
        check_choice("ci_method", ci_method, CI_METHODS)
        check_choice("lenient", lenient, LENIENT_RULES)
        if not 0.0 <= min_shared <= 1.0:
            raise errors.out_of_range("min_shared", min_shared, "[0, 1]")
        self.scheme = resolve_scheme(scheme)
        self.degenerate = degenerate
        self.bootstrap = _resamples(bootstrap)
        self.seed = seed
        self.confidence = float(confidence)
        self.min_overlap = float(min_overlap)
        self.intervals = intervals
        self.ci_method = ci_method
        self.lenient = lenient
        found = texts if texts is not None else getattr(data, "texts", None)
        self.texts = {item: text for item, text in (found or {}).items() if isinstance(text, str)}
        # How the data were read, when they come from agreemint.read (for the summary and the report).
        self._source = {"layout": getattr(data, "layout", None), "fields": getattr(data, "fields", None) or {},
                        "notes": list(getattr(data, "notes", None) or [])}
        self._cache: dict = {}
        self._rows: dict[Hashable, dict[Hashable, list[dict]]] = {}
        for annotator, item, annotation in self._triples(data):
            self._add(annotator, item, annotation)
        self._check_scale()
        self._hint_numeric_labels()
        self.span_modes = self._decide_span_modes()
        canonical = self._alternative_keys()
        self._units: dict[Hashable, dict[Hashable, ItemUnits]] = {
            annotator: {item: self.scheme.units(rows, self.span_modes, canonical.get(item))
                        for item, rows in items.items()}
            for annotator, items in self._rows.items()}
        self._warn_merged_mentions()
        self._warn_outside_universe()
        self._warn_off_scale()
        self._warn_item_ids()
        self._warn_no_shared_items()
        self._warn_low_overlap(min_shared)

    def _warn_outside_universe(self) -> None:
        universe = self.scheme.universe
        if universe is None:
            return
        outside = {identity for items in self._units.values() for units in items.values()
                   for identity in units.units if identity not in universe}
        if outside:
            shown = ", ".join(sorted(repr(i[0] if len(i) == 1 else i) for i in outside)[:5])
            more = ", ..." if len(outside) > 5 else ""
            warnings.warn(f"{len(outside)} unit(s) are not in the scheme's universe ({shown}{more}); they are "
                          f"compared like the others, but check them for typos or a missing entry in the "
                          f"universe.", UserWarning, stacklevel=3)

    # Without an order, an ordinal, interval or ratio scale is the scale of the labels' numbers.
    def _check_scale(self) -> None:
        scheme = self.scheme
        labels = {r.get(scheme.label) for items in self._rows.values() for rows in items.values() for r in rows
                  if r.get(scheme.label) is not None} if scheme.label is not None else set()
        if scheme.level == "ratio":
            not_positive = {v for v in labels if is_number(v) and v <= 0}
            if not_positive:
                raise errors.ratio_needs_positive(not_positive)
        if scheme.level == "nominal" or scheme.order is not None:
            return
        off = {v for v in labels if not is_number(v)}
        if off:
            raise errors.labels_off_the_scale(scheme.level, off)

    # The headline follows the declared scale, not the look of the labels: numbers without a declared scale stay
    # nominal labels, with a hint to declare one.
    def _hint_numeric_labels(self) -> None:
        scheme = self.scheme
        if not scheme.single or scheme.level != "nominal" or scheme.order is not None:
            return
        labels = {r.get(scheme.label) for items in self._rows.values() for rows in items.values() for r in rows}
        labels.discard(None)
        numbers = {v for v in labels if is_number(v) or (isinstance(v, str) and _reads_as_number(v))}
        if len(labels) >= 3 and numbers == labels:
            warnings.warn(f"the {len(labels)} labels are numbers but the scale is nominal, so every difference counts "
                          f"in full and the headline is Cohen's kappa; if they lie on a scale, declare it with "
                          f"am.labels(level='interval') (or 'ordinal' or 'ratio'), --level on the command line",
                          UserWarning, stacklevel=3)

    def _warn_off_scale(self) -> None:
        scheme = self.scheme
        if scheme.level == "nominal" or scheme.label is None:
            return
        label = scheme.label
        if scheme.order is not None:
            on_scale = set(scheme.order)
            off = {r.get(label) for items in self._rows.values() for rows in items.values() for r in rows
                   if r.get(label) is not None and r.get(label) not in on_scale}
            if off:
                shown = ", ".join(sorted(map(repr, off))[:5]) + (", ..." if len(off) > 5 else "")
                warnings.warn(f"{len(off)} label(s) are not on the ordered scale ({shown}); units with them are left "
                              f"out of weighted kappa and ordinal alpha. Check them for typos or add them to `order`.",
                              UserWarning, stacklevel=3)
        joined = sum(len(unit.classes) > 1 for items in self._units.values() for units in items.values()
                     for unit in units.units.values())
        if joined:
            left_out = ("not on the ordered scale; weighted kappa and ordinal alpha leave them out"
                        if scheme.level == "ordinal" else f"not a number; {scheme.level} alpha leaves them out")
            warnings.warn(f"{joined} unit(s) have two or more labels, a combined label that is {left_out}.",
                          UserWarning, stacklevel=3)

    def _warn_item_ids(self) -> None:
        written: dict = {}
        for name, items in self._units.items():
            for item in items:
                written.setdefault(" ".join(str(item).split()).casefold(), {}).setdefault(item, name)
        clashes = [ids for ids in written.values() if len(set(ids.values())) > 1]
        if clashes:
            shown = " and ".join(f"{item!r} ({name})" for item, name in list(clashes[0].items())[:2])
            warnings.warn(f"{len(clashes)} item id(s) are written differently by different annotators, such as "
                          f"{shown}; they count as different items, so make them identical", UserWarning,
                          stacklevel=3)

    def _warn_no_shared_items(self) -> None:
        names = list(self._units)
        if len(names) < 2 or any(self._pair_items(a, b) for a, b in combinations(names, 2)):
            return
        examples = ", ".join(f"{name}: {next(iter(self._units[name]))!r}" for name in names[:3] if self._units[name])
        warnings.warn(f"no two annotators share an item, so no agreement can be computed; item ids must be equal "
                      f"across annotators (first items: {examples})", UserWarning, stacklevel=3)

    def _warn_low_overlap(self, min_shared: float) -> None:
        low, shared_any = [], False
        for a, b in combinations(self._units, 2):
            shared = len(self._units[a].keys() & self._units[b].keys())
            fewer = min(len(self._units[a]), len(self._units[b]))
            shared_any = shared_any or shared > 0
            if fewer and shared < min_shared * fewer:
                low.append(f"{a} and {b} ({shared} of {fewer})")
        if low and shared_any:
            share = "half" if min_shared == 0.5 else f"{min_shared:.0%}"
            more = f" and {len(low) - 3} more" if len(low) > 3 else ""
            warnings.warn(f"{len(low)} pair(s) of annotators share fewer than {share} of the items of whichever "
                          f"annotated fewer: {', '.join(low[:3])}{more}; their agreement rests on those items only, so "
                          f"check that item ids match (min_shared= sets the share, 0 turns this warning off)",
                          UserWarning, stacklevel=3)

    def _warn_merged_mentions(self) -> None:
        if "text" not in self.span_modes.values():
            return
        merged = sum(len(rows) - len(self._units[a][i].units)
                     for a, items in self._rows.items() for i, rows in items.items())
        if merged:
            warnings.warn(f"{merged} annotation(s) repeat the span text of another annotation in the same item and "
                          f"were merged with it, because spans are compared by text; give character offsets to "
                          f"keep repeated mentions apart.", UserWarning, stacklevel=3)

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
        # A single-label item without a label was not done by this annotator.
        if self.scheme.single and rows[0][self.scheme.label] is None:
            return
        if item in done:
            raise errors.duplicate_item(annotator, item)
        done[item] = rows

    def _variant_key(self, field: str, span):
        try:
            return span.key(self.span_modes[field], normalize=self.scheme.normalize_text)
        except errors.SpanError:
            return None                               # an alternative without what this field is compared by

    # Alternative spans: within an item, the spans that share a key with an alternative of another span get one key,
    # so that two units match if any span of one matches any span of the other. Matching through alternatives is
    # transitive within an item: x ~ y and y ~ z make x ~ z.
    def _alternative_keys(self) -> dict:
        rows_of: dict = {}
        for items in self._rows.values():
            for item, rows in items.items():
                rows_of.setdefault(item, []).extend(rows)
        out = {}
        for item, rows in rows_of.items():
            parent: dict = {}

            def root(node):
                while parent.setdefault(node, node) != node:
                    parent[node] = parent[parent[node]]
                    node = parent[node]
                return node

            for row in rows:
                for f in self.scheme.spans:
                    span = row.get(f)
                    if span is None or not span.alternatives:
                        continue
                    keys = [k for k in (self._variant_key(f, v) for v in span.variants) if k is not None]
                    for key in keys[1:]:
                        parent[root((f, key))] = root((f, keys[0]))
            if parent:
                groups: dict = {}
                for node in parent:
                    groups.setdefault(root(node), []).append(node)
                out[item] = {node: min((k for _, k in group), key=sort_key)
                             for group in groups.values() if len(group) > 1 for node in group}
        return out

    def _decide_span_modes(self) -> dict[str, str]:
        return {f: self._span_mode(f) for f in self.scheme.spans}

    # With span_key='auto', spans are compared by offsets if every span of the field has them, by text if every
    # span has text, and mixing the two is an error, since the two keys never match each other.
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
        """
        Build an `Agreement` from records with one annotation per row.

        Parameters
        ----------
        records : list of dict or pandas.DataFrame
            One record per (annotator, item) pair.
        scheme : Scheme or str, optional
            As in `Agreement`.
        annotator, item, annotation : str
            Keys (or column names) of the annotator, the item and the annotation.
        **kw
            Further arguments of `Agreement` (``degenerate``, ``bootstrap``, ``seed``, ...).

        Returns
        -------
        Agreement

        Examples
        --------
        >>> rows = [{"annotator": "a", "item": 1, "annotation": "x"},
        ...         {"annotator": "b", "item": 1, "annotation": "x"}]
        >>> Agreement.from_long(rows)
        Agreement(labels, 2 annotators, 1 items)
        """
        if hasattr(records, "to_dict"):
            records = records.to_dict("records")
        return cls(((r[annotator], r[item], r[annotation]) for r in records), scheme, **kw)

    @classmethod
    def read(cls, source, scheme=None, *, degenerate: str = "nan", bootstrap: int = DEFAULT_BOOTSTRAP,
             seed: int = DEFAULT_SEED, confidence: float = DEFAULT_CONFIDENCE, min_overlap: float = 0.0,
             intervals: str = "headline", ci_method: str = "percentile", lenient: str = "containment",
             min_shared: float = 0.5, **layout):
        """
        Read annotation files and build an `Agreement` in one step.

        Equivalent to ``Agreement(am.read(source, scheme, **layout), scheme, ...)``; see `agreemint.read`
        for the file layouts and formats.

        Parameters
        ----------
        source : str, path, list, dict or glob pattern
            The file or files to read.
        scheme : Scheme or str, optional
            The annotation scheme.
        degenerate, bootstrap, seed, confidence, min_overlap, intervals, ci_method, lenient, min_shared
            As in `Agreement`.
        **layout
            Layout arguments of `agreemint.read` (``item``, ``annotator``, ``fields``, ``units``,
            ``group``, ``preset``, ...).

        Returns
        -------
        Agreement
        """
        from .io import read
        scheme = resolve_scheme(scheme)
        return cls(read(source, scheme, **layout), scheme, degenerate=degenerate, bootstrap=bootstrap, seed=seed,
                   confidence=confidence, min_overlap=min_overlap, intervals=intervals, ci_method=ci_method,
                   lenient=lenient, min_shared=min_shared)

    @property
    def annotators(self) -> list:
        """Names of the annotators, in the order of the data."""
        return list(self._units)

    @property
    def items(self) -> list:
        """Every item at least one annotator finished, sorted."""
        return sorted_values(i for items in self._units.values() for i in items)

    def __repr__(self):
        return f"Agreement({self.scheme.name}, {len(self.annotators)} annotators, {len(self.items)} items)"

    def _check_annotators(self, *names) -> None:
        for name in names:
            if name not in self._units:
                raise errors.unknown_annotator(name)

    def _items_in_order(self, a, b) -> list:
        """The items both annotators finished, in the order of ``a``'s data (the order of blocks and disagreements)."""
        self._check_annotators(a, b)
        other = self._units[b]
        return [i for i in self._units[a] if i in other]

    # The bootstrap draws items by their position, so items are sorted before any measure is computed: the same data
    # give the same intervals whatever their order, and a pair resamples the items as the mean over pairs does.
    def _pair_items(self, a, b) -> list:
        return sorted_values(self._items_in_order(a, b))

    def _pairs(self, a, b, items=None) -> list[tuple[ItemUnits, ItemUnits]]:
        items = self._pair_items(a, b) if items is None else sorted_values(items)
        return [(self._units[a][i], self._units[b][i]) for i in items]

    def _texts_of(self, a, b, items=None) -> list | None:
        """The item texts in the order of `_pairs`, or None when no text is known."""
        if not self.texts:
            return None
        items = self._pair_items(a, b) if items is None else sorted_values(items)
        return [self.texts.get(i) for i in items]

    @property
    def summary(self):
        """
        The read summary: annotators, items, units per item, the layout and field mapping of the files (when the
        data come from `agreemint.read`) and how units are compared, the parts of the signature that say it
        (matching rule, offsets and anchoring, normalizer). The command line prints it after reading.

        Returns
        -------
        ReadSummary
        """
        from . import signature as sig
        from .summary import ReadSummary
        comparison = {}
        if not self.scheme.single:
            comparison["match"] = "exact"
            if self.span_modes:
                if self.scheme.span_identity:
                    rule = sig._match(self, "lenient_f1").removeprefix("lenient").lstrip(":,")
                    comparison["match"] += f"; lenient F1: {rule or 'any overlap'}"
                comparison["offsets"] = sig._offsets(self, "exact_f1")
                comparison["norm"] = sig._norm(self)
                if self.texts and "text" in self.span_modes.values():
                    found = self.anchoring()
                    comparison["anchored"] = (found["anchored_units"], found["text_units"])
        return ReadSummary.of(self._rows, self.scheme, layout=self._source["layout"], fields=self._source["fields"],
                              notes=self._source["notes"], comparison=comparison)

    def anchoring(self) -> Metrics:
        """
        How many units lenient matching can anchor in the item text: those whose span texts all occur exactly once
        in the text of their item (see ``texts``).

        Returns
        -------
        Metrics
            ``anchored_units`` and ``text_units``, the units with at least one span compared by text in an item whose
            text is known, over all annotators.
        """
        positions = [k for k, f in enumerate(self.scheme.fields) if self.span_modes.get(f) == "text"]
        anchored = total = 0
        for items in self._units.values():
            for item, units in items.items():
                text = self.texts.get(item)
                if text is None or not positions:
                    continue
                for row in units.rows:
                    spans = [row.spans[k] for k in positions if row.spans[k] is not None]
                    if spans:
                        total += 1
                        anchored += all(anchor(text, s.text) is not None for s in spans)
        return Metrics(anchored_units=anchored, text_units=total)

    def _annotator_pairs(self, a=None, b=None) -> list[tuple]:
        if (a is None) != (b is None):
            raise errors.one_annotator_given()
        return [(a, b)] if a is not None else list(combinations(self.annotators, 2))

    # Pairwise results are cached per pair, resamples and settings, so that changing a setting such as min_overlap
    # after a first result computes them again; results on a subset of items (blocks) are not cached.
    def _metrics(self, a, b, bootstrap=0, items=None) -> dict:
        key = (a, b, bootstrap, self.degenerate, self.seed, self.confidence, self.min_overlap, self.intervals,
               self.ci_method, self.lenient)
        if items is None and key in self._cache:
            return self._cache[key]
        res = compare(self._pairs(a, b, items), self.scheme, degenerate=self.degenerate,
                      bootstrap=bootstrap, seed=self.seed, span_modes=self.span_modes,
                      confidence=self.confidence, min_overlap=self.min_overlap, intervals=self.intervals,
                      ci_method=self.ci_method, lenient=self.lenient, texts=self._texts_of(a, b, items))
        if items is None:
            self._cache[key] = res
        return res

    def pair(self, a, b, *, bootstrap: int | None = None) -> Metrics:
        """
        Every pairwise measure for two annotators.

        Both annotators are compared on the items they both finished.

        Parameters
        ----------
        a, b : hashable
            Annotator names.
        bootstrap : int, optional
            Number of item resamples for the intervals; defaults to the value given to `Agreement`.
            0 turns intervals off.

        Returns
        -------
        Metrics
            A dictionary that also allows attribute access. Keys include ``n_items``, ``score`` (the
            headline measure named by ``score_metric``, see `Scheme.headline`), the chance-corrected
            coefficients on the union of units (except for open presence tasks), ``observed_agreement``,
            ``macro_f1`` and ``item_agreement``; for structured schemes also ``detection_f1``,
            ``exact_f1``, ``matched_pairs``, ``label_agreement_matched`` and ``label_kappa_matched`` (the
            label of matched units), ``<attribute>_agreement``, ``<attribute>_kappa`` and ``<attribute>_pairs``,
            ``lenient_f1`` (span schemes), ``value_set_f1`` (one F1 per identity field, see `value_set_f1`),
            ``conditional_agreement`` and ``conditional_pairs`` (one value per field, see
            `conditional_agreement`) and, for directed relations, ``direction_agreement`` and
            ``direction_pairs``. With bootstrap, ``score_ci`` and
            ``detection_f1_ci`` hold intervals (and ``cohen_kappa_ci`` when the headline is exact-tuple
            F1; with ``intervals="all"``, every measure the bootstrap can recompute has its ``*_ci``),
            ``*_ci_undefined`` the number of resamples left out because the statistic was undefined,
            ``ci_level`` the confidence level when it is not 0.95 and ``ci_method`` the method when it is
            not the percentile interval.

        Examples
        --------
        >>> ag = Agreement({"a": {1: "x", 2: "y", 3: "x"}, "b": {1: "x", 2: "x", 3: "x"}})
        >>> m = ag.pair("a", "b", bootstrap=0)
        >>> m.n_items, round(m.observed_agreement, 3)
        (3, 0.667)
        """
        return Metrics(self._metrics(a, b, self._rounds(bootstrap)))

    def pairs(self, *, bootstrap: int = 0) -> dict[tuple, Metrics]:
        """
        `pair` for every pair of annotators.

        Parameters
        ----------
        bootstrap : int
            Resamples for the intervals (default 0, no intervals).

        Returns
        -------
        dict
            ``{(a, b): Metrics}``.
        """
        return {(a, b): self.pair(a, b, bootstrap=bootstrap) for a, b in combinations(self.annotators, 2)}

    def _rounds(self, bootstrap: int | None) -> int:
        return self.bootstrap if bootstrap is None else _resamples(bootstrap)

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
        """
        The headline score (`Scheme.headline`): by convention Cohen's kappa for single-label schemes and schemes
        with a universe (quadratic weighted kappa for ordinal labels, Krippendorff's alpha for labels on an interval
        or ratio scale); otherwise exact-tuple F1, or detection F1 for presence schemes. ``headline=`` on the scheme
        sets another.

        Parameters
        ----------
        a, b : hashable, optional
            Two annotators, or neither for the mean over all pairs that share items. Pairs on which
            the score is undefined are left out of the mean.

        Returns
        -------
        float
        """
        return self._scalar("score", a, b)

    def cohen(self, a=None, b=None) -> float:
        """
        Cohen's kappa on the union of units (with "not marked" as a category), or on the labels for
        single-label schemes. Also available as `kappa`.

        Parameters
        ----------
        a, b : hashable, optional
            Two annotators, or neither for the mean over pairs (Light's kappa).

        Returns
        -------
        float

        Examples
        --------
        >>> ag = Agreement({"a": {1: "x", 2: "y", 3: "x", 4: "y"}, "b": {1: "x", 2: "y", 3: "y", 4: "y"}})
        >>> ag.cohen()
        0.5
        """
        return self._scalar("cohen_kappa", a, b)

    kappa = cohen

    def weighted_kappa(self, a=None, b=None, weights: str = "quadratic") -> float:
        """
        Weighted Cohen's kappa for ordinal labels (``am.labels(order=...)``).

        Parameters
        ----------
        a, b : hashable, optional
            Two annotators, or neither for the mean over pairs.
        weights : {"quadratic", "linear"}
            Disagreement weights.

        Returns
        -------
        float
        """
        return self._scalar(f"weighted_kappa_{weights}", a, b)

    def scott_pi(self, a=None, b=None) -> float:
        """Scott's pi; arguments as in `cohen`."""
        return self._scalar("scott_pi", a, b)

    def gwet_ac1(self, a=None, b=None) -> float:
        """
        Gwet's AC1; arguments as in `cohen`.

        Its chance agreement counts the categories of the scheme's scale (``categories``, or the values of
        ``order``) when it has one, with any other label that occurs, such as 'not marked'; otherwise it counts
        the labels that occur in the data.
        """
        return self._scalar("gwet_ac1", a, b)

    def observed(self, a=None, b=None) -> float:
        """Observed proportion of agreement on the union of units; arguments as in `cohen`."""
        return self._scalar("observed_agreement", a, b)

    def f1(self, a=None, b=None, kind: str = "detection") -> float:
        """
        Pairwise F1 between the units of two annotators.

        Parameters
        ----------
        a, b : hashable, optional
            Two annotators, or neither for the mean over pairs.
        kind : {"detection", "exact", "lenient"}
            ``"detection"`` compares unit identities (did both mark the same units?), ``"exact"`` whole
            labeled tuples, and ``"lenient"`` labeled units whose spans overlap, paired by a maximum
            bipartite matching (see the ``min_overlap`` argument of `Agreement`).

        Returns
        -------
        float
        """
        check_choice("kind", kind, F1_KINDS)
        return self._scalar(f"{kind}_f1", a, b)

    def macro_f1(self, a=None, b=None) -> float:
        """F1 averaged over labels, on the union of units; arguments as in `cohen`."""
        return self._scalar("macro_f1", a, b)

    def label_kappa(self, a=None, b=None) -> float:
        """
        Cohen's kappa on the labels of the units both annotators marked (labeling agreement only).

        Arguments as in `cohen`. Not defined for presence schemes.
        """
        return self._scalar("label_kappa_matched", a, b)

    def value_set_f1(self, a=None, b=None) -> dict[str, float]:
        """
        Value-set F1 of each identity field: the distinct values each annotator used for the field in an item are
        compared as sets.

        Only identity fields get it. The label and the attributes are compared on matched units instead
        (``label_agreement_matched``, ``<attribute>_agreement``): as sets, two annotators who give two units
        opposite polarities would agree completely. Relation arguments are compared after orientation (see
        `Scheme`): a directed type keeps the order written, so head and tail are those of the annotator, and when no
        type has a direction the two arguments are one field, ``argument``.

        Parameters
        ----------
        a, b : hashable, optional
            Two annotators, or neither for the mean over pairs.

        Returns
        -------
        dict
            ``{field: F1}``.
        """
        return {f: self._scalar("value_set_f1", a, b, sub=f) for f in self.scheme.value_set_fields}

    def combination_f1(self, a=None, b=None) -> dict[str, float]:
        """
        Tuple F1 with each of the scheme's combinations of fields as the identity (``combinations`` of `Scheme`),
        such as the F1 of (category, polarity) pairs in TASD: units are matched on those fields alone, the rows that
        share them in an item forming one unit.

        Parameters
        ----------
        a, b : hashable, optional
            Two annotators, or neither for the mean over pairs.

        Returns
        -------
        dict
            ``{"category+polarity": F1, ...}``.
        """
        return {name: self._scalar("combination_f1", a, b, sub=name)
                for name in ("+".join(group) for group in self.scheme.combinations)}

    def conditional_agreement(self, a=None, b=None) -> dict[str, Metrics]:
        """
        Agreement on each field among the units matched on all the other fields.

        For a field f, units are matched on every other field of the tuple, and the share of matched pairs that
        also agree on f is its conditional agreement: tuple F1 divided by the tuple F1 that leaves f out, when no
        annotator repeats a tuple. The field with the lowest value is the one annotators disagree on most once
        everything else agrees.

        Parameters
        ----------
        a, b : hashable, optional
            Two annotators, or neither for the mean over pairs.

        Returns
        -------
        dict
            ``{field: Metrics}`` with ``conditional_agreement`` and ``pairs``, the number of matched pairs behind it
            (the mean over pairs, without two annotators).
        """
        key = "conditional_agreement"
        return {f: Metrics(conditional_agreement=self._scalar(key, a, b, sub=f),
                           pairs=self._scalar("conditional_pairs", a, b, sub=f))
                for f in self.scheme.conditional_fields}

    def _finished_by_all(self) -> list:
        return [i for i in self.items if all(i in self._units[a] for a in self.annotators)]

    # Units of analysis for the coefficients over all annotators: one row per (item, unit) in the union of the
    # units marked (and of the universe), with one value per annotator who finished the item.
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

    def _alpha_of(self, values: list[list], level: str) -> float:
        if not values:
            return NAN
        order = self.scheme.order
        if level != "nominal":
            # "Not marked" is a category only on the nominal scale; elsewhere it is a missing value.
            values = [[v for v in u if v is not MISSING] for u in values]
            if level == "ordinal" and order is not None:
                # Ordinal alpha needs every label on the scale; a label off it (such as "a|b") is a missing value.
                on_scale = set(order)
                values = [[v for v in u if v in on_scale] for u in values]
            elif level == self.scheme.level:
                # Without an order the scale is the labels' numbers, and a combined label such as "3|4" is none of them.
                values = [[v for v in u if is_number(v)] for u in values]
        else:
            values = [as_coded(u) for u in values]
        return co.krippendorff_alpha(values, level=level, order=self.scheme.order, degenerate=self.degenerate)

    def _alpha_level(self, level: str | None) -> str:
        return level or (self.scheme.level if self.scheme.single else "nominal")

    def alpha(self, level: str | None = None) -> float:
        """
        Krippendorff's alpha over all annotators.

        Each (item, unit) in the union of the units any annotator marked is a unit of analysis; annotators
        who finished the item but did not mark the unit contribute "not marked", and annotators who did
        not finish the item are missing. Items finished by fewer than two annotators are skipped.

        Without a universe, a unit that some annotators marked and others did not gives pairs of "not
        marked" values, and there are more of them the more annotators there are, so on open sets alpha
        rises with the number of annotators; compare it only between rounds with the same number. With
        a universe, "not marked" is a true negative.

        Parameters
        ----------
        level : {"nominal", "ordinal", "interval", "ratio"}, optional
            Level of measurement; defaults to the scheme's level (nominal for structured schemes).

        Returns
        -------
        float

        See Also
        --------
        alpha_interval : the same coefficient with a bootstrap interval.
        """
        return self._alpha_of(self._unit_values(self.items), self._alpha_level(level))

    def _fleiss_of(self, values: list[list]) -> float:
        rows = [as_coded(u) for u in values]
        return co.fleiss_kappa(rows, degenerate=self.degenerate) if rows else NAN

    def fleiss(self) -> float:
        """
        Fleiss' kappa over the items every annotator finished.

        Returns
        -------
        float
            ``nan`` if no item was finished by all annotators.

        See Also
        --------
        fleiss_interval : the same coefficient with a bootstrap interval.
        """
        return self._fleiss_of(self._unit_values(self._finished_by_all()))

    def _overall_interval(self, name: str, items: list, statistic, bootstrap: int | None) -> Metrics:
        # One list of units of analysis per item, so that the bootstrap resamples whole items.
        per_item = [self._unit_values([item]) for item in items]
        per_item = [units for units in per_item if units]
        metrics = Metrics({name: statistic([u for units in per_item for u in units])})
        rounds = self._rounds(bootstrap)
        if rounds and len(per_item) >= 2:
            samples = item_samples(per_item, statistic, rounds, self.seed)
            jackknife = item_jackknife(per_item, statistic) if self.ci_method == "bca" else None
            metrics[f"{name}_ci"], undefined = interval(samples, self.confidence, method=self.ci_method,
                                                        estimate=metrics[name], jackknife=jackknife)
            if undefined:
                metrics[f"{name}_ci_undefined"] = undefined
            self._describe_intervals(metrics)
        return metrics

    def _describe_intervals(self, metrics: Metrics) -> None:
        if self.confidence != DEFAULT_CONFIDENCE:
            metrics["ci_level"] = self.confidence
        if self.ci_method != "percentile":
            metrics["ci_method"] = self.ci_method

    def alpha_interval(self, level: str | None = None, *, bootstrap: int | None = None) -> Metrics:
        """
        Krippendorff's alpha over all annotators with a bootstrap interval (see ``ci_method`` in `Agreement`).

        Items are resampled with replacement, keeping all units of an item together.

        Parameters
        ----------
        level : str, optional
            Level of measurement, as in `alpha`.
        bootstrap : int, optional
            Number of resamples; defaults to the value given to `Agreement`. 0 gives the value only.

        Returns
        -------
        Metrics
            ``krippendorff_alpha``, ``krippendorff_alpha_ci`` and, if any resample was undefined,
            ``krippendorff_alpha_ci_undefined``.
        """
        level = self._alpha_level(level)
        return self._overall_interval("krippendorff_alpha", self.items, lambda v: self._alpha_of(v, level),
                                      bootstrap)

    def rating_alpha(self, dim: str | None = None, *, level: str = "interval"):
        """
        Krippendorff's alpha of the ratings over all annotators, for schemes with a ``rating`` field.

        Each unit marked by at least two annotators is a unit of analysis; its values are the ratings of the
        annotators who marked it (the mean, if one annotator rated it twice).

        Parameters
        ----------
        dim : str, optional
            One rating dimension (for example ``"valence"``); by default all of them.
        level : {"interval", "ratio", "ordinal"}
            Level of measurement of the rating.

        Returns
        -------
        float or dict
            Alpha of ``dim``, or ``{dimension: alpha}`` when no dimension is given.
        """
        scheme = self.scheme
        if scheme.rating is None:
            raise errors.metric_not_applicable("rating_alpha", scheme.name)
        dims = scheme.rating_dims if dim is None else (dim,)
        for d in dims:
            check_choice("dim", d, scheme.rating_dims)
        out = {}
        for d in dims:
            k = scheme.rating_dims.index(d)
            units = []
            for item in self.items:
                coders = [self._units[a][item].units for a in self.annotators if item in self._units[a]]
                if len(coders) < 2:
                    continue
                for identity in sorted_keys(set().union(*coders)):
                    units.append([c[identity].rating[k] if identity in c and c[identity].rating is not None
                                  else None for c in coders])
            out[d] = co.krippendorff_alpha(units, level=level, degenerate=self.degenerate)
        return out[dim] if dim is not None else out

    def fleiss_interval(self, *, bootstrap: int | None = None) -> Metrics:
        """
        Fleiss' kappa over the items every annotator finished, with a bootstrap interval (see ``ci_method``).

        Parameters
        ----------
        bootstrap : int, optional
            Number of item resamples; defaults to the value given to `Agreement`.

        Returns
        -------
        Metrics
            ``fleiss_kappa`` and ``fleiss_kappa_ci`` (plus ``fleiss_kappa_ci_undefined`` if needed).
        """
        return self._overall_interval("fleiss_kappa", self._finished_by_all(), self._fleiss_of, bootstrap)

    def distance_alpha(self, distance: str = "exact", *, expected_pairs: int = EXPECTED_PAIRS,
                       bootstrap: int | None = None) -> Metrics:
        """
        Krippendorff's alpha with a distance between whole annotations (Braylan, Alonso and Lease 2022).

        The distance between two annotations is one minus their F1, so annotations that share most of their
        units are close rather than simply different: alpha gives partial credit. Alpha is ``1 - D_o / D_e``,
        where ``D_o`` is the mean distance between the annotations of the same item, over every pair of
        annotators who finished it, and ``D_e``, the distance expected by chance, is the mean distance between
        annotations of different items. Two empty annotations are at distance 0.

        Parameters
        ----------
        distance : {"exact", "lenient", "detection"}
            One minus exact-tuple F1 (default), lenient F1 or detection F1.
        expected_pairs : int
            Pairs of annotations of different items drawn, with a fixed seed, to estimate ``D_e``; all of them
            are used when there are fewer.
        bootstrap : int, optional
            Item resamples for the interval; defaults to the value given to `Agreement`.

        Returns
        -------
        Metrics
            ``distance_alpha``, ``observed_distance`` (``D_o``), ``expected_distance`` (``D_e``), ``n_items``
            and, with bootstrap, ``distance_alpha_ci``.
        """
        check_choice("distance", distance, F1_KINDS)
        if expected_pairs < 1:
            raise errors.too_small("expected_pairs", expected_pairs, 1)
        items = [i for i in self.items if sum(i in self._units[a] for a in self.annotators) >= 2]
        annotations = [[self._units[a][i] for a in self.annotators if i in self._units[a]] for i in items]

        def measure(x, y):
            return annotation_distance(x, y, self.scheme, distance, span_modes=self.span_modes,
                                       min_overlap=self.min_overlap, lenient=self.lenient)

        within = [[measure(x, y) for x, y in combinations(units, 2)] for units in annotations]
        within_sum, within_n = np.array([sum(d) for d in within]), np.array([float(len(d)) for d in within])
        first, second = self._between_items(annotations, expected_pairs)
        between = np.array([measure(annotations[i][x], annotations[j][y]) for (i, x), (j, y) in zip(first, second)])
        first_item = np.array([i for i, _ in first], dtype=int)
        second_item = np.array([j for j, _ in second], dtype=int)

        def compute(counts):
            weights = counts[:, first_item] * counts[:, second_item]
            with np.errstate(divide="ignore", invalid="ignore"):
                observed = (counts @ within_sum) / (counts @ within_n)
                expected = (weights @ between) / weights.sum(axis=1)
                alpha = 1.0 - observed / expected
            fill = np.where(observed == 0, 1.0, np.nan) if self.degenerate == "one" else np.nan
            return np.where(expected > 0, alpha, fill)

        statistic = Statistic(len(items), compute)
        observed = float(within_sum.sum() / within_n.sum()) if within_n.sum() else NAN
        expected = float(between.mean()) if len(between) else NAN
        metrics = Metrics(distance_alpha=float(statistic.values(np.ones((1, len(items))))[0]) if items else NAN,
                          observed_distance=observed, expected_distance=expected, n_items=len(items))
        rounds = self._rounds(bootstrap)
        if rounds and len(items) >= 2 and len(between):
            self._add_interval(metrics, "distance_alpha", statistic, rounds)
            self._describe_intervals(metrics)
        return metrics

    def _between_items(self, annotations: list, wanted: int) -> tuple[list, list]:
        """Pairs of annotations of different items: all of them, or ``wanted`` drawn with a fixed seed."""
        flat = [(i, k) for i, units in enumerate(annotations) for k in range(len(units))]
        total = (len(flat) ** 2 - sum(len(units) ** 2 for units in annotations)) // 2
        if total <= wanted:
            pairs = [(x, y) for n, x in enumerate(flat) for y in flat[n + 1:] if x[0] != y[0]]
        else:
            rng = np.random.default_rng([self.seed, 2])
            pairs = []
            while len(pairs) < wanted:
                drawn = rng.integers(0, len(flat), size=(2 * (wanted - len(pairs)), 2))
                pairs += [(flat[a], flat[b]) for a, b in drawn if flat[a][0] != flat[b][0]]
            pairs = pairs[:wanted]
        return [x for x, _ in pairs], [y for _, y in pairs]

    def mean_interval(self, metric: str = "score", *, bootstrap: int | None = None,
                      annotators: str = "fixed") -> Metrics:
        """
        The mean of a pairwise measure over all pairs of annotators, with a bootstrap interval.

        Each resample draws the items once and applies the same draw to every pair, so pairs that share
        items are resampled together and the dependence between them is kept. Pairs on which the measure is
        undefined are left out of the mean, in the estimate and in each resample. The mean is the one
        `report` gives; when the annotators of an item are interchangeable (crowd workers, for instance), it
        is the quantity of interest rather than the score of any one pair.

        Parameters
        ----------
        metric : str
            The pairwise measure: ``"score"`` (the headline, see `Scheme.headline`) or any measure the
            bootstrap can recompute: ``"detection_f1"``, ``"exact_f1"``, ``"lenient_f1"``, ``"value_set_f1"`` and
            ``"conditional_agreement"`` (one value per field), ``"cohen_kappa"`` (kappa on the union of units, or on
            the labels for
            single-label schemes), ``"weighted_kappa_quadratic"``, ``"label_agreement_matched"``,
            ``"label_kappa_matched"``, ... (see `agreemint.compare.INTERVAL_METRICS`).
        bootstrap : int, optional
            Number of resamples; defaults to the value given to `Agreement`. 0 gives the mean only.
        annotators : {"fixed", "sampled"}
            ``"fixed"`` (default) resamples the items only, so the interval is about these annotators.
            ``"sampled"`` also resamples the annotators, as a sample from the people who could have
            annotated, so the interval includes the variation between annotators; each resample then draws
            the annotators with replacement and leaves out pairs of an annotator with itself. This needs three
            annotators or more: with two, a resample that draws one annotator twice is undefined. Only with
            percentile intervals.

        Returns
        -------
        Metrics
            ``<metric>`` (the mean over pairs), ``<metric>_ci``, ``<metric>_ci_undefined`` if any resample
            was undefined, ``n_pairs``, ``score_metric`` when the metric is the headline, and
            ``ci_annotators`` when the annotators were resampled. For a measure with one value per field (or per
            combination of fields), the mean and the interval are dicts with one entry per field.

        Examples
        --------
        >>> ag = Agreement({"a": {1: "x", 2: "y", 3: "x", 4: "y", 5: "x"},
        ...                 "b": {1: "x", 2: "y", 3: "y", 4: "y", 5: "x"},
        ...                 "c": {1: "x", 2: "x", 3: "x", 4: "y", 5: "x"}})
        >>> m = ag.mean_interval(bootstrap=200)
        >>> m.score_metric, round(m.score, 3), m.n_pairs
        ('cohen_kappa', 0.482, 3)
        >>> m.score_ci[0] <= m.score <= m.score_ci[1]
        True
        """
        check_choice("metric", metric, ("score",) + INTERVAL_METRICS)
        check_choice("annotators", annotators, ANNOTATOR_DESIGNS)
        if annotators == "sampled" and self.ci_method == "bca":
            raise errors.bca_with_sampled_annotators()
        if annotators == "sampled" and len(self.annotators) < 3:
            raise errors.too_few_to_sample()
        key = self.scheme.headline if metric == "score" else metric
        pairs = self._shared_pairs()
        if key not in self._metrics(*pairs[0]):
            raise errors.metric_not_applicable(metric, self.scheme.name)
        per_field = metric in PER_FIELD
        fields = list(self._metrics(*pairs[0])[key]) if per_field else [None]
        means = {f: self._scalar(key, sub=f) for f in fields}
        metrics = Metrics({metric: means if per_field else means[None]})
        if metric == "score":
            metrics["score_metric"] = key
        metrics["n_pairs"] = len(pairs)
        # Only items finished by at least two annotators enter any pair, so only they are resampled.
        items = [i for i in self.items if sum(i in self._units[a] for a in self.annotators) >= 2]
        rounds = self._rounds(bootstrap)
        if rounds and len(items) >= 2:
            index = {name: k for k, name in enumerate(self.annotators)}
            design = (len(index), [(index[a], index[b]) for a, b in pairs]) if annotators == "sampled" else None
            cis, undefined = {}, {}
            for f in fields:
                parts = self._mean_parts(pairs, items, key, f)
                samples = pair_mean_samples(parts, len(items), rounds, self.seed, annotators=design)
                jackknife = pair_mean_jackknife(parts, len(items)) if self.ci_method == "bca" else None
                cis[f], undefined[f] = interval(samples, self.confidence, method=self.ci_method, estimate=means[f],
                                                jackknife=jackknife)
            if per_field:
                metrics[f"{metric}_ci"] = cis
                if any(undefined.values()):
                    metrics[f"{metric}_ci_undefined"] = {f: n for f, n in undefined.items() if n}
            else:
                metrics[f"{metric}_ci"] = cis[None]
                if undefined[None]:
                    metrics[f"{metric}_ci_undefined"] = undefined[None]
            self._describe_intervals(metrics)
            if annotators == "sampled":
                metrics["ci_annotators"] = annotators
        return metrics

    def _shared_pairs(self) -> list[tuple]:
        """The pairs of annotators that share items; an error when there are none."""
        pairs = [(a, b) for a, b in combinations(self.annotators, 2) if self._pair_items(a, b)]
        if not pairs:
            raise errors.no_shared_items() if len(self.annotators) >= 2 else errors.too_few_annotators()
        return pairs

    def _mean_parts(self, pairs: list, items: list, key: str, field: str | None) -> list:
        position = {item: k for k, item in enumerate(items)}
        parts = []
        for a, b in pairs:
            shared = self._pair_items(a, b)
            statistic = pair_statistic(self._pairs(a, b, shared), self.scheme, key, degenerate=self.degenerate,
                                       span_modes=self.span_modes, min_overlap=self.min_overlap, field=field,
                                       lenient=self.lenient, texts=self._texts_of(a, b, shared))
            parts.append((statistic, [position[i] for i in shared]))
        return parts

    def against(self, reference, *, block_size: int | None = None, threshold: float | None = None,
                bootstrap: int | None = None) -> dict[Hashable, Metrics]:
        """
        Compare every annotator with a reference annotator, such as a lead annotator or a gold standard.

        Parameters
        ----------
        reference : hashable
            Name of the reference annotator.
        block_size : int, optional
            Also score consecutive blocks of this many shared items, which shows learning and drift over
            the round. Blocks follow the order of the annotator's items in the data, so the data should
            list each annotator's items in the order they were annotated. A last block shorter than half
            of ``block_size`` joins the block before it.
        threshold : float, optional
            Pass mark for the headline score; adds ``passes`` to the results (and to each block).
        bootstrap : int, optional
            Resamples for the interval of the overall score.

        Returns
        -------
        dict
            ``{annotator: Metrics}``, with ``blocks`` (a list of `Metrics` with their item ``range``) when
            ``block_size`` is given. With two blocks or more, ``block_change`` is the score of the last block
            minus that of the first and, with bootstrap, ``block_change_ci`` its percentile interval (each of
            the two blocks resampled on its own; ``block_change_ci_method`` says so when the other intervals are
            BCa).
        """
        if block_size is not None and block_size < 1:
            raise errors.too_small("block_size", block_size, 1)
        rounds = self._rounds(bootstrap)
        return {name: self._against_one(reference, name, rounds, block_size, threshold)
                for name in self.annotators if name != reference}

    def _against_one(self, reference, name, rounds, block_size, threshold) -> Metrics:
        items = self._items_in_order(name, reference)
        metrics = Metrics(self._metrics(reference, name, rounds, items)) if items else Metrics(n_items=0)
        if threshold is not None and items:
            metrics["passes"] = passes(metrics["score"], threshold)
        if block_size:
            metrics["blocks"] = self._blocks(reference, name, items, block_size, threshold)
            if len(metrics["blocks"]) >= 2:
                metrics.update(self._block_change(reference, name, items, block_size, rounds))
        return metrics

    # Change of the score from the first block to the last, with a bootstrap interval: the two blocks share no
    # items, so each is resampled on its own and the interval is that of the differences.
    def _block_change(self, reference, name, items, block_size, rounds) -> dict:
        bounds = block_bounds(len(items), block_size)
        first, last = (items[start:stop] for start, stop in (bounds[0], bounds[-1]))
        scores = [self._metrics(reference, name, 0, chunk)["score"] for chunk in (first, last)]
        out = {"block_change": scores[1] - scores[0]}
        if rounds:
            samples = [score_samples(self._pairs(reference, name, chunk), self.scheme, rounds=rounds, seed=seed,
                                     degenerate=self.degenerate, span_modes=self.span_modes,
                                     min_overlap=self.min_overlap, lenient=self.lenient,
                                     texts=self._texts_of(reference, name, chunk))
                       for chunk, seed in ((first, self.seed), (last, self.seed + 1))]
            out["block_change_ci"], undefined = interval(samples[1] - samples[0], self.confidence)
            if undefined:
                out["block_change_ci_undefined"] = undefined
            if self.ci_method != "percentile":
                out["block_change_ci_method"] = "percentile"
        return out

    def _blocks(self, reference, name, items, block_size, threshold) -> list[Metrics]:
        blocks = []
        for start, stop in block_bounds(len(items), block_size):
            chunk = items[start:stop]
            block = Metrics(self._metrics(reference, name, 0, chunk))
            block["range"] = (start + 1, stop)
            if threshold is not None:
                block["passes"] = passes(block["score"], threshold)
            blocks.append(block)
        return blocks

    def disagreements(self, a, b) -> list[dict]:
        """
        The items on which two annotators disagree, for adjudication.

        Parameters
        ----------
        a, b : hashable
            Annotator names.

        Returns
        -------
        list of dict
            One entry per item with a disagreement: both annotations as ``{unit: label}``, the units only
            one of them marked (``only_<a>``, ``only_<b>``) and the units labeled differently
            (``label_differs``).
        """
        if len({"item", "label_differs", a, b, f"only_{a}", f"only_{b}"}) < 6:
            raise errors.reserved_annotator_name(a, b)
        out = []
        for item in self._items_in_order(a, b):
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
        """
        Confusion matrix of labels, with "not marked" as a category.

        Parameters
        ----------
        a, b : hashable, optional
            Two annotators, or neither to pool all pairs.
        matched : bool
            Only the units both annotators marked (labeling confusion only).

        Returns
        -------
        tuple
            ``(matrix, labels)``: rows are the labels of the first annotator of each pair, columns of the
            second.
        """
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

    def per_label(self, a=None, b=None, *, bootstrap: int | None = None) -> dict[Hashable, Metrics]:
        """
        Agreement on each label.

        For every label, the specific agreement: twice the units both annotators gave the label over the units
        each gave it, which is exact-tuple F1 restricted to one label (positive specific agreement for one label
        per item). Where kappa has true negatives (one label per item, or a universe), also the kappa of the
        label against all the others. Relation labels are grouped by relation type.

        Parameters
        ----------
        a, b : hashable, optional
            Two annotators, or neither for the mean over pairs; pairs that never used a label are left out of
            its mean.
        bootstrap : int, optional
            Number of item resamples for the intervals; defaults to the value given to `Agreement`.

        Returns
        -------
        dict
            ``{label: Metrics}`` with ``specific_agreement``, ``kappa`` (where it applies), their ``*_ci``
            intervals, and the support: ``units_a`` and ``units_b`` for a pair, or ``units`` (the units all
            annotators gave the label) and ``n_pairs`` for the mean over pairs.

        Examples
        --------
        >>> ag = Agreement({"a": {1: "x", 2: "y", 3: "x", 4: "y"}, "b": {1: "x", 2: "y", 3: "y", 4: "y"}})
        >>> {label: round(m.specific_agreement, 3) for label, m in ag.per_label("a", "b", bootstrap=0).items()}
        {'x': 0.667, 'y': 0.8}
        """
        if self.scheme.presence:
            raise errors.metric_not_applicable("per_label", self.scheme.name)
        rounds = self._rounds(bootstrap)
        if a is not None or b is not None:
            self._annotator_pairs(a, b)
            return self._pair_labels(a, b, rounds)
        return self._labels_over_pairs(rounds)

    def _pair_labels(self, a, b, rounds: int) -> dict[Hashable, Metrics]:
        out = {}
        for label, (counts, flags) in label_data(self._pairs(a, b), self.scheme).items():
            per_item = [(both, x + y) for both, x, y in counts]
            metrics = Metrics(specific_agreement=_specific_agreement(per_item))
            if flags is not None:
                metrics["kappa"] = self._flag_kappa(flags)
            metrics["units_a"], metrics["units_b"] = sum(x for _, x, _ in counts), sum(y for *_, y in counts)
            if rounds and len(counts) >= 2:
                self._add_interval(metrics, "specific_agreement", f1_statistic(per_item), rounds)
                if flags is not None:
                    self._add_interval(metrics, "kappa", kappa_statistic(flags, self.degenerate), rounds)
                self._describe_intervals(metrics)
            out[label] = metrics
        return out

    def _labels_over_pairs(self, rounds: int) -> dict[Hashable, Metrics]:
        pairs = self._shared_pairs()
        items = [i for i in self.items if sum(i in self._units[x] for x in self.annotators) >= 2]
        position = {item: k for k, item in enumerate(items)}
        per_pair = [([position[i] for i in self._pair_items(a, b)], label_data(self._pairs(a, b), self.scheme))
                    for a, b in pairs]
        support = self._label_support()
        out = {}
        for label in sorted_values(support):
            used = [(positions, data[label]) for positions, data in per_pair if label in data]
            per_items = [[(both, x + y) for both, x, y in counts] for _, (counts, _) in used]
            metrics = Metrics(specific_agreement=nanmean(_specific_agreement(p) for p in per_items))
            with_kappa = self.scheme.single or self.scheme.closed
            if with_kappa:
                metrics["kappa"] = nanmean(self._flag_kappa(flags) for _, (_, flags) in used)
            metrics["units"], metrics["n_pairs"] = support[label], len(used)
            if rounds and len(items) >= 2 and used:
                parts = [(f1_statistic(p), positions) for p, (positions, _) in zip(per_items, used)]
                self._add_mean_interval(metrics, "specific_agreement", parts, len(items), rounds)
                if with_kappa:
                    parts = [(kappa_statistic(flags, self.degenerate), positions) for positions, (_, flags) in used]
                    self._add_mean_interval(metrics, "kappa", parts, len(items), rounds)
                self._describe_intervals(metrics)
            out[label] = metrics
        return out

    def _label_support(self) -> dict:
        group = label_group(self.scheme)
        support: dict = {}
        for items in self._units.values():
            for units in items.values():
                for _, label in units.tuples:
                    support[group(label)] = support.get(group(label), 0) + 1
        return support

    def _flag_kappa(self, flags: list) -> float:
        a = [x for item in flags for x, _ in item]
        b = [y for item in flags for _, y in item]
        return co.cohen_kappa(a, b, degenerate=self.degenerate) if a else NAN

    def _add_interval(self, metrics: Metrics, key: str, statistic, rounds: int) -> None:
        if statistic is None:
            samples, jackknife = np.full(rounds, NAN), None
        else:
            samples = statistic.samples(rounds, self.seed)
            jackknife = statistic.jackknife() if self.ci_method == "bca" else None
        metrics[f"{key}_ci"], undefined = interval(samples, self.confidence, method=self.ci_method,
                                                   estimate=metrics[key], jackknife=jackknife)
        if undefined:
            metrics[f"{key}_ci_undefined"] = undefined

    def _add_mean_interval(self, metrics: Metrics, key: str, parts: list, n_items: int, rounds: int) -> None:
        samples = pair_mean_samples(parts, n_items, rounds, self.seed)
        jackknife = pair_mean_jackknife(parts, n_items) if self.ci_method == "bca" else None
        metrics[f"{key}_ci"], undefined = interval(samples, self.confidence, method=self.ci_method,
                                                   estimate=metrics[key], jackknife=jackknife)
        if undefined:
            metrics[f"{key}_ci_undefined"] = undefined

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
        """
        All pairs, their means and the coefficients over all annotators.

        Parameters
        ----------
        bootstrap : int, optional
            Resamples for the intervals of each pair.

        Returns
        -------
        Report
            The headline first, then the diagnostics, the agreement per label (`per_label`, except for presence
            schemes and for labels on an interval or ratio scale, which are points on the scale rather than
            categories) and the coefficients over all annotators, each with its signature. Prints as text;
            `Report.to_dict` and `Report.to_frame` convert it.
        """
        rounds = self._rounds(bootstrap)
        pairs = {(a, b): self.pair(a, b, bootstrap=rounds) for a, b in combinations(self.annotators, 2)
                 if self._pair_items(a, b)}
        categories = not self.scheme.presence and self.scheme.level not in ("interval", "ratio")
        labels = self.per_label(bootstrap=rounds) if pairs and categories else None
        return Report(self, pairs, Metrics(mean_over_pairs(pairs)), self._dataset_metrics(), bootstrap=rounds,
                      labels=labels)

    def _dataset_metrics(self) -> Metrics:
        # Open presence tasks have no labels and no true negatives, so alpha and Fleiss' kappa do not apply.
        if self.scheme.presence and not self.scheme.closed:
            dataset = Metrics()
        else:
            fleiss = self.fleiss() if len(self.annotators) >= 2 else NAN
            dataset = Metrics(krippendorff_alpha=self.alpha(), fleiss_kappa=fleiss)
        if self.scheme.rating is not None and len(self.annotators) >= 2:
            dataset.update({f"{d}_alpha": v for d, v in self.rating_alpha().items()})
        dataset["items_all_annotators"] = len(self._finished_by_all())
        return dataset

    def audit(self, path=None, *, reference=None, block_size: int | None = None, threshold: float | None = None,
              title: str | None = None, colors=None, ramp=None, theme: str = "light") -> str | Path:
        """
        Write a self-contained HTML audit page.

        The page shows the headline numbers, findings in words, the pairwise heatmap, F1 per field, the
        label confusion matrix, agreement with a reference over blocks of items and the disagreements to
        adjudicate. It needs no network access, and every chart has buttons that download it as a PNG or
        SVG image.

        Parameters
        ----------
        path : str or path, optional
            Where to write the page; without it the HTML is returned as a string.
        reference, block_size, threshold
            As in `against`; without ``reference`` the page has no reference section.
        title : str, optional
            Page title.
        colors : list of str, optional
            Series colors (see `agreemint.set_colors`).
        ramp : list of str, optional
            Sequential colors of the heatmaps.
        theme : {"light", "dark"}
            Colors of the page: light, with a white background (the default), or dark.

        Returns
        -------
        str or pathlib.Path
            The HTML, or the path written.
        """
        from .audit import audit_html
        html = audit_html(self, reference=reference, block_size=block_size, threshold=threshold, title=title,
                          colors=colors, ramp=ramp, theme=theme)
        if path is None:
            return html
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")
        return path

    def figures(self, outdir="agreemint_figures", *, format="pdf", reference=None, block_size: int | None = None,
                threshold: float | None = None, colors=None, ramp=None, dpi: int = 300) -> list:
        """
        Write the figures of the audit page as files, with matplotlib.

        Parameters
        ----------
        outdir : str or path
            Output folder (created if needed).
        format : {"pdf", "png", "svg"}
            File format.
        reference, block_size, threshold
            As in `against`; the block figure is drawn only with a reference and a block size.
        colors, ramp : list of str, optional
            Series colors and heatmap ramp.
        dpi : int
            Resolution of PNG files.

        Returns
        -------
        list of pathlib.Path
            The files written.
        """
        from .plot import figures
        return figures(self, outdir, format=format, reference=reference, block_size=block_size,
                       threshold=threshold, colors=colors, ramp=ramp, dpi=dpi)
