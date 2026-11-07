"""The `Agreement` class: all agreement measures for one set of annotations and one scheme."""
from __future__ import annotations

import warnings
from collections.abc import Hashable, Mapping
from itertools import combinations
from pathlib import Path

import numpy as np

from . import coefficients as co
from . import errors
from .bootstrap import DEFAULT_CONFIDENCE, interval, item_samples, mean_samples
from .compare import DEFAULT_SEED, MISSING, as_coded, compare, item_data, label_of, score_samples
from .metrics import Metrics, Report, mean_over_pairs, passes
from .schemes import ItemUnits, Scheme, resolve_scheme
from .utils import NAN, check_choice, is_missing, nanmean, sorted_keys, sorted_values

__all__ = ["Agreement", "Metrics", "Report"]

DEFAULT_BOOTSTRAP = 1000
F1_KINDS = ("detection", "exact", "lenient")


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

    Examples
    --------
    >>> ag = Agreement({"ann1": {"d1": "pos", "d2": "neg"}, "ann2": {"d1": "pos", "d2": "pos"}})
    >>> round(ag.observed(), 2)
    0.5
    """

    def __init__(self, data, scheme: Scheme | str | None = None, *, degenerate: str = "nan",
                 bootstrap: int = DEFAULT_BOOTSTRAP, seed: int = DEFAULT_SEED,
                 confidence: float = DEFAULT_CONFIDENCE, min_overlap: float = 0.0):
        co.validate_degenerate(degenerate)
        if not 0.0 < confidence < 1.0:
            raise errors.out_of_range("confidence", confidence, "(0, 1)")
        if not 0.0 <= min_overlap <= 1.0:
            raise errors.out_of_range("min_overlap", min_overlap, "[0, 1]")
        self.scheme = resolve_scheme(scheme)
        self.degenerate = degenerate
        self.bootstrap = int(bootstrap)
        self.seed = seed
        self.confidence = float(confidence)
        self.min_overlap = float(min_overlap)
        self._cache: dict = {}
        self._rows: dict[Hashable, dict[Hashable, list[dict]]] = {}
        for annotator, item, annotation in self._triples(data):
            self._add(annotator, item, annotation)
        self.span_modes = self._decide_span_modes()
        self._units: dict[Hashable, dict[Hashable, ItemUnits]] = {
            annotator: {item: self.scheme.units(rows, self.span_modes) for item, rows in items.items()}
            for annotator, items in self._rows.items()}
        self._warn_merged_mentions()
        self._warn_outside_universe()
        self._warn_off_scale()
        self._warn_no_shared_items()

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

    def _warn_off_scale(self) -> None:
        order = self.scheme.order
        if order is None or self.scheme.label is None:
            return
        on_scale = set(order)
        label = self.scheme.label
        off = {r.get(label) for items in self._rows.values() for rows in items.values() for r in rows
               if r.get(label) is not None and r.get(label) not in on_scale}
        if off:
            shown = ", ".join(sorted(map(repr, off))[:5]) + (", ..." if len(off) > 5 else "")
            warnings.warn(f"{len(off)} label(s) are not on the ordered scale ({shown}); units with them are left out "
                          f"of weighted kappa and ordinal alpha. Check them for typos or add them to `order`.",
                          UserWarning, stacklevel=3)

    def _warn_no_shared_items(self) -> None:
        names = list(self._units)
        if len(names) < 2 or any(self._pair_items(a, b) for a, b in combinations(names, 2)):
            return
        examples = ", ".join(f"{name}: {next(iter(self._units[name]))!r}" for name in names[:3] if self._units[name])
        warnings.warn(f"no two annotators share an item, so no agreement can be computed; item ids must be equal "
                      f"across annotators (first items: {examples})", UserWarning, stacklevel=3)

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
             **layout):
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
        degenerate, bootstrap, seed, confidence, min_overlap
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
                   confidence=confidence, min_overlap=min_overlap)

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

    # Pairwise results are cached per (a, b, bootstrap); results on a subset of items (blocks) are not.
    def _metrics(self, a, b, bootstrap=0, items=None) -> dict:
        key = (a, b, bootstrap)
        if items is None and key in self._cache:
            return self._cache[key]
        res = compare(self._pairs(a, b, items), self.scheme, degenerate=self.degenerate,
                      bootstrap=bootstrap, seed=self.seed, span_modes=self.span_modes,
                      confidence=self.confidence, min_overlap=self.min_overlap)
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
            ``exact_f1``, ``label_agreement_matched``, ``label_kappa_matched``, ``lenient_f1`` (span
            schemes) and ``element_f1`` (one F1 per field). With bootstrap, ``score_ci`` and
            ``detection_f1_ci`` hold percentile intervals (and ``cohen_kappa_ci`` when the headline is
            exact-tuple F1), ``*_ci_undefined`` the number of resamples left out because the statistic
            was undefined, and ``ci_level`` the confidence level when it is not 0.95.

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
        """
        The headline score: Cohen's kappa for single-label schemes and schemes with a universe;
        otherwise exact-tuple F1, or detection F1 for presence schemes (see `Scheme.headline`).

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
        ``order``) when it has one, and otherwise the labels that occur in the data.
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

    def element_f1(self, a=None, b=None) -> dict[str, float]:
        """
        F1 per field: for each field, the distinct values each annotator used in an item are compared.

        Parameters
        ----------
        a, b : hashable, optional
            Two annotators, or neither for the mean over pairs.

        Returns
        -------
        dict
            ``{field: F1}``. A low value points at the field annotators disagree on.
        """
        return {f: self._scalar("element_f1", a, b, sub=f) for f in self.scheme.compared_fields}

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
            metrics[f"{name}_ci"], undefined = interval(samples, self.confidence)
            if undefined:
                metrics[f"{name}_ci_undefined"] = undefined
            if self.confidence != DEFAULT_CONFIDENCE:
                metrics["ci_level"] = self.confidence
        return metrics

    def alpha_interval(self, level: str | None = None, *, bootstrap: int | None = None) -> Metrics:
        """
        Krippendorff's alpha over all annotators with a percentile bootstrap interval.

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
        Fleiss' kappa over the items every annotator finished, with a percentile bootstrap interval.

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

    def mean_interval(self, metric: str = "score", *, bootstrap: int | None = None) -> Metrics:
        """
        The mean of a pairwise measure over all pairs of annotators, with a percentile bootstrap interval.

        Each resample draws the items once and applies the same draw to every pair, so pairs that share
        items are resampled together and the dependence between them is kept. As for the other intervals,
        the annotators are fixed. Pairs on which the measure is undefined are left out of the mean, in the
        estimate and in each resample. The mean is the one `report` gives; when the annotators of an item
        are interchangeable (crowd workers, for instance), it is the quantity of interest rather than the
        score of any one pair.

        Parameters
        ----------
        metric : {"score", "detection_f1", "exact_f1", "cohen_kappa"}
            The pairwise measure; ``"score"`` is the headline (see `Scheme.headline`). ``"cohen_kappa"`` is
            kappa on the union of units, or on the labels for single-label schemes.
        bootstrap : int, optional
            Number of item resamples; defaults to the value given to `Agreement`. 0 gives the mean only.

        Returns
        -------
        Metrics
            ``<metric>`` (the mean over pairs), ``<metric>_ci``, ``<metric>_ci_undefined`` if any resample
            was undefined, ``n_pairs``, and ``score_metric`` when the metric is the headline.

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
        check_choice("metric", metric, ("score", "detection_f1", "exact_f1", "cohen_kappa"))
        key = self.scheme.headline if metric == "score" else metric
        pairs = [(a, b) for a, b in combinations(self.annotators, 2) if self._pair_items(a, b)]
        if not pairs:
            raise errors.too_few_annotators()
        if key not in self._metrics(*pairs[0]):
            raise errors.metric_not_applicable(metric, self.scheme.name)
        metrics = Metrics({metric: self._scalar(metric)})
        if metric == "score":
            metrics["score_metric"] = key
        metrics["n_pairs"] = len(pairs)
        # Only items finished by at least two annotators enter any pair, so only they are resampled.
        items = [i for i in self.items if sum(i in self._units[a] for a in self.annotators) >= 2]
        rounds = self._rounds(bootstrap)
        if rounds and len(items) >= 2:
            position = {item: k for k, item in enumerate(items)}
            parts = []
            for a, b in pairs:
                shared = self._pair_items(a, b)
                kind, per_item = item_data(self._pairs(a, b, shared), self.scheme, key, span_modes=self.span_modes)
                parts.append((kind, [position[i] for i in shared], per_item))
            samples = mean_samples(parts, len(items), rounds, self.seed, self.degenerate)
            metrics[f"{metric}_ci"], undefined = interval(samples, self.confidence)
            if undefined:
                metrics[f"{metric}_ci_undefined"] = undefined
            if self.confidence != DEFAULT_CONFIDENCE:
                metrics["ci_level"] = self.confidence
        return metrics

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
            the two blocks resampled on its own).
        """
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
                                     degenerate=self.degenerate, span_modes=self.span_modes)
                       for chunk, seed in ((first, self.seed), (last, self.seed + 1))]
            out["block_change_ci"], undefined = interval(samples[1] - samples[0], self.confidence)
            if undefined:
                out["block_change_ci_undefined"] = undefined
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
            Prints as text; `Report.to_dict` and `Report.to_frame` convert it.
        """
        rounds = self._rounds(bootstrap)
        pairs = {(a, b): self.pair(a, b, bootstrap=rounds) for a, b in combinations(self.annotators, 2)
                 if self._pair_items(a, b)}
        return Report(self, pairs, Metrics(mean_over_pairs(pairs)), self._dataset_metrics())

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
