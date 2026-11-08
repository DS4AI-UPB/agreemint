"""
Annotation schemes: how an annotation is split into units, and the presets for common tasks.

A scheme names the fields of each annotated tuple and says which of them identify a unit, which one
is the label compared once units match, and which are attributes checked separately. The presets
return ready-made schemes; `tuples` builds one for any other task.
"""
from __future__ import annotations

import math
import re
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from . import errors
from .coefficients import LEVELS
from .spans import NULL_STRINGS, Span, to_span
from .units import PRESENT, UNLABELED, ItemUnits, Unit, UnitsBuilder
from .utils import as_flag, check_choice, fold_case, is_number

__all__ = [
    "Span", "Scheme", "Unit", "ItemUnits",
    "labels", "multilabel", "spans", "relations", "tuples",
    "acsa", "acd", "atsa", "ate", "ote", "aope", "aste", "tasd", "asqp", "acos",
    "dimasr", "dimaste", "dimasqp", "PRESETS", "PRESENT", "UNLABELED", "NULL_STRINGS", "to_span",
]

SPAN_KEYS = ("auto", "offsets", "text")
#: Separators between the dimensions of a rating written as text, as in DimABSA's "7.50#6.25".
RATING_SEPARATORS = re.compile(r"[#;\s]+")


def _as_number(v):
    if not isinstance(v, str):
        return v
    try:
        number = float(v)
    except ValueError:
        return v
    if math.isnan(number):
        return None  # "nan" is how NumPy and pandas write a missing number, not a point on the scale
    if math.isinf(number):
        return v  # kept as text, so that a scale of numbers reports it
    return int(number) if number.is_integer() else number


@dataclass(frozen=True)
class Scheme:
    """
    How to turn one item's annotation into units.

    Every annotation is a list of tuples built from named fields. The scheme splits them into the
    identity (what makes two tuples the same unit), the label (the class compared once units match;
    None for presence tasks) and attributes (compared on matched units, kept out of the identity).

    Parameters
    ----------
    fields : names of the tuple elements, in the order positional tuples use.
    label : the field compared on matched units (None: presence task).
    identity : fields that identify a unit (default: every field but the label and attributes).
    spans : fields whose values are text spans.
    attributes : fields compared on matched units but not part of the identity.
    universe : every possible identity, for closed-set tasks (gives kappa true negatives).
    symmetric : two groups of fields, e.g. ``(("head", "head_type"), ("tail", "tail_type"))``, for
        relations: a unit is the *unordered* pair of arguments and the label records the direction.
    undirected_labels : labels whose direction is not recorded (e.g. "other").
    directed : record the direction of symmetric units in their label (default True).
    case_sensitive : compare strings as given (default: case- and whitespace-insensitive).
    span_key : "offsets", "text" or "auto" (offsets if every span has them, else text).
    single : one label per item (classification); annotations are bare labels.
    level, order : measurement level of the label ("nominal", "ordinal", "interval", "ratio") and,
        for ordinal labels, their order. Only for ``single`` schemes.
    categories : every possible label. Gwet's AC1 counts the categories of the scale in its chance
        agreement; by default, these are the values of ``order`` or, without it, the labels that occur
        in the data. On an ordinal scale of numbers without ``order``, weighted kappa spaces them one step
        apart, so that a point nobody used still counts. Labels outside the list are still compared.
    aliases : alternative dict keys for fields, e.g. ``{"sentiment": "polarity"}``.
    defaults : value of a field left empty, e.g. ``{"implicit": False}`` for an unticked flag.
    rating : a field holding a numeric rating of the unit, such as the valence-arousal score of DimABSA.
        It is compared on matched units with numeric measures (RMSE, interval alpha, correlation and
        continuous F1) and is not part of the identity.
    rating_dims : names of the rating's dimensions, e.g. ``("valence", "arousal")``; a rating is one number
        per dimension, given as numbers, a sequence, a dict or a string such as ``"7.50#6.25"``.
    rating_range : ``(low, high)`` of the rating scale, needed for continuous F1 (e.g. ``(1, 9)``).

    With ``level="ordinal"`` and ``order``, the label of a structured scheme is an ordered scale of any
    length (for example five polarities from "very negative" to "very positive"); matched units then also
    get weighted kappa and ordinal alpha.
    """
    fields: tuple
    label: str | None = None
    identity: tuple | None = None
    spans: tuple = ()
    attributes: tuple = ()
    universe: frozenset | None = None
    symmetric: tuple | None = None
    undirected_labels: frozenset = frozenset()
    directed: bool = True
    case_sensitive: bool = False
    span_key: str = "auto"
    single: bool = False
    level: str = "nominal"
    order: tuple | None = None
    aliases: Mapping = field(default_factory=dict)
    defaults: Mapping = field(default_factory=dict)
    name: str = "custom"
    rating: str | None = None
    rating_dims: tuple = ("rating",)
    rating_range: tuple | None = None
    categories: tuple | None = None

    def __post_init__(self):
        self._set("fields", tuple(self.fields))
        self._set("spans", tuple(self.spans))
        self._set("attributes", tuple(self.attributes))
        self._set("identity", self._default_identity() if self.identity is None else tuple(self.identity))
        self._validate_fields()
        self._validate_options()
        if self.symmetric is not None:
            self._set("symmetric", self._checked_symmetric())
        self._set("undirected_labels", frozenset(self._norm(v) for v in self.undirected_labels))
        if self.order is not None:
            self._set("order", self._checked_order())
        if self.categories is not None:
            self._set("categories", self._checked_categories())
        if self.universe is not None:
            self._set("universe", self._normalized_universe())
        self._set("aliases", dict(self.aliases))
        self._set("defaults", dict(self.defaults))
        self._set("rating_dims", tuple(self.rating_dims))
        if self.rating_range is not None:
            self._set("rating_range", self._checked_range())

    def _set(self, name, value):
        object.__setattr__(self, name, value)

    def _default_identity(self) -> tuple:
        return tuple(f for f in self.fields if f not in (self.label, self.rating) and f not in self.attributes)

    def _checked_range(self) -> tuple:
        try:
            low, high = (float(v) for v in self.rating_range)
        except (TypeError, ValueError):
            raise errors.bad_rating_range(self.rating_range) from None
        if not low < high:
            raise errors.bad_rating_range(self.rating_range)
        return low, high

    def _validate_fields(self) -> None:
        known = set(self.fields)
        groups = (("label", [self.label] if self.label else []), ("identity", self.identity),
                  ("spans", self.spans), ("attributes", self.attributes))
        for what, names in groups:
            unknown = [n for n in names if n not in known]
            if unknown:
                raise errors.fields_not_in_scheme(what, unknown, self.fields)
        if self.label in self.identity:
            raise errors.label_in_identity()
        both = [f for f in self.attributes if f in self.identity]
        if both:
            raise errors.attribute_in_identity(both)
        if self.rating is not None and (self.rating not in known or self.rating == self.label
                                        or self.rating in self.identity or self.rating in self.spans
                                        or self.rating in self.attributes):
            raise errors.bad_rating_field(self.rating)

    def _validate_options(self) -> None:
        check_choice("span_key", self.span_key, SPAN_KEYS)
        check_choice("level", self.level, LEVELS)
        if self.level != "nominal" and self.label is None:
            raise errors.level_needs_single_label()
        if self.single and (len(self.fields) != 1 or self.label != self.fields[0]):
            raise errors.bad_single_label_scheme()

    def _checked_symmetric(self) -> tuple:
        first, second = (tuple(g) for g in self.symmetric)
        if len(first) != len(second) or first[0] not in self.spans or second[0] not in self.spans:
            raise errors.bad_symmetric_groups()
        return first, second

    def _checked_order(self) -> tuple:
        order = tuple(self._norm(v) for v in self.order)
        if self.level not in ("interval", "ratio"):
            return order
        # Interval and ratio scales measure distances between numbers: the order is read as numbers, like the labels.
        order = tuple(_as_number(v) for v in order)
        off = [v for v in order if not is_number(v)]
        if off:
            raise errors.labels_off_the_scale(self.level, off)
        return order

    def _checked_categories(self) -> tuple:
        if self.label is None:
            raise errors.categories_need_label()
        # Categories are read like the labels: as numbers on a numeric scale.
        values = (self._norm(v) for v in self.categories)
        return tuple(dict.fromkeys(_as_number(v) if self._numeric_labels else v for v in values))

    def _normalized_universe(self) -> frozenset:
        normalized = set()
        for entry in self.universe:
            entry = entry if isinstance(entry, tuple) else (entry,)
            if len(entry) != len(self.identity):
                raise errors.universe_mismatch(entry, self.identity)
            normalized.add(tuple(self._norm(v) for v in entry))
        return frozenset(normalized)

    @property
    def _numeric_labels(self) -> bool:
        # An ordinal scale without an order is the order of its numbers.
        if self.level == "ordinal" and self.order is None:
            return True
        return self.level in ("interval", "ratio") or bool(self.order and all(is_number(v) for v in self.order))

    @property
    def scale(self) -> tuple | None:
        """The possible labels: ``categories``, else the values of ``order``; None when neither is given."""
        return self.categories if self.categories is not None else self.order

    @property
    def presence(self) -> bool:
        """Whether the scheme has no label field (marking a unit is the whole annotation)."""
        return self.label is None

    @property
    def closed(self) -> bool:
        """Whether the scheme lists a universe of possible units."""
        return self.universe is not None

    @property
    def headline(self) -> str:
        """
        The headline measure.

        ``"cohen_kappa"`` where kappa has true negatives: one label per item, or a closed universe of
        units. For one ordinal label per item it is quadratic weighted kappa (``"weighted_kappa_quadratic"``),
        so that near misses on the scale count as partial agreement. Otherwise pairwise F1: ``"exact_f1"``
        (exact-tuple F1) when units carry a label, and ``"detection_f1"`` for presence tasks, where the two
        are equal.
        """
        if self.single and self.level == "ordinal":
            return "weighted_kappa_quadratic"
        if self.single or self.closed:
            return "cohen_kappa"
        return "detection_f1" if self.presence else "exact_f1"

    @property
    def span_identity(self) -> list:
        """The identity fields that are spans."""
        return [f for f in self.identity if f in self.spans]

    @property
    def compared_fields(self) -> list:
        """The fields compared by element F1: every field except the attributes."""
        return [f for f in self.fields if f not in self.attributes and f != self.rating]

    def with_(self, **changes) -> Scheme:
        """
        A copy of the scheme with some options changed.

        If the scheme uses the default identity (every field but the label, the rating and the attributes)
        and ``identity`` is not among the changes, the identity is derived again from the new fields, so
        that, for example, moving a field to the attributes also takes it out of the identity.

        Examples
        --------
        >>> aste().with_(case_sensitive=True).case_sensitive
        True
        >>> aste().with_(attributes=("opinion",)).identity
        ('aspect',)
        """
        if "identity" not in changes and self.identity == self._default_identity():
            changes["identity"] = None
        return replace(self, **changes)

    def __repr__(self):
        parts = [f"identity={self.identity}", f"label={self.label!r}"]
        if self.attributes:
            parts.append(f"attributes={self.attributes}")
        if self.closed:
            parts.append(f"universe={len(self.universe)} units")
        if self.rating is not None:
            parts.append(f"rating={self.rating!r}{self.rating_dims}")
        return f"Scheme<{self.name}>({', '.join(parts)})"

    def _norm(self, v):
        if not isinstance(v, str):
            return v
        v = " ".join(v.split())
        return fold_case(v, self.case_sensitive) if v else None

    def rows(self, annotation) -> list[dict]:
        """Split one item's annotation into rows (one dict of field values per tuple)."""
        if self.single:
            if isinstance(annotation, (list, set, frozenset, Mapping)):
                raise errors.single_label_expected(annotation)
            return [{self.fields[0]: annotation}]
        if isinstance(annotation, (str, bytes, Mapping)) or not isinstance(annotation, Iterable):
            return [self.row(annotation)]
        return [self.row(e) for e in annotation]

    def row(self, element) -> dict:
        """Turn one tuple, dict or bare value into a dict of field values, mapping key aliases."""
        if isinstance(element, Mapping):
            return self._row_from_mapping(element)
        if len(self.fields) == 1:
            return {self.fields[0]: element}
        if isinstance(element, (list, tuple)):
            if len(element) > len(self.fields):
                raise errors.too_many_elements(element, self.fields)
            return {f: (element[i] if i < len(element) else None) for i, f in enumerate(self.fields)}
        raise errors.bare_value(self.name, self.fields, element)

    def _row_from_mapping(self, element: Mapping) -> dict:
        # Keys are mapped through the aliases (e.g. 'sentiment' -> 'polarity'). A dict without any scheme field
        # is a single value only for one-field schemes (e.g. a span given as a dict).
        row = {self.aliases.get(k, k): v for k, v in element.items()}
        if any(f in row for f in self.fields):
            return {f: row.get(f) for f in self.fields}
        if len(self.fields) == 1:
            return {self.fields[0]: element}
        raise errors.no_scheme_fields(element, self.fields)

    def normalize(self, row: dict) -> dict:
        """
        Normalize the values of one row: spans become `Span` objects, strings are cleaned and case-folded, defaults
        filled in.
        """
        out = {f: (to_span(v) if f in self.spans else to_rating(v, self.rating_dims) if f == self.rating
                   else self._norm(v)) for f, v in row.items()}
        for f, v in out.items():
            if not isinstance(v, Hashable):
                raise errors.not_one_value(f, v)
        # Numeric labels read from text files ('3') become numbers, so that interval and ratio alpha and numeric
        # orders work.
        if self._numeric_labels:
            if self.single:
                out = {f: _as_number(v) for f, v in out.items()}
            elif self.label in out:
                out[self.label] = _as_number(out[self.label])
        for f, default in self.defaults.items():
            value = out.get(f)
            if value is None:
                out[f] = default
            elif isinstance(default, bool):
                out[f] = as_flag(value)
        return out

    def units(self, rows: Sequence[dict], span_modes: Mapping[str, str]) -> ItemUnits:
        """Build the units of one item from its normalized rows."""
        return UnitsBuilder(self, span_modes).add_all(rows)


def to_rating(value, dims: Sequence[str]) -> tuple | None:
    """
    Read a rating with one number per dimension.

    Parameters
    ----------
    value : number, str, sequence or dict
        For example ``7.5`` (one dimension), ``"7.50#6.25"``, ``(7.5, 6.25)`` or
        ``{"valence": 7.5, "arousal": 6.25}``. Empty values and ``"NULL"`` give None.
    dims : sequence of str
        Names of the dimensions.

    Returns
    -------
    tuple of float or None

    Examples
    --------
    >>> to_rating("7.50#6.25", ("valence", "arousal"))
    (7.5, 6.25)
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in NULL_STRINGS:
            return None
        parts = [p for p in RATING_SEPARATORS.split(text) if p]
    elif isinstance(value, Mapping):
        parts = [value.get(d) for d in dims]
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        parts = [value]
    try:
        numbers = tuple(float(p) for p in parts)
    except (TypeError, ValueError):
        raise errors.unreadable_rating(value, dims) from None
    if len(numbers) != len(dims) or any(math.isnan(x) for x in numbers):
        raise errors.unreadable_rating(value, dims)
    return numbers


COMMON_ALIASES = {"sentiment": "polarity", "aspect_term": "aspect", "target": "aspect",
                  "opinion_term": "opinion", "aspect_category": "category", "label": "type",
                  "entity_type": "type", "head_category": "head_type", "tail_category": "tail_type",
                  "relation_type": "relation", "subject": "head", "object": "tail"}


def _scheme(name, fields, **kw) -> Scheme:
    kw.setdefault("aliases", {k: v for k, v in COMMON_ALIASES.items() if v in fields and k not in fields})
    polarities = kw.pop("polarities", None)
    if polarities is not None:
        # An ordered polarity scale of any length, e.g. five classes from "very negative" to "very positive".
        kw.setdefault("order", tuple(polarities))
        kw.setdefault("level", "ordinal")
    return Scheme(fields=tuple(fields), name=name, **kw)


def _frozen_or_none(values):
    return frozenset(values) if values is not None else None


def labels(*, level: str = "nominal", order: Sequence | None = None, categories: Sequence | None = None,
           case_sensitive: bool = False) -> Scheme:
    """
    One label per item (classification).

    Parameters
    ----------
    level : {"nominal", "ordinal", "interval", "ratio"}
        Level of measurement, used by Krippendorff's alpha. Ordinal labels without an ``order`` are ordered as
        numbers, so they must be numbers; interval and ratio labels must be numbers too.
    order : sequence, optional
        Order of ordinal labels, lowest first; giving it makes the level ordinal and quadratic weighted kappa the
        headline.
    categories : sequence, optional
        Every possible label, for the chance agreement of Gwet's AC1 (by default, the labels of
        ``order``, or those that occur in the data) and, for ordinal labels without an ``order``, the steps of
        weighted kappa: with ``categories=[1, 2, 3, 4, 5]``, 2 and 4 are two steps apart even if nobody used 3.
    case_sensitive : bool
        Compare labels as given instead of case-folded.

    Returns
    -------
    Scheme

    Examples
    --------
    >>> labels(order=["bad", "ok", "good"]).level
    'ordinal'
    """
    if order is not None and level == "nominal":
        level = "ordinal"
    return _scheme("labels", ("label",), label="label", single=True, level=level,
                   order=tuple(order) if order is not None else None,
                   categories=tuple(categories) if categories is not None else None, case_sensitive=case_sensitive)


def multilabel(labels: Iterable[Hashable] | None = None, **kw) -> Scheme:
    """
    Several labels per item (multi-label classification); each label is a unit.

    Parameters
    ----------
    labels : iterable, optional
        All possible labels. With it, labels nobody chose count as agreement and kappa is the headline;
        without it, detection F1 is.
    **kw
        Further `Scheme` options, such as ``case_sensitive`` or ``span_key``.

    Returns
    -------
    Scheme
    """
    return _scheme("multilabel", ("label",), universe=_frozen_or_none(labels), **kw)


def spans(*, typed: bool = True, **kw) -> Scheme:
    """
    Text spans, such as named entities.

    Parameters
    ----------
    typed : bool
        With ``True`` (default) the fields are ``(entity, type)`` and the type is the label; with
        ``False`` the only field is the span and the task is presence only.
    **kw
        Further `Scheme` options, such as ``case_sensitive`` or ``span_key``.

    Returns
    -------
    Scheme
    """
    if typed:
        return _scheme("spans", ("entity", "type"), label="type", spans=("entity",), **kw)
    return _scheme("spans", ("entity",), spans=("entity",), **kw)


def relations(*, directed: bool = True, argument_types: bool = True, undirected_labels: Iterable = (),
              **kw) -> Scheme:
    """
    Relations between two spans: ``(head, head_type, relation, tail, tail_type)``.

    A unit is the unordered pair of head and tail, and the label is the relation together with its
    direction, so that a reversed relation is a labeling disagreement on a unit both annotators found.

    Parameters
    ----------
    directed : bool
        Record the direction in the label (default). With ``False`` only the relation is compared.
    argument_types : bool
        Whether the tuples include argument types, which are then attributes.
    undirected_labels : iterable
        Relations without a direction, such as ``"other"``.
    **kw
        Further `Scheme` options, such as ``case_sensitive`` or ``span_key``.

    Returns
    -------
    Scheme
    """
    if argument_types:
        fields = ("head", "head_type", "relation", "tail", "tail_type")
        groups, attributes = (("head", "head_type"), ("tail", "tail_type")), ("head_type", "tail_type")
    else:
        fields, groups, attributes = ("head", "relation", "tail"), (("head",), ("tail",)), ()
    return _scheme("relations", fields, label="relation", spans=("head", "tail"), attributes=attributes,
                   symmetric=groups, identity=("head", "tail"), directed=directed,
                   undirected_labels=frozenset(undirected_labels), **kw)


def tuples(fields: Sequence[str], *, label: str | None = None, spans: Sequence[str] = (), **kw) -> Scheme:
    """
    A scheme for any other tuple task.

    Parameters
    ----------
    fields : sequence of str
        Field names, in the order positional tuples use.
    label : str, optional
        The field compared on matched units; None for a presence task.
    spans : sequence of str
        The fields that are text spans.
    **kw
        Further `Scheme` options: ``identity``, ``attributes``, ``universe``, ``name``, ...

    Returns
    -------
    Scheme

    Examples
    --------
    >>> s = tuples(["trigger", "event", "argument", "role"], label="role", spans=["trigger", "argument"],
    ...            attributes=["event"])
    >>> s.identity
    ('trigger', 'argument')
    """
    return _scheme(kw.pop("name", "tuples"), tuple(fields), label=label, spans=tuple(spans), **kw)


def acsa(categories: Iterable | None = None, *, implicit: bool = True, **kw) -> Scheme:
    """
    Aspect category sentiment analysis: ``(category, polarity, implicit)``.

    Parameters
    ----------
    categories : iterable, optional
        All possible categories (a closed universe, so that kappa has true negatives and is the
        headline); without them, exact-tuple F1 is the headline.
    implicit : bool
        Include the implicit flag (an attribute, default False when empty).
    **kw
        Further `Scheme` options, such as ``case_sensitive`` or ``span_key``.

    Returns
    -------
    Scheme
    """
    fields = ("category", "polarity", "implicit") if implicit else ("category", "polarity")
    if implicit:
        kw.setdefault("defaults", {"implicit": False})
    return _scheme("acsa", fields, label="polarity", attributes=("implicit",) if implicit else (),
                   universe=_frozen_or_none(categories), **kw)


def acd(categories: Iterable | None = None, **kw) -> Scheme:
    """
    Aspect category detection: ``(category,)``, presence only.

    Parameters
    ----------
    categories : iterable, optional
        All possible categories; with them kappa is the headline, without them detection F1.
    **kw
        Further `Scheme` options, such as ``case_sensitive`` or ``span_key``.

    Returns
    -------
    Scheme
    """
    return _scheme("acd", ("category",), universe=_frozen_or_none(categories), **kw)


def atsa(**kw) -> Scheme:
    """Aspect term sentiment analysis: ``(aspect, polarity)``, the aspect a span. Options as in `spans`."""
    return _scheme("atsa", ("aspect", "polarity"), label="polarity", spans=("aspect",), **kw)


def ate(**kw) -> Scheme:
    """Aspect term extraction: ``(aspect,)``, presence only. Options as in `spans`."""
    return _scheme("ate", ("aspect",), spans=("aspect",), **kw)


def ote(**kw) -> Scheme:
    """Opinion term extraction: ``(opinion,)``, presence only. Options as in `spans`."""
    return _scheme("ote", ("opinion",), spans=("opinion",), **kw)


def aope(**kw) -> Scheme:
    """Aspect-opinion pair extraction: ``(aspect, opinion)``, presence only. Options as in `spans`."""
    return _scheme("aope", ("aspect", "opinion"), spans=("aspect", "opinion"), **kw)


def aste(**kw) -> Scheme:
    """
    Aspect sentiment triplet extraction: ``(aspect, opinion, polarity)``.

    A unit is the pair of aspect and opinion spans; the polarity is the label.

    Returns
    -------
    Scheme

    Examples
    --------
    >>> aste()
    Scheme<aste>(identity=('aspect', 'opinion'), label='polarity')
    """
    return _scheme("aste", ("aspect", "opinion", "polarity"), label="polarity", spans=("aspect", "opinion"), **kw)


def tasd(**kw) -> Scheme:
    """Target-aspect-sentiment detection: ``(aspect, category, polarity)``. Options as in `spans`."""
    return _scheme("tasd", ("aspect", "category", "polarity"), label="polarity", spans=("aspect",), **kw)


def asqp(**kw) -> Scheme:
    """
    Aspect sentiment quad prediction (also ACOS): ``(aspect, category, polarity, opinion)``.

    A unit is the aspect span, category and opinion span; the polarity is the label. Also available as
    `acos`.
    """
    return _scheme("asqp", ("aspect", "category", "polarity", "opinion"), label="polarity",
                   spans=("aspect", "opinion"), **kw)


acos = asqp

#: DimABSA (SemEval-2026 Task 3) field names, as in its JSON Lines files.
DIMABSA_ALIASES = {"Aspect": "aspect", "Category": "category", "Opinion": "opinion", "VA": "va"}


def _dimensional(name, fields, spans, **kw) -> Scheme:
    kw.setdefault("aliases", dict(DIMABSA_ALIASES))
    kw.setdefault("rating_dims", ("valence", "arousal"))
    kw.setdefault("rating_range", (1, 9))
    return _scheme(name, fields, spans=spans, rating="va", **kw)


def dimasr(**kw) -> Scheme:
    """
    Dimensional aspect sentiment regression (DimABSA): ``(aspect, va)``.

    The unit is the aspect; ``va`` is a valence-arousal rating on a 1-9 scale, written ``"7.50#6.25"``.
    Ratings of matched units are compared with RMSE, interval alpha, correlation and continuous F1.
    """
    return _dimensional("dimasr", ("aspect", "va"), ("aspect",), **kw)


def dimaste(**kw) -> Scheme:
    """
    Dimensional aspect sentiment triplet extraction (DimABSA): ``(aspect, opinion, va)``.

    The unit is the pair of aspect and opinion spans; ``va`` is the valence-arousal rating. Continuous F1
    between two annotators is the cF1 of DimABSA with one of them as the gold standard.

    Examples
    --------
    >>> a = [("pizza", "great", "7.50#6.25")]
    >>> b = [("pizza", "great", "7.00#6.25")]
    >>> from agreemint import Agreement
    >>> m = Agreement({"A": {"s1": a}, "B": {"s1": b}}, dimaste(), bootstrap=0).pair("A", "B")
    >>> m.detection_f1, m.va_rmse, round(m.continuous_f1, 4)
    (1.0, 0.5, 0.9558)
    """
    return _dimensional("dimaste", ("aspect", "opinion", "va"), ("aspect", "opinion"), **kw)


def dimasqp(**kw) -> Scheme:
    """
    Dimensional aspect sentiment quadruplet prediction (DimABSA): ``(aspect, category, opinion, va)``.

    The unit is the aspect span, category and opinion span; ``va`` is the valence-arousal rating.
    """
    return _dimensional("dimasqp", ("aspect", "category", "opinion", "va"), ("aspect", "opinion"), **kw)

PRESETS = {
    "labels": labels, "multilabel": multilabel, "spans": spans, "ner": spans, "relations": relations,
    "re": relations, "acsa": acsa, "acd": acd, "atsa": atsa, "ate": ate, "ote": ote, "aope": aope,
    "towe": aope, "aste": aste, "tasd": tasd, "asqp": asqp, "acos": acos,
    "dimasr": dimasr, "dimaste": dimaste, "dimasqp": dimasqp,
}


def resolve_scheme(scheme) -> Scheme:
    """A `Scheme` from a scheme, a preset name such as ``"aste"``, or None (single labels)."""
    if scheme is None:
        return labels()
    if isinstance(scheme, Scheme):
        return scheme
    if isinstance(scheme, str):
        try:
            return PRESETS[scheme.lower()]()
        except KeyError:
            raise errors.unknown_name("scheme", scheme, PRESETS) from None
    raise errors.bad_scheme_type()
