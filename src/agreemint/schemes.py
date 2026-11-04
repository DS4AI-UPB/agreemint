from __future__ import annotations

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
    "PRESETS", "PRESENT", "UNLABELED", "NULL_STRINGS", "to_span",
]

SPAN_KEYS = ("auto", "offsets", "text")


def _as_number(v):
    if not isinstance(v, str):
        return v
    try:
        number = float(v)
    except ValueError:
        return v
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
    aliases : alternative dict keys for fields, e.g. ``{"sentiment": "polarity"}``.
    defaults : value of a field left empty, e.g. ``{"implicit": False}`` for an unticked flag.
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
            self._set("order", tuple(self._norm(v) for v in self.order))
        if self.universe is not None:
            self._set("universe", self._normalized_universe())
        self._set("aliases", dict(self.aliases))
        self._set("defaults", dict(self.defaults))

    def _set(self, name, value):
        object.__setattr__(self, name, value)

    def _default_identity(self) -> tuple:
        return tuple(f for f in self.fields if f != self.label and f not in self.attributes)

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

    def _validate_options(self) -> None:
        check_choice("span_key", self.span_key, SPAN_KEYS)
        check_choice("level", self.level, LEVELS)
        if self.level != "nominal" and not self.single:
            raise errors.level_needs_single_label()
        if self.single and (len(self.fields) != 1 or self.label != self.fields[0]):
            raise errors.bad_single_label_scheme()

    def _checked_symmetric(self) -> tuple:
        first, second = (tuple(g) for g in self.symmetric)
        if len(first) != len(second) or first[0] not in self.spans or second[0] not in self.spans:
            raise errors.bad_symmetric_groups()
        return first, second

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
        return self.level in ("interval", "ratio") or bool(self.order and all(is_number(v) for v in self.order))

    @property
    def presence(self) -> bool:
        return self.label is None

    @property
    def closed(self) -> bool:
        return self.universe is not None

    @property
    def headline(self) -> str:
        return "f1" if (self.presence and not self.closed) else "cohen_kappa"

    @property
    def span_identity(self) -> list:
        return [f for f in self.identity if f in self.spans]

    @property
    def compared_fields(self) -> list:
        return [f for f in self.fields if f not in self.attributes]

    def with_(self, **changes) -> Scheme:
        return replace(self, **changes)

    def __repr__(self):
        parts = [f"identity={self.identity}", f"label={self.label!r}"]
        if self.attributes:
            parts.append(f"attributes={self.attributes}")
        if self.closed:
            parts.append(f"universe={len(self.universe)} units")
        return f"Scheme<{self.name}>({', '.join(parts)})"

    def _norm(self, v):
        if not isinstance(v, str):
            return v
        v = " ".join(v.split())
        return fold_case(v, self.case_sensitive) if v else None

    def rows(self, annotation) -> list[dict]:
        if self.single:
            if isinstance(annotation, (list, set, frozenset, Mapping)):
                raise errors.single_label_expected(annotation)
            return [{self.fields[0]: annotation}]
        if isinstance(annotation, (str, bytes, Mapping)) or not isinstance(annotation, Iterable):
            return [self.row(annotation)]
        return [self.row(e) for e in annotation]

    def row(self, element) -> dict:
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
        row = {self.aliases.get(k, k): v for k, v in element.items()}
        if any(f in row for f in self.fields):
            return {f: row.get(f) for f in self.fields}
        if len(self.fields) == 1:
            return {self.fields[0]: element}
        raise errors.no_scheme_fields(element, self.fields)

    def normalize(self, row: dict) -> dict:
        out = {f: (to_span(v) if f in self.spans else self._norm(v)) for f, v in row.items()}
        if self.single and self._numeric_labels:
            out = {f: _as_number(v) for f, v in out.items()}
        for f, default in self.defaults.items():
            value = out.get(f)
            if value is None:
                out[f] = default
            elif isinstance(default, bool):
                out[f] = as_flag(value)
        return out

    def units(self, rows: Sequence[dict], span_modes: Mapping[str, str]) -> ItemUnits:
        return UnitsBuilder(self, span_modes).add_all(rows)


COMMON_ALIASES = {"sentiment": "polarity", "aspect_term": "aspect", "target": "aspect",
                  "opinion_term": "opinion", "aspect_category": "category", "label": "type",
                  "entity_type": "type", "head_category": "head_type", "tail_category": "tail_type",
                  "relation_type": "relation", "subject": "head", "object": "tail"}


def _scheme(name, fields, **kw) -> Scheme:
    kw.setdefault("aliases", {k: v for k, v in COMMON_ALIASES.items() if v in fields and k not in fields})
    return Scheme(fields=tuple(fields), name=name, **kw)


def _frozen_or_none(values):
    return frozenset(values) if values is not None else None


def labels(*, level: str = "nominal", order: Sequence | None = None, case_sensitive: bool = False) -> Scheme:
    if order is not None and level == "nominal":
        level = "ordinal"
    return _scheme("labels", ("label",), label="label", single=True, level=level,
                   order=tuple(order) if order is not None else None, case_sensitive=case_sensitive)


def multilabel(labels: Iterable[Hashable] | None = None, **kw) -> Scheme:
    return _scheme("multilabel", ("label",), universe=_frozen_or_none(labels), **kw)


def spans(*, typed: bool = True, **kw) -> Scheme:
    if typed:
        return _scheme("spans", ("entity", "type"), label="type", spans=("entity",), **kw)
    return _scheme("spans", ("entity",), spans=("entity",), **kw)


def relations(*, directed: bool = True, argument_types: bool = True, undirected_labels: Iterable = (),
              **kw) -> Scheme:
    if argument_types:
        fields = ("head", "head_type", "relation", "tail", "tail_type")
        groups, attributes = (("head", "head_type"), ("tail", "tail_type")), ("head_type", "tail_type")
    else:
        fields, groups, attributes = ("head", "relation", "tail"), (("head",), ("tail",)), ()
    return _scheme("relations", fields, label="relation", spans=("head", "tail"), attributes=attributes,
                   symmetric=groups, identity=("head", "tail"), directed=directed,
                   undirected_labels=frozenset(undirected_labels), **kw)


def tuples(fields: Sequence[str], *, label: str | None = None, spans: Sequence[str] = (), **kw) -> Scheme:
    return _scheme(kw.pop("name", "tuples"), tuple(fields), label=label, spans=tuple(spans), **kw)


def acsa(categories: Iterable | None = None, *, implicit: bool = True, **kw) -> Scheme:
    fields = ("category", "polarity", "implicit") if implicit else ("category", "polarity")
    if implicit:
        kw.setdefault("defaults", {"implicit": False})
    return _scheme("acsa", fields, label="polarity", attributes=("implicit",) if implicit else (),
                   universe=_frozen_or_none(categories), **kw)


def acd(categories: Iterable | None = None, **kw) -> Scheme:
    return _scheme("acd", ("category",), universe=_frozen_or_none(categories), **kw)


def atsa(**kw) -> Scheme:
    return _scheme("atsa", ("aspect", "polarity"), label="polarity", spans=("aspect",), **kw)


def ate(**kw) -> Scheme:
    return _scheme("ate", ("aspect",), spans=("aspect",), **kw)


def ote(**kw) -> Scheme:
    return _scheme("ote", ("opinion",), spans=("opinion",), **kw)


def aope(**kw) -> Scheme:
    return _scheme("aope", ("aspect", "opinion"), spans=("aspect", "opinion"), **kw)


def aste(**kw) -> Scheme:
    return _scheme("aste", ("aspect", "opinion", "polarity"), label="polarity", spans=("aspect", "opinion"), **kw)


def tasd(**kw) -> Scheme:
    return _scheme("tasd", ("aspect", "category", "polarity"), label="polarity", spans=("aspect",), **kw)


def asqp(**kw) -> Scheme:
    return _scheme("asqp", ("aspect", "category", "polarity", "opinion"), label="polarity",
                   spans=("aspect", "opinion"), **kw)


acos = asqp

PRESETS = {
    "labels": labels, "multilabel": multilabel, "spans": spans, "ner": spans, "relations": relations,
    "re": relations, "acsa": acsa, "acd": acd, "atsa": atsa, "ate": ate, "ote": ote, "aope": aope,
    "towe": aope, "aste": aste, "tasd": tasd, "asqp": asqp, "acos": acos,
}


def resolve_scheme(scheme) -> Scheme:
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
