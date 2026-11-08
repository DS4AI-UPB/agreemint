"""
Units: what a scheme turns one item's annotation into.

A unit is identified by the values of the scheme's identity fields (span keys for span fields) and
carries the set of labels the annotator gave it, its spans and its attribute values. Each annotated tuple is also
kept as a `Row`, with the key of every field after orientation, for the measures that match units on other fields
(`agreemint.matching`).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from .utils import sort_key

__all__ = ["Unit", "Row", "ItemUnits", "UnitsBuilder", "PRESENT", "UNLABELED", "ARGUMENT"]

PRESENT = "present"
UNLABELED = "<unlabeled>"
FORWARD, REVERSE = "fwd", "rev"
DIRECTION_SUFFIXES = (f":{FORWARD}", f":{REVERSE}")
#: The field of value-set F1 that holds both arguments of a symmetric relation, whichever position they were in.
ARGUMENT = "argument"


def strip_direction(label):
    """Remove the direction suffix (``:fwd`` or ``:rev``) that relation labels carry."""
    if isinstance(label, str) and label.endswith(DIRECTION_SUFFIXES):
        return label.rsplit(":", 1)[0]
    return label


def direction_of(label):
    """The direction suffix of a relation label (``"fwd"`` or ``"rev"``), or None for a label without one."""
    if isinstance(label, str) and label.endswith(DIRECTION_SUFFIXES):
        return label.rsplit(":", 1)[1]
    return None


@dataclass
class Unit:
    """
    One unit of one annotator in one item.

    Attributes
    ----------
    identity : tuple
        Key values of the identity fields.
    classes : set
        Labels given to the unit (several labels are joined into one, see `cls`).
    spans : tuple
        The `Span` objects of the identity's span fields.
    attributes : dict
        ``{attribute: set of values}``.
    """
    identity: tuple
    classes: set = field(default_factory=set)
    spans: tuple = ()
    attributes: dict = field(default_factory=dict)
    ratings: list = field(default_factory=list)

    @property
    def cls(self):
        """The unit's label; several labels for one unit are joined as ``"a|b"`` so none is lost."""
        if len(self.classes) == 1:
            return next(iter(self.classes))
        return "|".join(sorted(map(str, self.classes)))

    @property
    def has_span(self) -> bool:
        """Whether the unit has at least one explicit (non-implicit) span."""
        return any(s is not None for s in self.spans)

    @property
    def rating(self) -> tuple | None:
        """The unit's rating (one value per dimension); the mean if the annotator rated the unit more than once."""
        if not self.ratings:
            return None
        return tuple(sum(values) / len(values) for values in zip(*self.ratings))

    def undirected_classes(self) -> set:
        """The labels without their direction suffixes."""
        return {strip_direction(c) for c in self.classes}

    def freeze(self) -> None:
        """Make the label and attribute sets immutable once the item is complete."""
        self.classes = frozenset(self.classes)
        self.attributes = {a: frozenset(v) for a, v in self.attributes.items()}


@dataclass(frozen=True)
class Row:
    """
    One annotated tuple after orientation.

    Attributes
    ----------
    keys : tuple
        The comparison key of every field of the scheme, in the order of its fields: the span key of a span field
        (None for an implicit span), the normalized value of the others. Relation arguments are oriented: a symmetric
        relation type has them in a canonical order, a directed type in the order written (after inverse types are
        turned around).
    spans : tuple
        The `Span` of each span field, in the same order (None elsewhere).
    unit : tuple
        The identity of the unit the tuple belongs to (the unordered argument pair for relations).
    label : hashable
        The label of the tuple as units carry it (with its direction for directed relations).
    aligned : tuple
        The keys in the order of the unit's arguments, so that matched units compare each argument (and its type)
        with the same argument of the other unit; the same as ``keys`` except for relations.
    """
    keys: tuple
    spans: tuple
    unit: tuple
    label: object
    aligned: tuple = ()


@dataclass
class ItemUnits:
    """
    The units of one annotator in one item.

    Attributes
    ----------
    units : dict
        ``{identity: Unit}``.
    elements : dict
        ``{field: frozenset of values}``, for value-set F1.
    tuples : frozenset
        ``(identity, label)`` pairs, for exact-tuple F1.
    rows : tuple
        The annotated tuples as `Row` objects, in the order given.
    """
    units: dict
    elements: dict
    tuples: frozenset
    rows: tuple = ()


class UnitsBuilder:
    """Builds the `ItemUnits` of one item, row by row."""
    def __init__(self, scheme, span_modes: Mapping[str, str], canonical: Mapping | None = None):
        self.scheme = scheme
        self.span_modes = span_modes
        self.canonical = canonical or {}
        self.value_sets = scheme.value_set_groups
        self.units: dict = {}
        self.elements: dict = {}
        self.tuples: set = set()
        self.rows: list = []

    def add_all(self, rows: Sequence[dict]) -> ItemUnits:
        """Add every row and return the finished `ItemUnits`."""
        for row in rows:
            self.add(row)
        return self.build()

    def add(self, row: dict) -> None:
        """Add one normalized row (one annotated tuple)."""
        scheme = self.scheme
        fields, relations = scheme.fields, bool(scheme.symmetric)
        keys = {f: self._key(f, row.get(f)) for f in fields}
        values = dict(row) if relations else row
        # Orientation comes before every measure: inverse relation types are turned around and symmetric types put
        # in a canonical order, so that the rows, the values per field and the units all see the same arguments.
        if relations:
            self._orient_row(keys, values)
        oriented = tuple([keys[f] for f in fields])
        spans = tuple([values.get(f) if f in scheme.spans else None for f in fields])
        self._record_elements(keys)
        direction = self._orient(keys, values) if relations else None
        aligned = tuple([keys[f] for f in fields]) if relations else oriented
        identity = tuple([keys[f] for f in scheme.identity])
        label = self._label(keys, direction)
        unit = self.units.get(identity) or self._new_unit(identity, values)
        unit.classes.add(label)
        for a in scheme.attributes:
            if keys[a] is not None:
                unit.attributes[a].add(keys[a])
        if scheme.rating is not None and keys[scheme.rating] is not None:
            unit.ratings.append(keys[scheme.rating])
        self.tuples.add((identity, label))
        self.rows.append(Row(oriented, spans, identity, label, aligned))

    def build(self) -> ItemUnits:
        """Freeze the units and return the `ItemUnits`."""
        for unit in self.units.values():
            unit.freeze()
        elements = {f: frozenset(v) for f, v in self.elements.items()}
        return ItemUnits(self.units, elements, frozenset(self.tuples), tuple(self.rows))

    def _key(self, f, v):
        if f not in self.scheme.spans:
            return v
        if v is None:
            return None
        key = v.key(self.span_modes[f], normalize=self.scheme.normalize_text)
        return self.canonical.get((f, key), key)

    def _record_elements(self, keys: dict) -> None:
        spans = self.scheme.spans
        for f, group in self.value_sets.items():
            for g in group:
                if keys[g] is not None or g in spans:
                    self.elements.setdefault(f, set()).add(keys[g])

    def _swap_arguments(self, keys: dict, values: dict) -> None:
        first, second = self.scheme.symmetric
        for x, y in zip(first, second):
            keys[x], keys[y] = keys[y], keys[x]
            values[x], values[y] = values[y], values[x]

    def _orient_row(self, keys: dict, values: dict) -> None:
        scheme = self.scheme
        if not scheme.symmetric or scheme.label is None:
            return
        label = keys[scheme.label]
        inverse = scheme.inverses.get(label)
        if inverse is not None:
            # (X, has_part, Y) is (Y, part_of, X): one type of each inverse pair, with its arguments turned around.
            self._swap_arguments(keys, values)
            keys[scheme.label] = values[scheme.label] = inverse
        if not scheme.is_directed(keys[scheme.label]):
            first, second = scheme.symmetric
            if sort_key(keys[first[0]]) > sort_key(keys[second[0]]):
                self._swap_arguments(keys, values)

    # Units of relations are the unordered pair of arguments: put them in a fixed order (so that A-B and B-A are the
    # same unit) and return the direction of the oriented order, which goes into the label.
    def _orient(self, keys: dict, values: dict):
        if not self.scheme.symmetric:
            return None
        first, second = self.scheme.symmetric
        if sort_key(keys[first[0]]) > sort_key(keys[second[0]]):
            self._swap_arguments(keys, values)
            return REVERSE
        if keys[first[0]] != keys[second[0]]:
            return FORWARD
        return None

    def _label(self, keys: dict, direction):
        scheme = self.scheme
        if scheme.label is None:
            return PRESENT
        label = keys[scheme.label]
        if label is None:
            return UNLABELED
        if direction and scheme.is_directed(label):
            return f"{label}:{direction}"
        return label

    def _new_unit(self, identity: tuple, values: dict) -> Unit:
        scheme = self.scheme
        spans = tuple(values.get(f) for f in scheme.identity if f in scheme.spans)
        unit = Unit(identity, set(), spans, {a: set() for a in scheme.attributes})
        self.units[identity] = unit
        return unit
