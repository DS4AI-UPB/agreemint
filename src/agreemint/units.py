"""
Units: what a scheme turns one item's annotation into.

A unit is identified by the values of the scheme's identity fields (span keys for span fields) and
carries the set of labels the annotator gave it, its spans and its attribute values.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from .utils import sort_key

__all__ = ["Unit", "ItemUnits", "UnitsBuilder", "PRESENT", "UNLABELED"]

PRESENT = "present"
UNLABELED = "<unlabeled>"
FORWARD, REVERSE = "fwd", "rev"
DIRECTION_SUFFIXES = (f":{FORWARD}", f":{REVERSE}")


def strip_direction(label):
    """Remove the direction suffix (``:fwd`` or ``:rev``) that relation labels carry."""
    if isinstance(label, str) and label.endswith(DIRECTION_SUFFIXES):
        return label.rsplit(":", 1)[0]
    return label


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


@dataclass
class ItemUnits:
    """
    The units of one annotator in one item.

    Attributes
    ----------
    units : dict
        ``{identity: Unit}``.
    elements : dict
        ``{field: frozenset of values}``, for element F1.
    tuples : frozenset
        ``(identity, label)`` pairs, for exact-tuple F1.
    """
    units: dict
    elements: dict
    tuples: frozenset


class UnitsBuilder:
    """Builds the `ItemUnits` of one item, row by row."""
    def __init__(self, scheme, span_modes: Mapping[str, str]):
        self.scheme = scheme
        self.span_modes = span_modes
        self.units: dict = {}
        self.elements: dict = {}
        self.tuples: set = set()

    def add_all(self, rows: Sequence[dict]) -> ItemUnits:
        """Add every row and return the finished `ItemUnits`."""
        for row in rows:
            self.add(row)
        return self.build()

    def add(self, row: dict) -> None:
        """Add one normalized row (one annotated tuple)."""
        scheme = self.scheme
        keys = {f: self._key(f, row.get(f)) for f in scheme.fields}
        values = dict(row)
        self._record_elements(keys)
        direction = self._orient(keys, values)
        identity = tuple(keys[f] for f in scheme.identity)
        label = self._label(keys, direction)
        unit = self.units.get(identity) or self._new_unit(identity, values)
        unit.classes.add(label)
        for a in scheme.attributes:
            if keys[a] is not None:
                unit.attributes[a].add(keys[a])
        if scheme.rating is not None and keys[scheme.rating] is not None:
            unit.ratings.append(keys[scheme.rating])
        self.tuples.add((identity, label))

    def build(self) -> ItemUnits:
        """Freeze the units and return the `ItemUnits`."""
        for unit in self.units.values():
            unit.freeze()
        elements = {f: frozenset(v) for f, v in self.elements.items()}
        return ItemUnits(self.units, elements, frozenset(self.tuples))

    def _key(self, f, v):
        if f not in self.scheme.spans:
            return v
        return None if v is None else v.key(self.span_modes[f], self.scheme.case_sensitive)

    def _record_elements(self, keys: dict) -> None:
        for f in self.scheme.compared_fields:
            if keys[f] is not None or f in self.scheme.spans:
                self.elements.setdefault(f, set()).add(keys[f])

    # For relations, put the two arguments in a fixed order (so that A-B and B-A are the same unit) and return
    # the direction of the original order, which goes into the label.
    def _orient(self, keys: dict, values: dict):
        if not self.scheme.symmetric:
            return None
        first, second = self.scheme.symmetric
        if sort_key(keys[first[0]]) > sort_key(keys[second[0]]):
            for x, y in zip(first, second):
                keys[x], keys[y] = keys[y], keys[x]
                values[x], values[y] = values[y], values[x]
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
        if direction and scheme.directed and label not in scheme.undirected_labels:
            return f"{label}:{direction}"
        return label

    def _new_unit(self, identity: tuple, values: dict) -> Unit:
        scheme = self.scheme
        spans = tuple(values.get(f) for f in scheme.identity if f in scheme.spans)
        unit = Unit(identity, set(), spans, {a: set() for a in scheme.attributes})
        self.units[identity] = unit
        return unit
