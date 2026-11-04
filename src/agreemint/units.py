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
    if isinstance(label, str) and label.endswith(DIRECTION_SUFFIXES):
        return label.rsplit(":", 1)[0]
    return label


@dataclass
class Unit:
    identity: tuple
    classes: set = field(default_factory=set)
    spans: tuple = ()
    attributes: dict = field(default_factory=dict)

    @property
    def cls(self):
        if len(self.classes) == 1:
            return next(iter(self.classes))
        return "|".join(sorted(map(str, self.classes)))

    @property
    def has_span(self) -> bool:
        return any(s is not None for s in self.spans)

    def undirected_classes(self) -> set:
        return {strip_direction(c) for c in self.classes}

    def freeze(self) -> None:
        self.classes = frozenset(self.classes)
        self.attributes = {a: frozenset(v) for a, v in self.attributes.items()}


@dataclass
class ItemUnits:
    units: dict
    elements: dict
    tuples: frozenset


class UnitsBuilder:
    def __init__(self, scheme, span_modes: Mapping[str, str]):
        self.scheme = scheme
        self.span_modes = span_modes
        self.units: dict = {}
        self.elements: dict = {}
        self.tuples: set = set()

    def add_all(self, rows: Sequence[dict]) -> ItemUnits:
        for row in rows:
            self.add(row)
        return self.build()

    def add(self, row: dict) -> None:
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
        self.tuples.add((identity, label))

    def build(self) -> ItemUnits:
        for unit in self.units.values():
            unit.freeze()
        elements = {f: frozenset(v) for f, v in self.elements.items()}
        return ItemUnits(self.units, elements, frozenset(self.tuples))

    def _key(self, f, v):
        if f not in self.scheme.spans:
            return v
        return None if v is None else v.key(self.span_modes[f], self.scheme.case_sensitive)

    def _record_elements(self, keys: dict) -> None:
        for f in self.scheme.fields:
            if keys[f] is not None or f in self.scheme.spans:
                self.elements.setdefault(f, set()).add(keys[f])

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
