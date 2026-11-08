"""Collecting what was read into ``{annotator: {item: annotation}}`` (internal)."""
from __future__ import annotations

from collections.abc import Hashable, Mapping

from .. import errors
from ..utils import unique
from .values import is_empty_unit

__all__ = ["Collector", "MISSING_MODES", "DUPLICATE_MODES"]

MISSING_MODES = ("empty", "skip")
#: What to do with an annotator's second, different annotation of an item: merge the units, keep the first or
#: the last annotation, or raise an error.
DUPLICATE_MODES = ("merge", "first", "last", "error")


class Collector:
    """Accumulates annotations by annotator and item, merging units of the same item."""
    def __init__(self, missing: str, duplicates: str = "merge"):
        self.missing = missing
        self.duplicates = duplicates
        self.out: dict = {}
        self.merged = 0
        self.mismatches: list = []

    def bucket(self, annotator) -> dict:
        """The ``{item: annotation}`` dict of one annotator."""
        return self.out.setdefault(str(annotator), {})

    def add(self, annotator, item, annotation, single: bool = False) -> None:
        """Add a whole annotation; an empty one means finished (or is skipped with missing='skip')."""
        bucket = self.bucket(annotator)
        if annotation is None and single:
            return
        if annotation is None or (isinstance(annotation, list) and not annotation):
            if self.missing == "skip":
                return
            annotation = []
        if item in bucket and bucket[item] != annotation:
            if self.duplicates == "first":
                return
            if self.duplicates == "merge" and isinstance(bucket[item], list) and isinstance(annotation, list):
                bucket[item].extend(annotation)
                self.merged += 1
                return
            if self.duplicates != "last":
                raise errors.item_labelled_twice(annotator, item, bucket[item], annotation)
        bucket[item] = annotation

    def add_all(self, annotator, annotations: Mapping) -> None:
        """Add ``{item: annotation}`` for one annotator."""
        for item, annotation in annotations.items():
            self.add(annotator, item, annotation)

    def add_unit(self, annotator, item, unit) -> None:
        """Add one unit to an item's annotation."""
        bucket = self.bucket(annotator)
        if not is_empty_unit(unit):
            bucket.setdefault(item, []).append(unit)
        elif self.missing == "empty":
            bucket.setdefault(item, [])


def _label(unit):
    label = next(iter(unit.values())) if isinstance(unit, Mapping) else unit
    if not isinstance(label, Hashable):
        raise errors.single_label_expected(label)
    return label


def units_annotation(units, single: bool, extract, record):
    """The annotation built from a list of units (a single label for single-label schemes)."""
    if units is None:
        return None
    extracted = [u for u in (extract(u, record) for u in units) if not is_empty_unit(u)]
    if not single:
        return extracted
    values = unique(_label(u) for u in extracted)
    if len(values) > 1:
        raise errors.several_labels(values)
    return values[0] if values else None


def cell_annotation(value, single: bool, cell, extract, record):
    """The annotation read from one cell that holds it as text."""
    if value is None:
        return None
    if single:
        return extract.label(value)
    units = value if isinstance(value, list) else cell(value)
    return [extract(u, record) for u in units] if units is not None else None
