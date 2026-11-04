from __future__ import annotations

from collections.abc import Mapping

from .. import errors
from ..utils import unique
from .values import is_empty_unit

__all__ = ["Collector", "MISSING_MODES"]

MISSING_MODES = ("empty", "skip")


class Collector:
    def __init__(self, missing: str):
        self.missing = missing
        self.out: dict = {}

    def bucket(self, annotator) -> dict:
        return self.out.setdefault(str(annotator), {})

    def add(self, annotator, item, annotation, single: bool = False) -> None:
        bucket = self.bucket(annotator)
        if annotation is None and single:
            return
        if annotation is None or (isinstance(annotation, list) and not annotation):
            if self.missing == "skip":
                return
            annotation = []
        if item in bucket and bucket[item] != annotation:
            if isinstance(bucket[item], list) and isinstance(annotation, list):
                bucket[item].extend(annotation)
                return
            raise errors.item_labelled_twice(annotator, item, bucket[item], annotation)
        bucket[item] = annotation

    def add_all(self, annotator, annotations: Mapping) -> None:
        for item, annotation in annotations.items():
            self.add(annotator, item, annotation)

    def add_unit(self, annotator, item, unit) -> None:
        bucket = self.bucket(annotator)
        if not is_empty_unit(unit):
            bucket.setdefault(item, []).append(unit)
        elif self.missing == "empty":
            bucket.setdefault(item, [])


def units_annotation(units, single: bool, extract, record):
    if units is None:
        return None
    extracted = [u for u in (extract(u, record) for u in units) if not is_empty_unit(u)]
    if not single:
        return extracted
    values = unique(next(iter(u.values())) if isinstance(u, Mapping) else u for u in extracted)
    if len(values) > 1:
        raise errors.several_labels(values)
    return values[0] if values else None


def cell_annotation(value, single: bool, cell, extract, record):
    if value is None:
        return None
    if single:
        return extract.label(value)
    units = value if isinstance(value, list) else cell(value)
    return [extract(u, record) for u in units] if units is not None else None
