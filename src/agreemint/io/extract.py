"""Extracting the field values of one unit from a record (internal)."""
from __future__ import annotations

from collections.abc import Hashable, Mapping

from .. import errors
from .paths import get, has
from .values import clean, to_offset

__all__ = ["Extractor"]

START_SUFFIXES = ("_start", "_from", "_begin")
END_SUFFIXES = ("_end", "_to")


def _span_spec(spec):
    if isinstance(spec, Mapping):
        return spec.get("text"), spec.get("start"), spec.get("end")
    if isinstance(spec, (list, tuple)) and len(spec) == 3:
        return tuple(spec)
    return None


def _span_value(text, start, end):
    if text is None and start is None:
        return None
    return {"text": text, "start": start, "end": end}


def _fold(key):
    return key.lower() if isinstance(key, str) else key


def _squashed(text) -> str:
    return " ".join(str(text).split()).lower()


class _Recoder:
    def __init__(self, recode: Mapping | None):
        self.rules = {f: (r if callable(r) else {_fold(k): v for k, v in r.items()})
                      for f, r in (recode or {}).items() if r is not None}

    def __call__(self, field, value):
        rule = self.rules.get(field)
        if rule is None or value is None or not isinstance(value, Hashable):
            return value
        if callable(rule):
            return rule(value)
        return rule.get(_fold(value), value)


class Extractor:
    """
    Builds one unit (a dict of field values) from one record or unit element.

    ``fields`` maps each scheme field to a path, a function, or a ``(text, start, end)`` triple of
    paths for spans. Without ``fields`` the scheme's own field names are used, and span fields also
    pick up ``<field>_start``/``<field>_end`` style offsets. With neither, elements are returned as
    they are (positional tuple, dict or value), recoded field by field when ``recode`` is given.
    Span text missing from the file is cut out of the item text at ``text_path`` when offsets
    allow it; span text that differs from the item text at its offsets is recorded in ``mismatches``.
    """

    def __init__(self, scheme, fields, recode, text_path, *, raw: bool = False):
        self.scheme = scheme
        self.recode = _Recoder(recode)
        self.text_path = text_path
        self.mismatches: list = []
        self.auto = not raw and fields is None and scheme is not None
        if self.auto:
            fields = {f: f for f in scheme.fields}
        self.fields = dict(fields) if fields is not None and not raw else None
        if self.fields is not None and scheme is not None:
            unknown = [f for f in self.fields if f not in scheme.fields]
            if unknown:
                raise errors.fields_not_in_scheme("fields", unknown, scheme.fields)

    @classmethod
    def raw(cls, scheme=None, recode=None, text_path=None) -> Extractor:
        """An extractor that returns elements as they are (only recoded)."""
        return cls(scheme, None, recode, text_path, raw=True)

    def __call__(self, unit, record=None):
        if self.fields is None:
            return self._recoded(unit)
        return {f: self.recode(f, self._value(f, spec, unit, record)) for f, spec in self.fields.items()}

    def label(self, value):
        """Recode a bare label value."""
        return value if self.scheme is None else self.recode(self.scheme.fields[0], value)

    def _recoded(self, unit):
        if not self.recode.rules or self.scheme is None or unit is None:
            return unit
        return {f: self.recode(f, v) for f, v in self.scheme.row(unit).items()}

    def _value(self, field, spec, unit, record):
        triple = _span_spec(spec)
        if triple is not None:
            return self._explicit_span(field, triple, unit, record)
        if self.auto and field in self.scheme.spans:
            return self._auto_span(unit, field, record)
        return clean(get(unit, spec))

    def _explicit_span(self, field, triple, unit, record):
        text_path, start_path, end_path = triple
        text = clean(get(unit, text_path)) if text_path is not None else None
        start = to_offset(get(unit, start_path), field) if start_path is not None else None
        end = to_offset(get(unit, end_path), field) if end_path is not None else None
        if start is not None and record is not None:
            found = self._text_from_record(record, start, end)
            if text is None:
                text = found
            else:
                self._compare_text(field, text, start, end, found)
        return _span_value(text, start, end)

    def _compare_text(self, field, text, start, end, found):
        if found is not None and _squashed(found) != _squashed(text):
            self.mismatches.append((field, text, start, end, found))

    def _text_from_record(self, record, start, end):
        if self.text_path is None:
            return None
        full = get(record, self.text_path)
        if isinstance(full, str) and end is not None and 0 <= start <= end <= len(full):
            return full[start:end]
        return None

    @staticmethod
    def _first_offset(unit, field, suffixes):
        return next((get(unit, f"{field}{s}") for s in suffixes if has(unit, f"{field}{s}")), None)

    def _auto_span(self, unit, field, record):
        text = clean(get(unit, field))
        start = to_offset(self._first_offset(unit, field, START_SUFFIXES), field)
        end = to_offset(self._first_offset(unit, field, END_SUFFIXES), field)
        if start is None or end is None:
            return text
        if text is not None and record is not None:
            self._compare_text(field, text, start, end, self._text_from_record(record, start, end))
        return {"text": text, "start": start, "end": end}

