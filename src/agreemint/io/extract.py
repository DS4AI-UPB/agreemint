"""Extracting the field values of one unit from a record (internal)."""
from __future__ import annotations

from collections.abc import Hashable, Mapping

from .. import errors
from .collect import add_path
from .paths import get, keys_of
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


def _offset_key(keys: list, names: list, suffixes) -> str | None:
    return next((f"{name}{s}" for name in names for s in suffixes if f"{name}{s}" in keys), None)


class Extractor:
    """
    Builds one unit (a dict of field values) from one record or unit element.

    ``fields`` maps scheme fields to a path, a function, or a ``(text, start, end)`` triple of
    paths for spans. The fields it does not map are found by `Scheme.resolve_keys` in the keys of each unit,
    the field's own name first and then its aliases, and span fields also pick up ``<name>_start``/``<name>_end``
    style offsets; units with the same keys share one lookup, so that records which leave out empty fields
    (as JSON often does) are read field by field. `mapping` says where each field was read from and ``notes``
    holds the notes of the lookups. A raw extractor returns elements as they are (positional tuple, dict or
    value), recoded field by field when ``recode`` is given. Span text missing from the file is cut out of the
    item text at ``text_path`` when offsets allow it; span text that differs from the item text at its offsets is
    recorded in ``mismatches``.
    """

    def __init__(self, scheme, fields, recode, text_path, *, raw: bool = False):
        self.scheme = scheme
        self.recode = _Recoder(recode)
        self.text_path = text_path
        self.mismatches: list = []
        self.notes: list = []
        # Without a scheme or paths, there is nothing to look for: elements are kept as they are.
        self.raw = raw or (scheme is None and fields is None)
        # A span given as a list of paths is the same as a tuple; lists in the mapping mean several names.
        self.given = {f: tuple(spec) if isinstance(spec, list) else spec for f, spec in (fields or {}).items()}
        if scheme is not None:
            unknown = [f for f in self.given if f not in scheme.fields]
            if unknown:
                raise errors.fields_not_in_scheme("fields", unknown, scheme.fields)
        complete = scheme is None or all(f in self.given for f in scheme.fields)
        self.fields = None if raw else (dict(self.given) if complete else None)
        self._lookups: dict = {}                      # {keys of a unit: the paths found for them}
        self._found: dict = {}

    @classmethod
    def raw(cls, scheme=None, recode=None, text_path=None) -> Extractor:
        """An extractor that returns elements as they are (only recoded)."""
        return cls(scheme, None, recode, text_path, raw=True)

    @property
    def mapping(self) -> dict:
        """``{field: path}``: the paths given or found, a list of paths for a field that units name differently."""
        return dict(self.fields) if self.fields is not None else dict(self._found)

    def __call__(self, unit, record=None):
        if self.raw:
            return self._recoded(unit)
        fields = self.fields if self.fields is not None else self._paths_of(unit)
        return {f: self.recode(f, self._value(f, spec, unit, record)) for f, spec in fields.items()}

    def _paths_of(self, unit) -> dict:
        keys = keys_of(unit)
        lookup = frozenset(keys)
        if lookup not in self._lookups:
            paths, notes = self._resolve(keys)
            self._lookups[lookup] = paths
            for f, path in paths.items():
                add_path(self._found, f, path)
            self.notes += [n for n in notes if n not in self.notes]
        return self._lookups[lookup]

    def _resolve(self, keys: list) -> tuple[dict, list[str]]:
        """The paths of the fields, given or found among ``keys`` (see `Scheme.resolve_keys`), and the notes."""
        taken = {part for spec in self.given.values()
                 for part in (spec if isinstance(spec, (list, tuple)) else (spec,)) if isinstance(part, str)}
        found, notes = self.scheme.resolve_keys(k for k in keys if k not in taken)
        out = {}
        for f in self.scheme.fields:
            if f in self.given:
                out[f] = self.given[f]
            elif f in self.scheme.spans:
                names = [found[f], f] if f in found else [f]
                start = _offset_key(keys, names, START_SUFFIXES)
                end = _offset_key(keys, names, END_SUFFIXES)
                if start is not None and end is not None:
                    out[f] = (found.get(f), start, end)
                elif f in found:
                    out[f] = found[f]
            elif f in found:
                out[f] = found[f]
        return out, notes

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

