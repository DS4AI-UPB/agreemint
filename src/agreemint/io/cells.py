"""Reading a whole annotation from one text cell (internal)."""
from __future__ import annotations

import json
from collections.abc import Callable

from .. import errors
from .formats import parse_compact
from .values import MISSING

__all__ = ["CellReader"]

JSON_STARTS = ("[", "{")


class CellReader:
    """Reads a cell as JSON, a compact ABSA string, a separated list or a single value."""
    def __init__(self, parse: str | Callable | None, sep: str | None, scheme):
        self.parse = parse
        self.sep = sep
        self.scheme = scheme

    def __call__(self, value):
        if value is None:
            return None
        if not isinstance(value, str):
            return [value]
        if callable(self.parse):
            return self.parse(value)
        if isinstance(self.parse, str) and self.parse != "json":
            return self._fitted(parse_compact(self.parse, value))
        return self._read_text(value.strip())

    def _fitted(self, tuples: list[tuple]) -> list[tuple]:
        if self.scheme is None:
            return tuples
        size = len(self.scheme.fields)
        return [t[:size] if len(t) > size else t for t in tuples]

    def _read_text(self, s: str) -> list:
        # A cell is read as JSON when asked or when it looks like JSON, then split on the separator, and
        # otherwise taken as one value (which only makes sense for one-field schemes).
        if self.parse == "json" or s.startswith(JSON_STARTS):
            data = self._json(s)
            if data is not MISSING:
                return data if isinstance(data, list) else [data]
        if self.sep is not None:
            return [p.strip() for p in s.split(self.sep) if p.strip()]
        if self.scheme is not None and len(self.scheme.fields) > 1:
            raise errors.unreadable_cell(s, self.scheme.name)
        return [s]

    def _json(self, s: str):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            if self.parse == "json":
                raise errors.invalid_json_cell(s) from None
            return MISSING
