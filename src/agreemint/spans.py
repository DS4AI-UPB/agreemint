from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from . import errors
from .utils import first_present, fold_case, is_int, squash_spaces

__all__ = ["Span", "to_span", "NULL_STRINGS"]

NULL_STRINGS = {"", "null", "none", "nan"}
TEXT_KEYS = ("text", "term", "span", "mention", "value", "phrase")
START_KEYS = ("start", "from", "begin", "start_char", "start_offset")
END_KEYS = ("end", "to", "end_char", "end_offset")


def normalize_text(s, case_sensitive: bool) -> str:
    return fold_case(squash_spaces(s), case_sensitive)


def is_null_text(text) -> bool:
    return str(text).strip().lower() in NULL_STRINGS


@dataclass(frozen=True)
class Span:
    text: str | None = None
    start: int | None = None
    end: int | None = None

    @property
    def has_offsets(self) -> bool:
        return self.start is not None and self.end is not None

    def key(self, mode: str, case_sensitive: bool = False):
        if mode == "offsets":
            if not self.has_offsets:
                raise errors.span_without_offsets(self.text)
            return (self.start, self.end)
        if self.text is None:
            raise errors.span_without_text(self.start, self.end)
        return normalize_text(self.text, case_sensitive)

    def overlaps(self, other: Span, mode: str, case_sensitive: bool = False) -> bool:
        if mode == "offsets":
            return self.start < other.end and other.start < self.end
        mine = set(normalize_text(self.text, case_sensitive).split())
        return bool(mine & set(normalize_text(other.text, case_sensitive).split()))

    def __str__(self):
        if self.text is not None and self.has_offsets:
            return f"{self.text}[{self.start},{self.end}]"
        return self.text if self.text is not None else f"[{self.start},{self.end}]"


def to_span(value) -> Span | None:
    if value is None or isinstance(value, Span):
        return value
    if isinstance(value, str):
        return None if is_null_text(value) else Span(text=value.strip())
    if isinstance(value, Mapping):
        return _from_mapping(value)
    if isinstance(value, (list, tuple)):
        return _from_sequence(value)
    raise errors.unreadable_span(value)


def _from_mapping(value: Mapping) -> Span | None:
    return _make_span(first_present(value, TEXT_KEYS), first_present(value, START_KEYS),
                      first_present(value, END_KEYS), value)


def _from_sequence(value):
    if len(value) == 2 and all(is_int(v) for v in value):
        return _make_span(None, value[0], value[1], value)
    if len(value) == 3 and (value[0] is None or isinstance(value[0], str)) and is_int(value[1]) and is_int(value[2]):
        return _make_span(value[0], value[1], value[2], value)
    raise errors.unreadable_span(value)


def _offsets(start, end, raw) -> tuple[int | None, int | None]:
    if (start is None) != (end is None):
        raise errors.half_open_span(raw)
    if start is None:
        return None, None
    start, end = int(start), int(end)
    if start < 0 or end < 0:
        return None, None
    if end < start:
        raise errors.reversed_span(raw)
    return start, end


def _make_span(text, start, end, raw) -> Span | None:
    if text is not None and is_null_text(text):
        return None
    start, end = _offsets(start, end, raw)
    if text is None and start is None:
        return None
    return Span(None if text is None else str(text).strip(), start, end)
