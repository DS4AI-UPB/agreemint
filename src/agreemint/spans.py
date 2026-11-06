"""Text spans: their normalized form, how they are compared and how they are read from many shapes."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from . import errors
from .utils import first_present, fold_case, is_int, squash_spaces

__all__ = ["Span", "to_span", "NULL_STRINGS"]

#: Strings that stand for an empty value (used for ratings and whole cells).
NULL_STRINGS = {"", "null", "none", "nan"}
NULL_SPAN_STRINGS = {"", "null"}
TEXT_KEYS = ("text", "term", "span", "mention", "value", "phrase")
START_KEYS = ("start", "from", "begin", "start_char", "start_offset")
END_KEYS = ("end", "to", "end_char", "end_offset")


def normalize_text(s, case_sensitive: bool) -> str:
    """Collapse whitespace and, unless ``case_sensitive``, fold case."""
    return fold_case(squash_spaces(s), case_sensitive)


def is_null_text(text) -> bool:
    """Whether a string stands for an implicit (empty) span: ``""`` or ``"NULL"``."""
    return str(text).strip().lower() in NULL_SPAN_STRINGS


def _token_overlap(x: list, y: list) -> int:
    """
    Number of tokens two spans share if they can overlap in the text: one token sequence inside the other, or the
    end of one equal to the start of the other. Spans that only share a token elsewhere ("the pizza" and "the
    service") cannot overlap and give 0.
    """
    short, long_ = (x, y) if len(x) <= len(y) else (y, x)
    n = len(short)
    if any(long_[i:i + n] == short for i in range(len(long_) - n + 1)):
        return n
    for k in range(n - 1, 0, -1):
        if x[-k:] == y[:k] or y[-k:] == x[:k]:
            return k
    return 0


@dataclass(frozen=True)
class Span:
    """
    A text span: its text, its character offsets, or both.

    Parameters
    ----------
    text : str, optional
        The span text.
    start, end : int, optional
        Character offsets, end exclusive.

    Examples
    --------
    >>> s = Span("pizza", 4, 9)
    >>> s.has_offsets, str(s)
    (True, 'pizza[4,9]')
    """
    text: str | None = None
    start: int | None = None
    end: int | None = None

    @property
    def has_offsets(self) -> bool:
        """Whether both offsets are known."""
        return self.start is not None and self.end is not None

    def key(self, mode: str, case_sensitive: bool = False):
        """
        The value used to compare spans: ``(start, end)`` in ``"offsets"`` mode, the normalized text in
        ``"text"`` mode.
        """
        if mode == "offsets":
            if not self.has_offsets:
                raise errors.span_without_offsets(self.text)
            return (self.start, self.end)
        if self.text is None:
            raise errors.span_without_text(self.start, self.end)
        return normalize_text(self.text, case_sensitive)

    def overlaps(self, other: Span, mode: str, case_sensitive: bool = False, min_overlap: float = 0.0) -> bool:
        """
        Whether two spans overlap enough to match leniently.

        Parameters
        ----------
        other : Span
            The other span.
        mode : {"offsets", "text"}
            Compare character ranges or, without offsets, the (normalized) token sequences: the spans
            overlap if one is inside the other or the end of one is the start of the other.
        case_sensitive : bool
            For text mode.
        min_overlap : float
            0 (default): any overlap. Otherwise the intersection over union of the two character ranges
            (or token sets) must be at least this value.

        Returns
        -------
        bool

        Examples
        --------
        >>> Span("the pizza", 0, 9).overlaps(Span("pizza", 4, 9), "offsets")
        True
        >>> Span("the pizza", 0, 9).overlaps(Span("pizza", 4, 9), "offsets", min_overlap=0.6)
        False
        >>> Span("the pizza").overlaps(Span("pizza"), "text")
        True
        >>> Span("the pizza").overlaps(Span("the service"), "text")
        False
        """
        if mode == "offsets":
            if (self.start, self.end) == (other.start, other.end):
                return True  # the same range, even an empty one
            if not (self.start < other.end and other.start < self.end):
                return False
            if not min_overlap:
                return True
            # Overlap as intersection over union of the two character ranges.
            shared = min(self.end, other.end) - max(self.start, other.start)
            covered = max(self.end, other.end) - min(self.start, other.start)
            return covered > 0 and shared / covered >= min_overlap
        mine = normalize_text(self.text, case_sensitive).split()
        theirs = normalize_text(other.text, case_sensitive).split()
        shared = _token_overlap(mine, theirs)
        if not shared:
            return False
        # Without offsets, overlap is measured in tokens: shared tokens over the tokens of both spans together.
        return not min_overlap or shared / (len(mine) + len(theirs) - shared) >= min_overlap

    def __str__(self):
        if self.text is not None and self.has_offsets:
            return f"{self.text}[{self.start},{self.end}]"
        return self.text if self.text is not None else f"[{self.start},{self.end}]"


def to_span(value) -> Span | None:
    """
    Read a span from a string, a ``(start, end)`` or ``(text, start, end)`` tuple, a dict with keys
    such as ``text``/``start``/``end``, or a `Span`.

    Returns
    -------
    Span or None
        ``None`` for an implicit span (empty, ``"NULL"``, or negative offsets).

    Examples
    --------
    >>> to_span({"text": "pizza", "start": 4, "end": 9})
    Span(text='pizza', start=4, end=9)
    >>> to_span("NULL") is None
    True
    """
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
        if str(text).strip():
            return None  # "NULL": an implicit span
        # Empty text: a span given by its offsets alone, if they have positive width; implicit otherwise.
        try:
            start, end = _offsets(start, end, raw)
        except errors.SpanError:
            return None
        return Span(None, start, end) if start is not None and end > start else None
    start, end = _offsets(start, end, raw)
    if text is None and start is None:
        return None
    return Span(None if text is None else str(text).strip(), start, end)
