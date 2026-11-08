"""Text spans: their normalized form, how they are compared and how they are read from many shapes."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from . import errors
from .utils import first_present, fold_case, is_int, squash_spaces

__all__ = ["Span", "to_span", "NULL_STRINGS"]

#: Strings that stand for an empty rating.
NULL_STRINGS = {"", "null", "none", "nan"}
NULL_SPAN_STRINGS = {"", "null"}
TEXT_KEYS = ("text", "term", "span", "mention", "value", "phrase")
#: Keys of a span dict that hold its alternative spans.
ALTERNATIVE_KEYS = ("alternatives", "alternative", "alt")
START_KEYS = ("start", "from", "begin", "start_char", "start_offset")
END_KEYS = ("end", "to", "end_char", "end_offset")


def normalize_text(s, case_sensitive: bool) -> str:
    """Collapse whitespace and, unless ``case_sensitive``, fold case."""
    return fold_case(squash_spaces(s), case_sensitive)


def is_null_text(text) -> bool:
    """Whether a string stands for an implicit (empty) span: ``""`` or ``"NULL"``."""
    return str(text).strip().lower() in NULL_SPAN_STRINGS


#: Lenient matching of spans without offsets: one contains the other (default), or also the end of one is the start of
#: the other.
LENIENT_RULES = ("containment", "overlap")


def _token_overlap(x: list, y: list, rule: str = "containment") -> int:
    """
    Number of tokens two spans share if they can overlap in the text: one token sequence inside the other or, with
    ``rule="overlap"``, the end of one equal to the start of the other. Spans that only share a token elsewhere ("the
    pizza" and "the service") cannot overlap and give 0.
    """
    short, long_ = (x, y) if len(x) <= len(y) else (y, x)
    n = len(short)
    if any(long_[i:i + n] == short for i in range(len(long_) - n + 1)):
        return n
    if rule == "overlap":
        for k in range(n - 1, 0, -1):
            if x[-k:] == y[:k] or y[-k:] == x[:k]:
                return k
    return 0


@dataclass(frozen=True)
class Span:
    """
    A text span: its text, its character offsets, or both, and any alternative spans that are as valid.

    Parameters
    ----------
    text : str, optional
        The span text.
    start, end : int, optional
        Character offsets, end exclusive.
    alternatives : tuple of Span
        Other spans that are as acceptable ("the service" for "service"): two units match if any span of one matches
        any span of the other, since one gold span is often not enough (ZOOM IN-N-OUT 2024).

    Examples
    --------
    >>> s = Span("pizza", 4, 9)
    >>> s.has_offsets, str(s)
    (True, 'pizza[4,9]')
    >>> [str(v) for v in to_span({"text": "service", "alternatives": ["the service"]}).variants]
    ['service', 'the service']
    """
    text: str | None = None
    start: int | None = None
    end: int | None = None
    alternatives: tuple = ()

    @property
    def variants(self) -> tuple:
        """The span and its alternatives."""
        return (self, *self.alternatives)

    def __repr__(self):
        alternatives = f", alternatives={self.alternatives!r}" if self.alternatives else ""
        return f"Span(text={self.text!r}, start={self.start!r}, end={self.end!r}{alternatives})"

    @property
    def has_offsets(self) -> bool:
        """Whether both offsets are known."""
        return self.start is not None and self.end is not None

    def key(self, mode: str, case_sensitive: bool = False, *, normalize=None):
        """
        The value used to compare spans: ``(start, end)`` in ``"offsets"`` mode, the normalized text in
        ``"text"`` mode.

        Parameters
        ----------
        mode : {"offsets", "text"}
            Compare by offsets or by text.
        case_sensitive : bool
            For text mode: keep the case (whitespace is collapsed either way).
        normalize : callable, optional
            For text mode: the function that normalizes the text instead (see `Scheme.normalize_text`).
        """
        if mode == "offsets":
            if not self.has_offsets:
                raise errors.span_without_offsets(self.text)
            return (self.start, self.end)
        if self.text is None:
            raise errors.span_without_text(self.start, self.end)
        return normalize(self.text) if normalize is not None else normalize_text(self.text, case_sensitive)

    def overlaps(self, other: Span, mode: str, case_sensitive: bool = False, min_overlap: float = 0.0, *,
                 rule: str = "containment", normalize=None) -> bool:
        """
        Whether two spans overlap enough to match leniently.

        Parameters
        ----------
        other : Span
            The other span.
        mode : {"offsets", "text"}
            Compare character ranges or, without offsets, the normalized token sequences.
        case_sensitive : bool
            For text mode.
        min_overlap : float
            0 (default): any overlap. Otherwise the intersection over union of the two character ranges
            (or token sets) must be at least this value.
        rule : {"containment", "overlap"}
            For text mode: the spans match when one token sequence contains the other (default) or, with
            ``"overlap"``, also when the end of one is the start of the other. Without positions an overlap of words
            may be no overlap in the text ("the service" and "service charge" in "the service ... the service
            charge"), so containment is the conservative default.
        normalize : callable, optional
            For text mode: the function that normalizes the text instead of ``case_sensitive``.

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
        >>> Span("the service").overlaps(Span("service charge"), "text")
        False
        >>> Span("the service").overlaps(Span("service charge"), "text", rule="overlap")
        True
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
        norm = normalize if normalize is not None else (lambda s: normalize_text(s, case_sensitive))
        mine, theirs = norm(self.text).split(), norm(other.text).split()
        shared = _token_overlap(mine, theirs, rule)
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
    span = _make_span(first_present(value, TEXT_KEYS), first_present(value, START_KEYS),
                      first_present(value, END_KEYS), value)
    others = first_present(value, ALTERNATIVE_KEYS)
    if span is None or not others:
        return span
    others = others if isinstance(others, (list, tuple)) and not _from_sequence_ok(others) else [others]
    alternatives = tuple(a for a in (to_span(o) for o in others) if a is not None)
    return Span(span.text, span.start, span.end, alternatives)


def _from_sequence_ok(value) -> bool:
    """Whether a list is one span written as a sequence (``(4, 9)`` or ``("pizza", 4, 9)``), not a list of spans."""
    try:
        _from_sequence(value)
    except errors.SpanError:
        return False
    return True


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
