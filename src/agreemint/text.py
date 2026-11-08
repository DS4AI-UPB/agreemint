"""
Finding spans in the item text: anchoring span text to offsets, and aligning tokens to characters.

Lenient matching schemes are defined on positions (SemEval-2013 Task 9.1, as implemented by nervaluate; Tsai et al.
2006). When annotators give span text without offsets, agreemint looks the text up in the item text, exactly and
case-sensitively: a span found exactly once gets those offsets (`anchor`), and the offset rule applies. Tokens from
different tokenisations are mapped to character offsets the same way (`align_tokens`), so that spans given as token
positions can be compared on characters.
"""
from __future__ import annotations

from collections.abc import Sequence

from . import errors

__all__ = ["occurrences", "anchor", "align_tokens", "token_span"]


def occurrences(text: str, piece: str) -> list[int]:
    """
    Every start of ``piece`` in ``text``, overlapping occurrences included; exact and case-sensitive.

    Examples
    --------
    >>> occurrences("the service and the service charge", "service")
    [4, 20]
    """
    if not piece:
        return []
    out, start = [], text.find(piece)
    while start != -1:
        out.append(start)
        start = text.find(piece, start + 1)
    return out


def anchor(text: str | None, piece: str | None) -> tuple[int, int] | None:
    """
    The offsets of ``piece`` in ``text`` when it occurs there exactly once (exact, case-sensitive search); None when
    it is absent, occurs more than once, or either is unknown.

    Examples
    --------
    >>> text = "The service was slow and the service charge was steep"
    >>> anchor(text, "service charge"), anchor(text, "service"), anchor(text, "the Service")
    ((29, 43), None, None)
    """
    if text is None or not piece:
        return None
    found = occurrences(text, piece)
    return (found[0], found[0] + len(piece)) if len(found) == 1 else None


def align_tokens(text: str, tokens: Sequence[str]) -> list[tuple[int, int]]:
    """
    The character offsets of each token in ``text``, found in order, each after the previous one.

    Tokens from different tokenisations of the same text get offsets in the same text, so spans given as token
    positions can be compared on characters. Whitespace between tokens is skipped; a token that is not found next is
    an error.

    Parameters
    ----------
    text : str
        The item text.
    tokens : sequence of str
        The tokens, in the order of the text.

    Returns
    -------
    list of (int, int)
        ``(start, end)`` of each token, end exclusive.

    Examples
    --------
    >>> text = "The pizza's crust wasn't great."
    >>> align_tokens(text, ["The", "pizza", "'s", "crust"])
    [(0, 3), (4, 9), (9, 11), (12, 17)]
    >>> align_tokens(text, ["The", "pizza's", "crust"])
    [(0, 3), (4, 11), (12, 17)]
    """
    out, at = [], 0
    for token in tokens:
        start = text.find(token, at)
        if start == -1 or text[at:start].strip():
            raise errors.token_not_in_text(token, at, text)
        out.append((start, start + len(token)))
        at = start + len(token)
    return out


def token_span(text: str, tokens: Sequence[str], start: int, end: int) -> tuple[str, int, int]:
    """
    The ``(text, start, end)`` span, in characters of ``text``, of the tokens ``start`` to ``end`` (end exclusive).

    Examples
    --------
    >>> token_span("The pizza's crust wasn't great.", ["The", "pizza", "'s", "crust"], 3, 4)
    ('crust', 12, 17)
    """
    if not 0 <= start < end <= len(tokens):
        raise errors.token_range(start, end, len(tokens))
    offsets = align_tokens(text, tokens[:end])
    first, last = offsets[start][0], offsets[end - 1][1]
    return text[first:last], first, last
