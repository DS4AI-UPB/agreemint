"""Small helpers shared by the modules (internal)."""
from __future__ import annotations

import importlib
import math
import numbers
from collections.abc import Hashable, Iterable, Mapping, Sequence

import numpy as np

from . import errors

NAN = float("nan")
TRUE_FLAGS = {"1", "true", "yes", "y", "implicit"}
FALSE_FLAGS = {"0", "false", "no", "n", "explicit"}


def sort_key(v):
    """A key that sorts values of mixed types (None last), so that results do not depend on input order."""
    if isinstance(v, tuple):
        return (False, "tuple", tuple(sort_key(x) for x in v))
    if v is None:
        return (True, "", 0)
    if isinstance(v, bool):
        return (False, "bool", int(v))
    if isinstance(v, (int, float, np.integer, np.floating)):
        return (False, "number", float(v))
    return (False, type(v).__name__, v)


def sorted_values(values: Iterable[Hashable]) -> list:
    """The distinct values, sorted with `sort_key`."""
    unique_values = set(values)
    try:
        return sorted(unique_values, key=sort_key)
    except TypeError:
        return sorted(unique_values, key=repr)


def sorted_keys(keys: Iterable[Hashable]) -> list:
    """Unit identities sorted with `sort_key`."""
    keys = list(keys)
    return sorted(keys, key=sort_key) if len(keys) > 1 else keys


def unique(values: Iterable) -> list:
    """The distinct values in order of first appearance."""
    return list(dict.fromkeys(values))


def is_nan(v) -> bool:
    """Whether ``v`` is a float NaN."""
    return isinstance(v, (float, np.floating)) and math.isnan(v)


def is_missing(v) -> bool:
    """Whether ``v`` is None or NaN."""
    return v is None or is_nan(v)


def is_int(v) -> bool:
    """Whether ``v`` is an integer (and not a bool)."""
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


def is_number(v) -> bool:
    """Whether ``v`` is a real number, such as an int, a float or a NumPy number (and not a bool)."""
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def to_flag(s: str) -> bool | None:
    """Read a yes/no string (``"true"``, ``"1"``, ``"implicit"``, ...) as a bool; None if it is neither."""
    s = s.strip().lower()
    if s in TRUE_FLAGS:
        return True
    if s in FALSE_FLAGS:
        return False
    return None


def as_flag(v):
    """Read a flag from a string or a 0/1 integer; other values are returned unchanged."""
    if isinstance(v, str):
        flag = to_flag(v)
        return v if flag is None else flag
    if is_int(v) and v in (0, 1):
        return bool(v)
    return v


def mean_or_nan(values: Sequence) -> float:
    """The mean, or NaN for an empty sequence."""
    return float(np.mean(values)) if len(values) else NAN


def nanmean(values: Iterable) -> float:
    """The mean of the non-NaN values, or NaN if there are none."""
    return mean_or_nan([v for v in values if not is_nan(v)])


def squash_spaces(s) -> str:
    """Collapse runs of whitespace into single spaces."""
    return " ".join(str(s).split())


def fold_case(s: str, case_sensitive: bool) -> str:
    """Lower-case ``s`` unless ``case_sensitive``."""
    return s if case_sensitive else s.lower()


def counted(n: int, noun: str) -> str:
    """``n`` and the noun, plural unless ``n`` is 1: ``1 item``, ``3 items``."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def fixed(v: float, digits: int = 3) -> str:
    """``v`` with ``digits`` decimals; a value that rounds to zero prints as 0.000, not -0.000."""
    text = f"{v:.{digits}f}"
    return text[1:] if text.startswith("-") and float(text) == 0 else text


def first_present(mapping: Mapping, keys: Iterable, default=None):
    """The value of the first key present (and not None) in a mapping."""
    return next((mapping[k] for k in keys if mapping.get(k) is not None), default)


def check_choice(name: str, value, choices: Sequence) -> None:
    """Raise `OptionError` if ``value`` is not one of ``choices``."""
    if value not in choices:
        raise errors.invalid_choice(name, value, choices)


def require(module: str, feature: str, install: str):
    """Import an optional dependency, or raise `MissingDependencyError` with the install command."""
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise errors.missing_dependency(feature, install) from e


def max_matching(left: Sequence, right: Sequence, ok) -> int:
    """
    Size of a maximum bipartite matching (see `max_matching_pairs`).

    Examples
    --------
    >>> max_matching([1, 2], [1, 2], lambda a, b: a <= b)
    2
    """
    return len(max_matching_pairs(left, right, ok))


def max_matching_pairs(left: Sequence, right: Sequence, ok,
                       candidates: Sequence | None = None) -> list[tuple[int, int]]:
    """
    A maximum bipartite matching (Kuhn's augmenting paths), as ``(i, j)`` index pairs sorted by ``i``.

    The search for an augmenting path keeps its own stack rather than recursing, so long chains of
    overlapping spans in one item do not reach Python's recursion limit.

    Parameters
    ----------
    left, right : sequence
        The two sides.
    ok : callable
        ``ok(l, r)`` tells whether ``l`` and ``r`` may be matched.
    candidates : sequence of lists, optional
        For each element of ``left``, the indices of ``right`` worth trying; by default all of them.

    Returns
    -------
    list of (int, int)

    Examples
    --------
    >>> max_matching_pairs(["a", "ab"], ["a", "b"], lambda x, y: y in x)
    [(0, 0), (1, 1)]
    """
    tried = candidates if candidates is not None else [range(len(right))] * len(left)
    adjacency = [[j for j in tried[i] if ok(lft, right[j])] for i, lft in enumerate(left)]
    match_of_right = [-1] * len(right)
    for root in range(len(left)):
        seen: set = set()
        # stack[k] is a left vertex with the edges it has still to try; path[k] the right vertex it would take.
        stack = [(root, iter(adjacency[root]))]
        path: list = []
        found = False
        while stack and not found:
            for j in stack[-1][1]:
                if j in seen:
                    continue
                seen.add(j)
                path.append(j)
                if match_of_right[j] == -1:
                    found = True
                else:
                    stack.append((match_of_right[j], iter(adjacency[match_of_right[j]])))
                break
            else:
                stack.pop()
                if path:
                    path.pop()
        if found:
            for (i, _), j in zip(stack, path):
                match_of_right[j] = i
    return sorted((i, j) for j, i in enumerate(match_of_right) if i != -1)
