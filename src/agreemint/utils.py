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
    unique_values = set(values)
    try:
        return sorted(unique_values, key=sort_key)
    except TypeError:
        return sorted(unique_values, key=repr)


def sorted_keys(keys: Iterable[Hashable]) -> list:
    return sorted(keys, key=sort_key)


def unique(values: Iterable) -> list:
    return list(dict.fromkeys(values))


def is_nan(v) -> bool:
    return isinstance(v, (float, np.floating)) and math.isnan(v)


def is_missing(v) -> bool:
    return v is None or is_nan(v)


def is_int(v) -> bool:
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


def is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def to_flag(s: str) -> bool | None:
    s = s.strip().lower()
    if s in TRUE_FLAGS:
        return True
    if s in FALSE_FLAGS:
        return False
    return None


def as_flag(v):
    if isinstance(v, str):
        flag = to_flag(v)
        return v if flag is None else flag
    if is_int(v) and v in (0, 1):
        return bool(v)
    return v


def mean_or_nan(values: Sequence) -> float:
    return float(np.mean(values)) if len(values) else NAN


def nanmean(values: Iterable) -> float:
    return mean_or_nan([v for v in values if not is_nan(v)])


def squash_spaces(s) -> str:
    return " ".join(str(s).split())


def fold_case(s: str, case_sensitive: bool) -> str:
    return s if case_sensitive else s.lower()


def first_present(mapping: Mapping, keys: Iterable, default=None):
    return next((mapping[k] for k in keys if mapping.get(k) is not None), default)


def check_choice(name: str, value, choices: Sequence) -> None:
    if value not in choices:
        raise errors.invalid_choice(name, value, choices)


def require(module: str, feature: str, install: str):
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise errors.missing_dependency(feature, install) from e


def max_matching(left: Sequence, right: Sequence, ok) -> int:
    adjacency = [[j for j, r in enumerate(right) if ok(lft, r)] for lft in left]
    match_of_right = [-1] * len(right)

    def augment(i, seen):
        for j in adjacency[i]:
            if j in seen:
                continue
            seen.add(j)
            if match_of_right[j] == -1 or augment(match_of_right[j], seen):
                match_of_right[j] = i
                return True
        return False

    return sum(augment(i, set()) for i in range(len(left)))
