"""Cleaning cell values (internal)."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .. import errors
from ..utils import is_nan, to_flag

__all__ = ["MISSING", "clean", "to_offset", "to_flag", "is_empty_unit"]

MISSING = object()
#: Text that NumPy, pandas and JavaScript write for a missing number; a cell holding only it is empty, as pandas reads
#: it. Other spellings ("Nan", a name) are kept as text.
NAN_TEXT = ("nan", "NaN")


def _unwrap_scalar(v):
    try:
        return v.item()
    except (TypeError, ValueError):
        return v


def clean(v):
    """None for empty or missing cells (blank, NaN or the text ``nan``), stripped strings, plain Python numbers."""
    if v is None or is_nan(v):
        return None
    if isinstance(v, str):
        v = v.strip()
        return None if not v or v in NAN_TEXT else v
    if isinstance(v, np.ndarray):
        return [clean(x) for x in v.tolist()]
    if hasattr(v, "item") and not isinstance(v, (list, dict)):
        v = _unwrap_scalar(v)
        return None if is_nan(v) else v
    return v


def to_offset(v, field: str) -> int | None:
    """A character offset as int (``4.0`` is 4), or None; raise `ReadError` for values that are not whole numbers."""
    v = clean(v)
    if v is None:
        return None
    try:
        number = float(v)
    except (TypeError, ValueError):
        raise errors.offset_not_number(field, v) from None
    if not number.is_integer():
        raise errors.offset_not_whole(field, v)
    return int(number)


def is_empty_unit(u) -> bool:
    """Whether a unit read from a file has no value at all (a row recording 'nothing marked')."""
    return isinstance(u, Mapping) and all(v is None for v in u.values())
