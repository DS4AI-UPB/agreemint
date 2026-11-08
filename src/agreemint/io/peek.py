"""`peek`: show the structure of an unknown annotation file."""
from __future__ import annotations

import os
from collections.abc import Mapping

from .layouts import STANDOFF_FORMATS, source_format
from .paths import is_xml
from .records import frame_records, read_records

__all__ = ["peek"]

MAX_DEPTH = 8
MAX_VALUE = 60
SHOWN_REPEATS = 2


def _show(v) -> str:
    s = repr(v)
    return s if len(s) <= MAX_VALUE else s[:MAX_VALUE - 3] + "..."


def _is_branch(v) -> bool:
    return isinstance(v, (Mapping, list)) and bool(v)


def _flatten_xml(node, prefix, depth):
    for attribute, value in node.attrib.items():
        yield f"{prefix}@{attribute}", _show(value)
    if node.text and node.text.strip():
        yield prefix.rstrip("/") or "text()", _show(node.text.strip())
    seen = {}
    for child in node:
        seen[child.tag] = seen.get(child.tag, 0) + 1
        if seen[child.tag] > SHOWN_REPEATS:
            continue
        repeats = sum(1 for x in node if x.tag == child.tag)
        if repeats > 1 and seen[child.tag] == 1:
            yield f"{prefix}{child.tag}", f"[...]  ({repeats} elements: use as units=)"
        yield from _flatten(child, f"{prefix}{child.tag}/", depth + 1)


def _flatten_mapping(obj, prefix, depth):
    for key, value in obj.items():
        path = f"{prefix}{key}"
        if not _is_branch(value):
            yield path, _show(value)
            continue
        if isinstance(value, list):
            yield path, f"[{len(value)} items]"
        yield from _flatten(value, path + ".", depth + 1)


def _flatten_list(obj, prefix, depth):
    for i, value in enumerate(obj[:SHOWN_REPEATS]):
        path = f"{prefix}{i}"
        if _is_branch(value):
            yield from _flatten(value, path + ".", depth + 1)
        else:
            yield path, _show(value)


def _flatten(obj, prefix="", depth=0):
    if depth > MAX_DEPTH:
        return
    if is_xml(obj):
        yield from _flatten_xml(obj, prefix, depth)
    elif isinstance(obj, Mapping):
        yield from _flatten_mapping(obj, prefix, depth)
    elif isinstance(obj, list):
        yield from _flatten_list(obj, prefix, depth)


def _records(source, format, record, sheet) -> list:
    if hasattr(source, "to_dict"):
        return frame_records(source)
    if isinstance(source, (str, os.PathLike)):
        return read_records(source, format=format, record=record, sheet=sheet)
    return list(source)


def peek(source, n: int = 1, *, format: str | None = None, record: str | None = None, sheet=None) -> str:
    """
    List every path in the first records of a file, with an example value.

    Parameters
    ----------
    source : str, path, list or pandas.DataFrame
        The file or records.
    n : int
        Number of records to show.
    format, record, sheet
        As in `read`.

    Returns
    -------
    str
        One line per path, for example ``label.0.0 = 0``; paths can be passed to `read` as they are.
    """
    if isinstance(source, (str, os.PathLike)):
        fmt = source_format(os.fspath(source), format)
        if fmt in STANDOFF_FORMATS:
            return f"{source}: {fmt} file; read it with am.read(path, scheme)"
    records = _records(source, format, record, sheet)
    lines = [f"{len(records)} records"]
    for k, rec in enumerate(records[:n]):
        lines.append(f"record {k}:")
        lines.extend(f"  {path} = {value}" for path, value in _flatten(rec))
    return "\n".join(lines)
