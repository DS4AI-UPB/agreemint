"""Paths into records: column names, dotted JSON paths, XML attributes and functions (internal)."""
from __future__ import annotations

from collections.abc import Mapping

from .. import errors
from .values import MISSING, clean

__all__ = ["is_xml", "get", "has", "keys_of", "get_list", "lists_units", "guess"]

XML_TEXT = (".", "text()")


def is_xml(x) -> bool:
    """Whether ``x`` is an XML element."""
    return hasattr(x, "tag") and hasattr(x, "attrib")


def _get_xml(node, path: str, default):
    if path in XML_TEXT:
        return node.text
    if "@" in path:
        head, _, attribute = path.rpartition("@")
        head = head.rstrip("/")
        target = node.find(head) if head else node
        return default if target is None else target.get(attribute, default)
    target = node.find(path)
    if target is None or target.text is None:
        return default
    return target.text


def _get_nested(obj, path: str, default):
    current = obj
    for part in path.split("."):
        if isinstance(current, Mapping):
            if part not in current:
                return default
            current = current[part]
        elif isinstance(current, (list, tuple)):
            try:
                current = current[int(part)]
            except (ValueError, IndexError):
                return default
        else:
            return default
    return current


def get(obj, path, default=None):
    """The value at a path (a key, a dotted path, an XML attribute or a function), or ``default``."""
    if path is None:
        return default
    if callable(path):
        return path(obj)
    if is_xml(obj):
        return _get_xml(obj, str(path), default)
    if isinstance(obj, Mapping) and path in obj:
        return obj[path]
    return _get_nested(obj, str(path), default)


def has(obj, path) -> bool:
    """Whether a path exists in a record."""
    return get(obj, path, MISSING) is not MISSING


def keys_of(obj) -> list[str]:
    """The top-level keys (or XML attributes and children) of a record."""
    if is_xml(obj):
        return [f"@{a}" for a in obj.attrib] + [c.tag for c in obj]
    if isinstance(obj, Mapping):
        return list(obj)
    return []


def describe_keys(obj) -> str:
    """The keys of a record as text, for error messages."""
    return ", ".join(map(str, keys_of(obj)))


def get_list(obj, path, cell) -> list | None:
    """The list at a path (XML children, a JSON list, or a cell parsed into a list)."""
    if is_xml(obj) and isinstance(path, str) and "@" not in path and path not in XML_TEXT:
        return list(obj.iterfind(path))
    value = clean(get(obj, path))
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return list(value)
    return cell(value)


def lists_units(obj, path) -> bool:
    """Whether a path leads to a list of units in this record."""
    if callable(path) or (is_xml(obj) and isinstance(path, str) and "@" not in path and path not in XML_TEXT):
        return True
    return has(obj, path)


def guess(record, guesses, what: str, given):
    """The path given, or the first of the usual names (``id``, ``item``, ...) found in the record."""
    if given is not None:
        if callable(given) or has(record, given):
            return given
        raise errors.path_not_found(what, given, describe_keys(record))
    return next((g for g in guesses if has(record, g)), None)
