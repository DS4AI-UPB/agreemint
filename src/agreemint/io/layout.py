"""
Converting any file: guess or ask where each field is, save that layout, and write the data in agreemint's own
format.

`guess_layout` matches the keys of the first record against the names researchers use for each field of a
scheme (``sentiment`` or ``label`` for the polarity, ``term`` or ``target`` for the aspect, ...). `ask_layout`
shows the guesses and asks for each field in turn. A layout is a dict of `read` arguments: `save_layout` writes
it to a JSON file that ``read(..., layout=path)`` reuses, and `write` saves the annotations as one row per unit,
which `read` reads back without arguments.
"""
from __future__ import annotations

import csv
import json
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path

from .. import errors
from ..schemes import COMMON_ALIASES, resolve_scheme, to_rating, to_span
from .layouts import ANNOTATOR_GUESSES, ITEM_GUESSES, STANDOFF_FORMATS, source_format
from .paths import get, is_xml, keys_of
from .reader import _sources
from .records import format_of, frame_records, is_frame, read_records

__all__ = ["Layout", "guess_layout", "ask_layout", "save_layout", "load_layout", "write", "LAYOUT_KEYS"]

#: The `read` arguments a layout can hold.
LAYOUT_KEYS = ("item", "annotator", "units", "fields", "group", "annotator_columns", "text", "record", "sheet",
               "tags", "format", "preset", "sep", "parse", "layer")
#: Other names of each field, beyond its own name and the aliases of the schemes.
SYNONYMS = {
    "aspect": ("term", "target", "aspect_term", "aspect_text", "target_text"),
    "opinion": ("opinion_term", "opinion_text", "expression", "opinion_expression"),
    "polarity": ("sentiment", "label", "sentiment_label", "polarity_label", "senti", "valence_label"),
    "category": ("aspect_category", "category_label", "topic"),
    "entity": ("span", "mention", "text", "entity_text", "term"),
    "type": ("label", "entity_type", "tag", "ner", "class"),
    "label": ("class", "category", "annotation", "value", "answer"),
    "head": ("subject", "arg1", "source", "head_text"),
    "tail": ("object", "arg2", "tail_text"),
    "relation": ("relation_type", "predicate", "label", "type"),
    "head_type": ("head_category", "subject_type", "arg1_type"),
    "tail_type": ("tail_category", "object_type", "arg2_type"),
    "va": ("rating", "valence_arousal", "intensity"),
    "implicit": ("is_implicit", "implicit_flag"),
}
#: Names of the start and end offsets of a span, alone or after the field's name (``aspect_start``).
START_NAMES = ("start", "from", "begin", "start_offset", "begin_offset", "offset")
END_NAMES = ("end", "to", "stop", "end_offset")
#: Names of the item text, which fills in span text from offsets and checks it.
TEXT_NAMES = ("text", "sentence", "review", "content", "data.text")
#: Formats that `write` writes.
WRITTEN_FORMATS = ("csv", "tsv", "json", "jsonl")


def _plain(name) -> str:
    return re.sub(r"[\s_\-.]+", "", str(name)).casefold()


class Layout(dict):
    """
    The arguments of `read` for one kind of file, with the notes of how they were found.

    Printing shows each argument and, for a guessed layout, the fields it found and those it did not.
    """
    def __init__(self, *args, notes: list | None = None, **kw):
        super().__init__(*args, **kw)
        self.notes = list(notes or [])

    def __repr__(self):
        lines = ["Layout"] + [f"  {key} = {value!r}" for key, value in self.items()]
        return "\n".join(lines + [f"  # {note}" for note in self.notes])


def _standoff_format(source, format=None) -> str | None:
    """The format of the first source when it is read as a whole, without a layout (see `STANDOFF_FORMATS`)."""
    _, first = _sources(source)[0]
    if not isinstance(first, str):
        return None
    fmt = source_format(first, format)
    return fmt if fmt in STANDOFF_FORMATS else None


def _first_records(source, format=None, record=None, sheet=None) -> tuple[list, bool]:
    """The records of the first source, and whether each source is one annotator's file."""
    sources = _sources(source)
    _, first = sources[0]
    per_file = isinstance(source, Mapping) or len(sources) > 1
    if is_frame(first):
        return frame_records(first), per_file
    if isinstance(first, list):
        return first, per_file
    return read_records(first, format=format, record=record, sheet=sheet), per_file


def _names(field: str, scheme) -> list[str]:
    aliases = [k for k, v in {**COMMON_ALIASES, **scheme.aliases}.items() if v == field]
    return [field] + aliases + [s for s in SYNONYMS.get(field, ()) if s not in aliases]


def _find(keys: list, names, taken: set):
    plain = {_plain(k): k for k in keys if k not in taken}
    return next((plain[_plain(n)] for n in names if _plain(n) in plain), None)


def _span_offsets(keys: list, field: str, taken: set, alone: bool) -> tuple:
    prefixed = [f"{field}{sep}{name}" for name in START_NAMES for sep in ("_", "")]
    start = _find(keys, prefixed + (list(START_NAMES) if alone else []), taken)
    prefixed = [f"{field}{sep}{name}" for name in END_NAMES for sep in ("_", "")]
    end = _find(keys, prefixed + (list(END_NAMES) if alone else []), taken | {start})
    # A span needs both offsets: with one of them only (an "offset" column, say), spans are read by their text.
    return (start, end) if start is not None and end is not None else (None, None)


def _same_within_items(records: list, key, item_key) -> bool | None:
    """Whether ``key`` has the same value in every record of an item; None when no item has two records."""
    seen, repeated = {}, False
    for record in records:
        item, value = get(record, item_key), get(record, key)
        if item not in seen:
            seen[item] = value
        elif seen[item] != value:
            return False
        else:
            repeated = True
    return True if repeated else None


def _item_text(records: list, keys: list, item_key, taken: set, long: bool) -> tuple:
    """
    The key of the item text, and whether it surely is. In a long file every record holds one unit, so a text-like
    key whose value changes within an item holds the text of the units, and one whose value never does, the item's.
    """
    for name in TEXT_NAMES:
        key = _find(keys, (name,), taken)
        if key is None:
            continue
        if not long or item_key is None:
            return key, False
        same = _same_within_items(records, key, item_key)
        if same is not False:
            return key, bool(same)
    return None, False


def _units_key(record: Mapping) -> str | None:
    """The key of the record's list of units, when it has one (a list of dicts or of tuples)."""
    lists = [k for k, v in record.items() if isinstance(v, list) and v and isinstance(v[0], (Mapping, list, tuple))]
    return lists[0] if len(lists) == 1 else None


def guess_layout(source, scheme=None, *, format: str | None = None, record: str | None = None,
                 sheet=None) -> Layout:
    """
    Guess the `read` arguments of a file from the keys of its first record.

    Each field of the scheme is matched, without regard to case, spaces or underscores, against its own name,
    the aliases of the schemes and the other names researchers use for it (``sentiment`` or ``label`` for the
    polarity, ``term`` for the aspect, ``Aspect_VA``-style keys, ...); span fields also get their offsets
    (``aspect_start``, ``from``, ...). A record holding one list of units is read as one record per item. Files that
    `read` takes as a whole (brat, CoNLL, INCEpTION, sentence####tuples) need no layout beyond their format.

    Parameters
    ----------
    source : str, path, dict, list or pandas.DataFrame
        What to read, as in `read` (the first file is looked at).
    scheme : Scheme or str, optional
        The annotation scheme.
    format, record, sheet
        As in `read`.

    Returns
    -------
    Layout
        A dict of `read` arguments; ``read(source, scheme, **layout)`` reads the file. Printing it also shows
        the fields it did not find.

    Examples
    --------
    >>> rows = [{"sid": 1, "coder": "ana", "term": "pizza", "from": 4, "to": 9, "sentiment": "pos"}]
    >>> layout = guess_layout(rows, "atsa")
    >>> layout["item"], layout["annotator"], layout["fields"]
    ('sid', 'coder', {'aspect': ('term', 'from', 'to'), 'polarity': 'sentiment'})
    """
    scheme = resolve_scheme(scheme)
    standoff = _standoff_format(source, format)
    if standoff is not None:
        return Layout({"format": standoff}, notes=[f"{standoff} files are read without a layout"])
    records, per_file = _first_records(source, format, record, sheet)
    if not records:
        raise errors.no_annotations()
    first = records[0]
    if is_xml(first):
        raise errors.layout_needs_dict_records()
    layout, notes = Layout(), []
    keys = keys_of(first)
    for name, guesses in (("item", ITEM_GUESSES), ("annotator", ANNOTATOR_GUESSES)):
        if name == "annotator" and per_file:
            continue
        found = _find(keys, guesses, set())
        layout[name] = found
        if found is None:
            notes.append(f"no {name} key found; give {name}=")
    unit_keys = keys
    units = None if scheme.single else _units_key(first)
    if units is not None:
        layout["units"] = units
        inner = first[units][0]
        if not isinstance(inner, Mapping):
            notes.append(f"the units in {units!r} are tuples, read in the order of the scheme's fields")
            return Layout(layout, notes=notes)
        unit_keys = keys_of(inner)
    taken = {layout.get("item"), layout.get("annotator"), units}
    text, surely = (_item_text(records, keys, layout.get("item"), {layout.get("annotator"), units}, units is None)
                    if scheme.spans else (None, False))
    if surely:
        taken.add(text)
    fields = {}
    span_fields = [f for f in scheme.fields if f in scheme.spans]
    # Names are resolved as read resolves them (the field's own name, then its alias); the other names researchers use
    # are guessed only for the fields that finds nothing for.
    resolved, resolve_notes = scheme.resolve_keys(k for k in unit_keys if k not in taken)
    notes += resolve_notes
    for field in scheme.fields:
        found = resolved.get(field) or _find(unit_keys, _names(field, scheme), taken | set(resolved.values()))
        if field in scheme.spans:
            start, end = _span_offsets(unit_keys, field, taken | {found}, alone=len(span_fields) == 1)
            if found is not None or start is not None:
                fields[field] = (found, start, end) if start is not None else found
                taken |= {found, start, end}
                continue
        elif found is not None:
            fields[field] = found
            taken.add(found)
            continue
        notes.append(f"field {field!r} not found among {', '.join(map(str, unit_keys))}")
    layout["fields"] = fields
    if text is not None:
        layout["text"] = text
        taken.add(text)
    unused = [k for k in unit_keys if k not in taken]
    if unused:
        notes.append(f"keys not used: {', '.join(map(str, unused))}")
    return Layout(layout, notes=notes)


def _ask_one(ask: Callable[[str], str], prompt: str, guess):
    answer = ask(f"{prompt} [{'' if guess is None else guess}]: ").strip()
    if not answer:
        return guess
    return None if answer == "-" else answer


def ask_layout(source, scheme=None, *, ask: Callable[[str], str] = input, **kw) -> Layout:
    """
    Ask where each field is, one question at a time, starting from the guesses of `guess_layout`.

    Each question shows the guess in brackets: press Enter to keep it, type a key or a dotted path to change it,
    or ``-`` for none. For a span field, its text, start and end are asked separately, and the item text last when
    one was guessed.

    Parameters
    ----------
    source : str, path, dict, list or pandas.DataFrame
        What to read, as in `read`.
    scheme : Scheme or str, optional
        The annotation scheme.
    ask : callable
        Function that shows a prompt and returns the answer (by default `input`).
    **kw
        ``format``, ``record`` or ``sheet``, as in `read`.

    Returns
    -------
    Layout
    """
    scheme = resolve_scheme(scheme)
    guessed = guess_layout(source, scheme, **kw)
    if guessed.get("format") in STANDOFF_FORMATS:
        return guessed
    layout = Layout()
    for name in ("item", "annotator", "units"):
        if name in guessed:
            layout[name] = _ask_one(ask, name, guessed[name])
    if layout.get("units") is not None and not isinstance(guessed.get("fields"), dict):
        return layout
    fields = {}
    for field in scheme.fields:
        guess = (guessed.get("fields") or {}).get(field)
        if field in scheme.spans:
            text, start, end = guess if isinstance(guess, tuple) else (guess, None, None)
            parts = tuple(_ask_one(ask, f"{field} {part}", value)
                          for part, value in (("text", text), ("start", start), ("end", end)))
            if any(p is not None for p in parts):
                fields[field] = parts if parts[1] is not None else parts[0]
        else:
            answer = _ask_one(ask, field, guess)
            if answer is not None:
                fields[field] = answer
    layout["fields"] = fields
    if "text" in guessed:
        text = _ask_one(ask, "item text", guessed["text"])
        if text is not None:
            layout["text"] = text
    return layout


def save_layout(layout: Mapping, path) -> Path:
    """
    Write a layout (the `read` arguments) to a JSON file, for ``read(..., layout=path)``.

    Only names and paths can be saved, not functions.

    Returns
    -------
    pathlib.Path
    """
    unknown = [k for k in layout if k not in LAYOUT_KEYS]
    if unknown:
        raise errors.fields_not_in_scheme("layout", unknown, LAYOUT_KEYS)
    if any(callable(v) for v in layout.values()) or any(callable(v) for v in (layout.get("fields") or {}).values()):
        raise errors.layout_with_functions()
    path = Path(path)
    path.write_text(json.dumps(dict(layout), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_layout(path) -> Layout:
    """Read a layout written by `save_layout`; span fields come back as ``(text, start, end)`` tuples."""
    layout = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(layout.get("fields"), dict):
        layout["fields"] = {f: tuple(v) if isinstance(v, list) else v for f, v in layout["fields"].items()}
    return Layout(layout)


def _rows(data: Mapping, scheme) -> list[dict]:
    columns = ["item", "annotator"]
    for f in scheme.fields:
        columns += [f, f"{f}_start", f"{f}_end"] if f in scheme.spans else [f]
    rows = []
    for annotator, items in data.items():
        for item, annotation in items.items():
            if annotation is None:
                continue
            elements = scheme.rows(annotation)
            if not elements:
                rows.append(dict.fromkeys(columns, None) | {"item": item, "annotator": annotator})
            for element in elements:
                row = {"item": item, "annotator": annotator}
                for f in scheme.fields:
                    value = element.get(f)
                    if f == scheme.rating:
                        rating = to_rating(value, scheme.rating_dims)
                        row[f] = None if rating is None else "#".join(map(str, rating))
                    elif f in scheme.spans:
                        # An implicit span is NULL, so that a unit of implicit spans is not read as no unit at all.
                        span = to_span(value)
                        row[f], row[f"{f}_start"], row[f"{f}_end"] = ((span.text, span.start, span.end) if span
                                                                       else ("NULL", None, None))
                    else:
                        row[f] = value
                rows.append(row)
    return rows


def write(data: Mapping, path, scheme=None) -> Path:
    """
    Write annotations as one row per unit, the format `read` reads back without arguments.

    The columns are ``item``, ``annotator`` and the scheme's fields, with ``<field>_start`` and ``<field>_end``
    for spans (``NULL`` for an implicit span); an item finished with nothing marked is a row with empty fields.
    CSV, TSV, JSON and JSON Lines follow from the extension.

    Parameters
    ----------
    data : dict
        ``{annotator: {item: annotation}}``, as `read` returns it.
    path : str or path
        The file to write.
    scheme : Scheme or str, optional
        The annotation scheme.

    Returns
    -------
    pathlib.Path

    Examples
    --------
    >>> import tempfile, os
    >>> data = {"ana": {1: [(("pizza", 4, 9), "positive")]}, "ion": {1: []}}
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = write(data, os.path.join(folder, "atsa.csv"), "atsa")
    ...     from agreemint.io import read
    ...     read(path, "atsa")["ana"]
    {'1': [{'aspect': {'text': 'pizza', 'start': 4, 'end': 9}, 'polarity': 'positive'}]}
    """
    scheme = resolve_scheme(scheme)
    path = Path(path)
    fmt = format_of(os.fspath(path), None)
    if fmt not in WRITTEN_FORMATS:
        raise errors.cannot_write(path, fmt)
    rows = _rows(data, scheme)
    if fmt in ("json", "jsonl"):
        lines = [json.dumps(row, ensure_ascii=False, default=str) for row in rows]
        text = "\n".join(lines) + "\n" if fmt == "jsonl" else "[\n" + ",\n".join(lines) + "\n]\n"
        path.write_text(text, encoding="utf-8")
        return path
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["item", "annotator"],
                                delimiter="\t" if fmt == "tsv" else ",")
        writer.writeheader()
        writer.writerows(rows)
    return path
