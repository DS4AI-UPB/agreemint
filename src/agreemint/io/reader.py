"""The `read` function: from annotation files to ``{annotator: {item: annotation}}``."""
from __future__ import annotations

import glob
import os
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from .. import errors
from ..schemes import resolve_scheme
from ..utils import check_choice
from .collect import DUPLICATE_MODES, MISSING_MODES, Annotations, Collector
from .formats import DISCONTINUOUS_MODES
from .layouts import read_source
from .presets import PRESETS
from .records import is_frame

__all__ = ["read"]

GLOB_CHARACTERS = "*?["


def _with_preset(opts: dict, preset: str | None, scheme) -> dict:
    if preset is None:
        return opts
    if preset not in PRESETS:
        raise errors.unknown_name("preset", preset, PRESETS)
    for key, value in PRESETS[preset](scheme).items():
        if opts.get(key) is None:
            opts[key] = value
    return opts


def _is_glob(path: str) -> bool:
    return any(c in path for c in GLOB_CHARACTERS) and not os.path.exists(path)


def _path_sources(source) -> list[tuple]:
    path = os.fspath(source)
    if not _is_glob(path):
        return [(None, path)]
    paths = sorted(glob.glob(path))
    if not paths:
        raise errors.no_matching_files(path)
    return [(Path(p).stem, p) for p in paths]


def _sources(source) -> list[tuple]:
    if isinstance(source, Mapping):
        return [(str(k), os.fspath(v) if isinstance(v, os.PathLike) else v) for k, v in source.items()]
    if is_frame(source):
        return [(None, source)]
    if isinstance(source, (str, os.PathLike)):
        return _path_sources(source)
    if isinstance(source, Sequence) and source and all(isinstance(x, (str, os.PathLike)) for x in source):
        return [(Path(os.fspath(p)).stem, os.fspath(p)) for p in source]
    if isinstance(source, Sequence):
        return [(None, list(source))]
    raise errors.bad_source_type()


def read(source, scheme=None, *, item=None, annotator=None, units=None, fields=None, group=None,
         annotator_columns=None, parse: str | Callable | None = None, sep: str | None = None,
         recode: Mapping | None = None, where: Callable | None = None, text=None, record=None,
         sheet=None, tags=None, format: str | None = None, preset: str | None = None,
         missing: str = "empty", duplicates: str = "merge", discontinuous: str = "join",
         layer: str | None = None, layout=None) -> Annotations:
    """
    Read annotations from files, folders, data frames or lists of records.

    The arguments name where each value is in the data; which of them are given selects the layout.

    * Long format, one row or record per unit: ``item``, ``annotator`` and ``fields``.
    * Nested, one record per item with a list of units: ``units`` (a path to the list).
    * Grouped, one block per annotator inside each record (as in Label Studio exports): ``group``.
    * Wide, one column per annotator: ``annotator_columns``.
    * One file per annotator: a dict ``{annotator: path}``, a list of paths or a glob pattern.

    Parameters
    ----------
    source : str, path, dict, list, glob pattern or pandas.DataFrame
        What to read. The format follows from the file extension (CSV, TSV, JSON, JSON Lines, XML,
        Excel, Parquet, CoNLL) or is a folder of brat standoff files; a TSV file that starts with
        ``#FORMAT=WebAnno TSV 3`` is read as an INCEpTION export, and a ``.txt`` file whose lines hold
        ``sentence####tuples`` as an ASTE, TASD, ASQP or ACOS dataset file.
    scheme : Scheme or str, optional
        The annotation scheme (or a preset name such as ``"aste"``); tells which fields to read.
    item : str or callable, optional
        Path of the item id (guessed from common names if not given).
    annotator : str or callable, optional
        Path of the annotator name (guessed if not given).
    units : str or callable, optional
        Path of the list of units inside a record.
    fields : dict, optional
        ``{field: path}`` for each scheme field. A span may be a ``(text, start, end)`` triple of paths,
        any of them None. Paths are column names, dotted paths into nested JSON (``"value.labels.0"``),
        XML attributes (``"@polarity"``) or functions of the record.
    group : str, optional
        Path of the per-annotator blocks inside each record.
    annotator_columns : list of str or dict, optional
        Columns holding one annotator's annotation each (wide format).
    parse : {"json", "acsa", "clause", "atsa", "aste"} or callable, optional
        How to read a cell that holds a whole annotation as text.
    sep : str, optional
        Separator of several labels in one cell.
    recode : dict, optional
        ``{field: {old: new}}`` or ``{field: function}``, applied to the values read.
    where : callable, optional
        Keep only the records for which it returns True.
    text : str, optional
        Path of the item text, used to fill in span text when a file gives only offsets.
    record : str, optional
        Path of the records inside a JSON or XML file (an XPath for XML).
    sheet : str or int, optional
        Excel sheet.
    tags : tuple, optional
        ``(tokens, tags)`` paths (or CoNLL columns) for BIO-tagged token sequences.
    format : str, optional
        Override the format guessed from the extension (also ``"webanno"`` and ``"tuples"``).
    preset : str, optional
        Fill in the paths of a known tool or format; explicit arguments override it: ``"label_studio"``,
        ``"doccano"``, ``"prodigy"``, ``"inception"``, ``"semeval2014"`` (also MAMS), ``"semeval2016"``,
        ``"aste_v2"``, ``"asqp"``, ``"acos"``, ``"dimabsa"``, ``"compact"`` or ``"acat"``.
    missing : {"empty", "skip"}
        Whether an empty annotation means "finished, nothing to mark" (default) or "not done". Blank cells, and
        cells holding only ``nan`` or ``NaN`` (as NumPy and pandas write a missing value), are empty.
    duplicates : {"merge", "first", "last", "error"}
        What to do when an annotator annotates an item a second time, differently (a task submitted twice,
        a re-annotation): merge the units of both, with a warning (default); keep the first or the last
        annotation in the order of the file; or raise an error.
    discontinuous : {"join", "first", "split", "error"}
        How to read a discontinuous brat entity (``T1 Food 4 9;18 23``): as one span from its first start to
        its last end, with a warning (default); as its first fragment; as one span per fragment, each with
        the entity's type (relations use the first fragment); or as an error.
    layer : str, optional
        For INCEpTION and WebAnno TSV files: the span layer and its label feature, as ``"Layer"`` or
        ``"Layer|feature"`` (default: the only span layer, or the named-entity layer, with its ``value``).
    layout : dict or str, optional
        Arguments saved with `agreemint.io.save_layout` (or the path of that file), or a layout from
        `agreemint.io.guess_layout`; the arguments given here override it, and it overrides the preset.

    Returns
    -------
    Annotations
        ``{annotator: {item: annotation}}``, ready for `Agreement`: a dict that also records the layout, where
        each field was read from (``fields``), the item texts and a ``summary`` of what was read.

    Fields are found the same way in every layout: a field ``fields=`` does not map is read from the column (or
    key) with its own name, or else from one of its other names (``sentiment`` for ``polarity``, see
    `Scheme.resolve_keys`). The field's own name wins over an alias, with a note in the summary, and two aliases
    without the field's own name are an error that asks which one to use.

    Raises
    ------
    ReadError
        When a path is not found; the message lists the paths the record does have.

    See Also
    --------
    peek : show the paths and values of an unknown file.
    Agreement.read : read and build the `Agreement` in one step.

    Examples
    --------
    >>> rows = [{"doc": 1, "who": "a", "label": "x"}, {"doc": 1, "who": "b", "label": "y"}]
    >>> from agreemint import labels
    >>> read(rows, labels(), item="doc", annotator="who", fields={"label": "label"})
    {'a': {1: 'x'}, 'b': {1: 'y'}}
    """
    if isinstance(scheme, str):
        scheme = resolve_scheme(scheme)
    check_choice("missing", missing, MISSING_MODES)
    check_choice("duplicates", duplicates, DUPLICATE_MODES)
    check_choice("discontinuous", discontinuous, DISCONTINUOUS_MODES)
    opts = dict(item=item, annotator=annotator, units=units, fields=fields, group=group,
                annotator_columns=annotator_columns, parse=parse, sep=sep, recode=recode, where=where, text=text,
                record=record, sheet=sheet, tags=tags, format=format, discontinuous=discontinuous, layer=layer)
    if layout is not None:
        from .layout import load_layout
        saved = load_layout(layout) if isinstance(layout, (str, os.PathLike)) else layout
        opts.update({k: v for k, v in saved.items() if opts.get(k) is None and k != "preset"})
        preset = preset or saved.get("preset")
    opts = _with_preset(opts, preset, scheme)
    collector = Collector(missing, duplicates)
    sources = _sources(source)
    for name, src in sources:
        read_source(src, name, scheme, opts, collector)
    if not any(collector.out.values()):
        raise errors.no_annotations()
    _warn_about(collector, scheme)
    layout = ", ".join(dict.fromkeys(collector.layouts)) or None
    if layout and (isinstance(source, Mapping) or len(sources) > 1):
        layout += ", one file per annotator"
    return Annotations(collector.out, scheme=scheme, layout=layout, fields=collector.fields, notes=collector.notes,
                       texts=collector.texts)


def _blank(value) -> bool:
    return value is None or isinstance(value, Mapping) and all(v is None for v in value.values())


def _warn_empty_fields(annotations: list, scheme) -> None:
    try:
        rows = [row for a in annotations for row in scheme.rows(a)]
    except errors.AgreemintError:
        return
    empty = [f for f in scheme.fields if f not in scheme.defaults and all(_blank(row.get(f)) for row in rows)]
    if len(empty) == 1:
        warnings.warn(f"field {empty[0]!r} is empty in every unit read; check its path (fields=) or the scheme",
                      UserWarning, stacklevel=4)
    elif empty:
        warnings.warn(f"fields {', '.join(map(repr, empty))} are empty in every unit read; check their paths "
                      f"(fields=) or the scheme", UserWarning, stacklevel=4)


def _warn_about(collector: Collector, scheme) -> None:
    annotations = [a for items in collector.out.values() for a in items.values()]
    if all(isinstance(a, list) and not a for a in annotations):
        hint = ("; no relations were found, so the file may hold spans only (read them with am.spans())"
                if scheme is not None and getattr(scheme, "symmetric", None) else "")
        warnings.warn(f"every annotation read is empty ({len(annotations)} items with nothing marked); check "
                      f"units= and fields=, or the preset{hint}", UserWarning, stacklevel=3)
    marked = [a for a in annotations if isinstance(a, list) and a]
    if scheme is not None and not scheme.single and marked:
        _warn_empty_fields(marked, scheme)
    if collector.merged:
        warnings.warn(f"{collector.merged} annotation(s) of an item that the same annotator had already annotated "
                      f"were merged with the first one (for example a task annotated twice); check that this is "
                      f"intended", UserWarning, stacklevel=3)
    if collector.mismatches:
        field, text, start, end, found = collector.mismatches[0]
        warnings.warn(f"{len(collector.mismatches)} span(s) have text that differs from the item text at their "
                      f"offsets, e.g. {field} {text!r} at [{start}, {end}] where the text reads {found!r}; spans are "
                      f"compared by offsets, so check the offsets", UserWarning, stacklevel=3)
