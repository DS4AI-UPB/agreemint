"""The `read` function: from annotation files to ``{annotator: {item: annotation}}``."""
from __future__ import annotations

import glob
import os
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from .. import errors
from ..utils import check_choice
from .collect import MISSING_MODES, Collector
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
         missing: str = "empty") -> dict:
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
        Excel, Parquet, CoNLL) or is a folder of brat standoff files.
    scheme : Scheme or str, optional
        The annotation scheme; tells which fields to read.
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
        Override the format guessed from the extension.
    preset : {"label_studio", "doccano", "prodigy", "semeval2014", "semeval2016", "compact", "acat"}
        Fill in the paths of a known tool or format; explicit arguments override it.
    missing : {"empty", "skip"}
        Whether an empty annotation means "finished, nothing to mark" (default) or "not done".

    Returns
    -------
    dict
        ``{annotator: {item: annotation}}``, ready for `Agreement`.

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
    check_choice("missing", missing, MISSING_MODES)
    opts = _with_preset(dict(item=item, annotator=annotator, units=units, fields=fields, group=group,
                             annotator_columns=annotator_columns, parse=parse, sep=sep, recode=recode,
                             where=where, text=text, record=record, sheet=sheet, tags=tags, format=format),
                        preset, scheme)
    collector = Collector(missing)
    for name, src in _sources(source):
        read_source(src, name, scheme, opts, collector)
    if not any(collector.out.values()):
        raise errors.no_annotations()
    _warn_about(collector)
    return collector.out


def _warn_about(collector: Collector) -> None:
    if collector.merged:
        warnings.warn(f"{collector.merged} annotation(s) of an item that the same annotator had already annotated "
                      f"were merged with the first one (for example a task annotated twice); check that this is "
                      f"intended", UserWarning, stacklevel=3)
    if collector.mismatches:
        field, text, start, end, found = collector.mismatches[0]
        warnings.warn(f"{len(collector.mismatches)} span(s) have text that differs from the item text at their "
                      f"offsets, e.g. {field} {text!r} at [{start}, {end}] where the text reads {found!r}; spans are "
                      f"compared by offsets, so check the offsets", UserWarning, stacklevel=3)
