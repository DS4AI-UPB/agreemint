from __future__ import annotations

import glob
import os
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
    check_choice("missing", missing, MISSING_MODES)
    opts = _with_preset(dict(item=item, annotator=annotator, units=units, fields=fields, group=group,
                             annotator_columns=annotator_columns, parse=parse, sep=sep, recode=recode,
                             where=where, text=text, record=record, sheet=sheet, tags=tags, format=format),
                        preset, scheme)
    collector = Collector(missing)
    for name, src in _sources(source):
        read_source(src, name, scheme, opts, collector)
    if not collector.out:
        raise errors.no_annotations()
    return collector.out
