"""The layouts of `read`: long, nested, grouped, wide and tagged records (internal)."""
from __future__ import annotations

import os
from collections.abc import Hashable, Mapping
from pathlib import Path

from .. import errors
from ..utils import first_present
from .cells import CellReader
from .collect import Collector, add_path, cell_annotation, units_annotation
from .extract import Extractor
from .formats import (TUPLE_SEPARATOR, WEBANNO_HEADER, bio_to_spans, fit_spans, is_acos_line, read_acos_tsv,
                      read_brat, read_conll, read_sentence_tuples, read_webanno, read_xmi)
from .paths import describe_keys, get, get_list, guess, has, lists_units
from .records import format_of, frame_records, read_records
from .values import clean

__all__ = ["read_source", "source_format", "STANDOFF_FORMATS"]

#: Formats read as a whole, without a layout: brat folders, CoNLL, INCEpTION and WebAnno TSV, sentence####tuples, the
#: TSV files of the ACOS datasets and UIMA CAS XMI.
STANDOFF_FORMATS = ("brat", "conll", "webanno", "tuples", "acos", "xmi")
#: How the read summary names those formats.
FORMAT_NAMES = {"acos": "acos tsv", "xmi": "uima xmi"}
ITEM_GUESSES = ("id", "item", "item_id", "sentence_id", "sent_id", "doc_id", "document_id", "sid", "@id", "text")
ANNOTATOR_GUESSES = ("annotator", "annotator_id", "coder", "rater", "user", "username", "_annotator_id",
                     "completed_by")
CANCELLED_KEYS = ("was_cancelled", "cancelled")
USER_KEYS = ("email", "id", "username")


def _file_name(path: str) -> str:
    return Path(path).name if os.path.isdir(path) else Path(path).stem


def _is_cancelled(block) -> bool:
    return isinstance(block, Mapping) and any(block.get(k) for k in CANCELLED_KEYS)


def _annotator_value(v):
    if isinstance(v, Mapping):
        return first_present(v, USER_KEYS)
    return v


class _RecordsReader:
    def __init__(self, records: list, src, name, file_name, scheme, opts: dict, collector: Collector):
        self.records, self.scheme, self.opts, self.collector = records, scheme, opts, collector
        self.location = f" in {src}" if isinstance(src, str) else ""
        self.default_name = name or file_name
        self.name = name
        self.first = records[0]
        self.item_path = self._item_path()
        self.single = bool(scheme is not None and scheme.single)
        self.cell = CellReader(opts["parse"], opts["sep"], scheme)
        self.extract = self._extractor()
        self.annotator_path = None
        # The mapping of units given as dicts, which the scheme resolves as it reads them (see _record_unit_keys).
        self.unit_fields: dict = {}
        self.unit_notes: list = []
        self._unit_keys: set = set()

    def _item_path(self):
        path = guess(self.first, ITEM_GUESSES, "item", self.opts["item"])
        if path is None:
            raise errors.unknown_item_field(self.location, describe_keys(self.first))
        return path

    def _extractor(self) -> Extractor:
        opts = self.opts
        if opts["fields"] is None and (opts["units"] is not None or opts["annotator_columns"] is not None):
            return Extractor.raw(self.scheme, opts["recode"], opts["text"])
        return Extractor(self.scheme, opts["fields"], opts["recode"], opts["text"])

    def _item(self, record):
        item = clean(get(record, self.item_path))
        if item is None:
            raise errors.record_without_item(self.item_path, self.location)
        if not isinstance(item, Hashable):
            raise errors.item_not_one_value(self.item_path, item, self.location)
        return item

    @property
    def layout(self) -> str:
        """The name of the layout the arguments select."""
        opts = self.opts
        if opts["annotator_columns"] is not None:
            return "wide"
        if opts["tags"] is not None:
            return "tagged tokens"
        if opts["group"] is not None:
            return "grouped"
        return "nested" if opts["units"] is not None else "long"

    def read(self) -> None:
        """Read every record of one source into the collector."""
        if self.opts["annotator_columns"] is not None:
            self._read_wide()
        else:
            self.annotator_path = self._annotator_path()
            for record in self.records:
                self._read_record(record, self._item(record))
        if self.extract.raw:
            self.collector.found(self.layout, self.unit_fields, self.unit_notes)
        else:
            self.collector.found(self.layout, self.extract.mapping, self.extract.notes)

    def _keep_text(self, record, item) -> None:
        if self.opts["text"] is not None:
            text = get(record, self.opts["text"])
            if isinstance(text, str):
                self.collector.texts.setdefault(item, text)

    def _annotator_columns(self) -> dict:
        columns = self.opts["annotator_columns"]
        columns = dict(columns) if isinstance(columns, Mapping) else {str(c): c for c in columns}
        absent = [c for c in columns.values() if not has(self.first, c)]
        if absent:
            raise errors.columns_not_found(absent, self.location, describe_keys(self.first))
        return columns

    def _read_wide(self) -> None:
        columns = self._annotator_columns()
        for record in self.records:
            item = self._item(record)
            self._keep_text(record, item)
            for annotator, column in columns.items():
                annotation = cell_annotation(clean(get(record, column)), self.single, self.cell, self.extract, record)
                self.collector.add(annotator, item, annotation, self.single)

    def _annotator_path(self):
        path, grouped = self.opts["annotator"], self.opts["group"] is not None
        if path is None and not grouped and self.name is None:
            return guess(self.first, ANNOTATOR_GUESSES, "annotator", None)
        if path is not None and not grouped:
            guess(self.first, (), "annotator", path)
        return path

    def _who(self, obj) -> str:
        if self.annotator_path is None:
            if self.default_name is None:
                raise errors.unknown_annotator_field()
            return self.default_name
        annotator = _annotator_value(clean(get(obj, self.annotator_path)))
        if annotator is None:
            raise errors.record_without_annotator(self.annotator_path)
        return str(annotator)

    def _read_record(self, record, item) -> None:
        # The arguments given select the layout: token/tag columns, per-annotator blocks, a list of units inside
        # the record, or (by default) one unit per record.
        self._keep_text(record, item)
        tags = self.opts["tags"]
        # Integer tags are CoNLL column numbers, handled when the file is opened, not per record.
        if tags is not None and not isinstance(tags[0], int):
            self._read_tags(record, item, tags)
        elif self.opts["group"] is not None:
            self._read_grouped(record, item)
        elif self.opts["units"] is not None:
            self._read_nested(record, item, record)
        else:
            self._read_long(record, item)

    def _read_tags(self, record, item, tags) -> None:
        tokens, labels = get(record, tags[0]), get(record, tags[1])
        if tokens is None or labels is None:
            raise errors.tags_not_found(tags, self.location)
        # With the item text, tokens are aligned to its characters, whatever tokenisation each annotator used.
        text = get(record, self.opts["text"]) if self.opts["text"] is not None else None
        spans = bio_to_spans(tokens, labels, text=text if isinstance(text, str) else None)
        self.collector.add(self._who(record), item, fit_spans(spans, self.scheme))

    def _read_grouped(self, record, item) -> None:
        for block in get_list(record, self.opts["group"], lambda v: None) or []:
            if not _is_cancelled(block):
                self._read_nested(block, item, record)

    def _read_nested(self, holder, item, record) -> None:
        path = self.opts["units"]
        # A record without a list of units is an item the annotator has not done.
        if path is not None and (not lists_units(holder, path) or (callable(path) and path(holder) is None)):
            self.collector.bucket(self._who(holder))
            return
        units = get_list(holder, path, self.cell) if path is not None else [holder]
        if self.extract.raw and self.scheme is not None:
            self._record_unit_keys(units)
        annotation = units_annotation(units, self.single, self.extract, record)
        self.collector.add(self._who(holder), item, annotation, self.single)

    def _record_unit_keys(self, units) -> None:
        # Units given as dicts are resolved by the scheme as it reads them, one by one; the summary lists every name
        # a field was read from, looked up once for each set of keys.
        for unit in units or []:
            keys = frozenset(unit) if isinstance(unit, Mapping) else None
            if keys is None or keys in self._unit_keys:
                continue
            self._unit_keys.add(keys)
            found, notes = self.scheme.resolve_keys(unit)
            for field, key in found.items():
                add_path(self.unit_fields, field, key)
            self.unit_notes += [n for n in notes if n not in self.unit_notes]

    def _read_long(self, record, item) -> None:
        unit = self.extract(record, record)
        annotator = self._who(record)
        if self.single:
            value = unit.get(self.scheme.fields[0]) if isinstance(unit, Mapping) else unit
            self.collector.add(annotator, item, value, self.single)
        else:
            self.collector.add_unit(annotator, item, unit)


def _records(src, opts) -> list:
    if isinstance(src, str):
        return read_records(src, format=opts["format"], record=opts["record"], sheet=opts["sheet"])
    if hasattr(src, "to_dict"):
        return frame_records(src)
    return list(src)


def _first_line(path: str) -> str:
    try:
        with open(path, encoding="utf-8-sig") as fh:
            return next((line for line in fh if line.strip()), "")
    except (OSError, UnicodeDecodeError):
        return ""


def _content_format(path: str, fmt: str) -> str:
    """WebAnno TSV, ACOS and sentence-tuple files share extensions with tables; their first line tells them apart."""
    if fmt == "tsv" and _first_line(path).startswith(WEBANNO_HEADER):
        return "webanno"
    if fmt == "tsv" and is_acos_line(_first_line(path)):
        return "acos"
    if fmt == "csv" and path.lower().endswith(".txt") and TUPLE_SEPARATOR in _first_line(path):
        return "tuples"
    return fmt


def source_format(path: str, format: str | None = None) -> str:
    """The format of a file or folder: ``format`` if given, else its extension and, for TSV and .txt, its first line."""
    return format_of(path, format) if format else _content_format(path, format_of(path, None))


def read_source(src, name, scheme, opts: dict, collector: Collector) -> None:
    """Read one source (file, folder, data frame or list of records) into the collector."""
    file_name = None
    if isinstance(src, str):
        file_name = _file_name(src)
        fmt = source_format(src, opts["format"])
        if fmt in STANDOFF_FORMATS:
            collector.found(FORMAT_NAMES.get(fmt, fmt))
        if fmt == "brat":
            collector.add_all(name or file_name, read_brat(src, scheme, opts.get("discontinuous", "join")))
            return
        if fmt == "conll":
            collector.add_all(name or file_name, read_conll(src, opts["tags"], scheme))
            return
        if fmt == "webanno":
            collector.add_all(name or file_name, read_webanno(src, opts.get("layer"), scheme))
            return
        if fmt == "tuples":
            collector.add_all(name or file_name, read_sentence_tuples(src, scheme, texts=collector.texts))
            return
        if fmt == "acos":
            collector.add_all(name or file_name, read_acos_tsv(src, scheme, texts=collector.texts))
            return
        if fmt == "xmi":
            collector.add_all(name or file_name, read_xmi(src, opts.get("layer"), scheme))
            return
    records = _records(src, opts)
    if opts["where"] is not None:
        records = [r for r in records if opts["where"](r)]
    if records:
        reader = _RecordsReader(records, src, name, file_name, scheme, opts, collector)
        reader.read()
        collector.mismatches.extend(reader.extract.mismatches)
