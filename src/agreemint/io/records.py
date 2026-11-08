"""Reading the records of one file (internal)."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from .. import errors
from ..utils import require
from .paths import get
from .values import clean

__all__ = ["format_of", "read_records", "read_labels", "frame_records", "is_frame"]

EXTENSIONS = {"jsonl": "jsonl", "ndjson": "jsonl", "tsv": "tsv", "tab": "tsv", "csv": "csv", "txt": "csv",
              "xml": "xml", "xlsx": "excel", "xlsm": "excel", "xls": "excel", "parquet": "parquet",
              "pq": "parquet", "conll": "conll", "bio": "conll", "iob": "conll", "json": "json", "xmi": "xmi"}
SNIFFED_DELIMITERS = ",;\t|"
SNIFF_BYTES = 4096
TABLE_ENGINES = {"excel": "openpyxl", "parquet": "pyarrow"}


def format_of(path: str, format: str | None) -> str:
    """The format of a path: the ``format`` given, ``"brat"`` for a folder, else from the extension."""
    if format:
        return format.lower()
    if os.path.isdir(path):
        return "brat"
    return EXTENSIONS.get(Path(path).suffix.lower().lstrip("."), "json")


def is_frame(x) -> bool:
    """Whether ``x`` looks like a pandas data frame."""
    return hasattr(x, "to_dict") and hasattr(x, "columns")


def frame_records(df) -> list[dict]:
    """The rows of a data frame as cleaned dicts."""
    return [{str(k): clean(v) for k, v in r.items()} for r in df.to_dict("records")]


def _delimiter(fh, path: str, fmt: str) -> str:
    if fmt == "tsv":
        return "\t"
    # Only .txt files have their delimiter guessed from a sample; .csv files use commas.
    if not path.lower().endswith(".txt"):
        return ","
    sample = fh.read(SNIFF_BYTES)
    fh.seek(0)
    try:
        return csv.Sniffer().sniff(sample, delimiters=SNIFFED_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _delimited_records(path: str, fmt: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh, delimiter=_delimiter(fh, path, fmt))
        return [{k.strip() if k else k: v for k, v in row.items()} for row in reader]


def _table_records(path: str, fmt: str, sheet) -> list[dict]:
    pd = require("pandas", f"reading {fmt} files", f"pandas {TABLE_ENGINES[fmt]}")
    df = pd.read_excel(path, sheet_name=sheet or 0) if fmt == "excel" else pd.read_parquet(path)
    return frame_records(df)


def xml_root(path):
    """The root element of an XML file, parsed with defusedxml when it is installed, else the standard library."""
    try:
        from defusedxml import ElementTree
    except ImportError:
        import xml.etree.ElementTree as ElementTree
    try:
        return ElementTree.parse(path).getroot()
    except Exception as e:
        raise errors.invalid_xml(path, e) from None


def _xml_records(path: str, record) -> list:
    root = xml_root(path)
    return list(root.iterfind(record)) if record else list(root)


def _json_lines(text: str, path: str, whole_error=None) -> list:
    records = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise errors.invalid_json(path, n, e, whole_error) from None
    return records


def _json_records(path: str, fmt: str, record) -> list:
    with open(path, encoding="utf-8-sig") as fh:
        text = fh.read()
    if fmt == "jsonl":
        data = _json_lines(text, path)
    else:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as whole:
            data = _json_lines(text, path, whole)
    if record:
        data = get(data, record)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise errors.not_a_record_list(path, record)
    return data


def read_records(path, *, format: str | None = None, record: str | None = None, sheet=None) -> list:
    """
    The records of a file: rows of a CSV, TSV or Excel sheet, objects of a JSON or JSON Lines file, or
    elements of an XML file.
    """
    path = os.fspath(path)
    fmt = format_of(path, format)
    if fmt in ("csv", "tsv"):
        return _delimited_records(path, fmt)
    if fmt in TABLE_ENGINES:
        return _table_records(path, fmt, sheet)
    if fmt == "xml":
        return _xml_records(path, record)
    if fmt in ("json", "jsonl"):
        return _json_records(path, fmt, record)
    raise errors.no_record_reader(path, fmt)


def read_labels(path) -> list[str]:
    """Read a list of labels, one per line (lines starting with ``#`` are comments)."""
    with open(path, encoding="utf-8-sig") as fh:
        return [line.strip() for line in fh if line.strip() and not line.lstrip().startswith("#")]
