"""Standoff and compact formats: CoNLL, brat, BIO tags and the compact ABSA strings (internal)."""
from __future__ import annotations

import re
import warnings
from collections.abc import Sequence
from pathlib import Path

from .. import errors
from .values import to_flag

__all__ = ["read_conll", "read_brat", "bio_to_spans", "parse_compact", "COMPACT_TASKS"]

COMPACT_TASKS = ("acsa", "clause", "atsa", "aste")
COMPACT_EMPTY = ("nan", "none", "[]")
SPAN_PATTERN = re.compile(r"[\s:]*(.*?)\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]")
CLAUSE_PATTERN = re.compile(r"\{(.*)\}\s*$", re.S)
SENTENCE_ID = re.compile(r"#\s*(?:sent_id|id|doc_id)\s*[=:]\s*(.+)")
TAG = re.compile(r"^(?:O|[BIESLU](?:-.+)?)$", re.I)
DEFAULT_CONLL_COLUMNS = (0, -1)
SINGLE_TOKEN = ("S", "U")
LAST_TOKEN = ("E", "L")
BEGIN = ("B",) + SINGLE_TOKEN
# Prefixes of the untyped tags ("B", "I", ...) that start or continue a span.
SPAN_PREFIXES = ("B", "I", "M") + SINGLE_TOKEN + LAST_TOKEN


class _Sentences:
    def __init__(self):
        self.out = {}
        self.seen = {}
        self._reset()

    def _reset(self):
        self.tokens, self.tags, self.sentence_id = [], [], None

    def add(self, token, tag):
        """Add one token line to the current sentence."""
        self.tokens.append(token)
        self.tags.append(tag)

    def flush(self):
        """Close the current sentence, if any."""
        if self.tokens:
            self.out[self._key()] = bio_to_spans(self.tokens, self.tags)
        self._reset()

    def _key(self) -> str:
        if self.sentence_id is not None:
            if self.sentence_id in self.out:
                raise errors.duplicate_sentence_id(self.sentence_id)
            return self.sentence_id
        text = " ".join(self.tokens)
        self.seen[text] = self.seen.get(text, 0) + 1
        return text if self.seen[text] == 1 else f"{text} #{self.seen[text]}"


def _columns(line: str) -> list[str]:
    return line.split("\t") if "\t" in line else line.split()


def _is_comment(line: str, columns: list[str], tag_column: int, sentences: _Sentences) -> bool:
    if not line.startswith("#") or sentences.tokens:
        return False
    try:
        return len(columns) < 2 or not TAG.match(columns[tag_column])
    except IndexError:
        return True


def read_conll(path, tags, scheme=None) -> dict:
    """
    Read a CoNLL file with BIO-style tags as ``{sentence id: spans}``.

    Spans are ``(span, type)`` pairs, or bare spans for a scheme with a single span field (``am.ate()``,
    ``am.spans(typed=False)``), whose units have no type.
    """
    token_column, tag_column = tags if tags is not None else DEFAULT_CONLL_COLUMNS
    sentences = _Sentences()
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.rstrip("\n")
            columns = _columns(line)
            if not line.strip():
                sentences.flush()
            elif _is_comment(line, columns, tag_column, sentences):
                m = SENTENCE_ID.match(line)
                if m:
                    sentences.sentence_id = m.group(1).strip()
            elif not line.startswith("-DOCSTART-"):
                sentences.add(columns[token_column], columns[tag_column])
    sentences.flush()
    return {key: fit_spans(spans, scheme) for key, spans in sentences.out.items()}


def fit_spans(spans: list, scheme) -> list:
    """``(span, type)`` pairs as a scheme takes them: bare spans when its only field is a span."""
    if scheme is not None and len(scheme.fields) == 1 and scheme.spans:
        return [span for span, _ in spans]
    return spans


def _brat_entity(line: str):
    entity_id, info, text = (line.split("\t") + ["", ""])[:3]
    kind, _, offsets = info.partition(" ")
    pieces = [tuple(map(int, p.split())) for p in offsets.split(";") if p.strip()]
    if not pieces:
        raise errors.bad_brat_line(line)
    return entity_id, ((text, pieces[0][0], pieces[-1][1]), kind), len(pieces) > 1


def _brat_relation(line: str):
    _, info = line.split("\t")[:2]
    relation, *arguments = info.split()
    roles = dict(a.split(":", 1) for a in arguments)
    return relation, roles.get("Arg1"), roles.get("Arg2")


def _brat_document(path: Path, relations: bool) -> tuple[list, int]:
    entities, links, discontinuous = {}, [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("T"):
            entity_id, entity, split = _brat_entity(line)
            entities[entity_id] = entity
            discontinuous += split
        elif line.startswith("R"):
            links.append(_brat_relation(line))
    if not relations:
        return list(entities.values()), discontinuous
    return [(entities[h][0], entities[h][1], r, entities[t][0], entities[t][1]) for r, h, t in links
            if h in entities and t in entities], discontinuous


def read_brat(directory, scheme) -> dict:
    """
    Read a folder of brat ``.ann`` files as ``{document: entities or relations}``.

    A discontinuous entity (``T1 Food 4 9;18 23``) is read as one span from its first start to its last end,
    with a warning, as spans have a single range.
    """
    relations = scheme is not None and "relation" in scheme.fields
    files = sorted(Path(directory).glob("*.ann"))
    if not files:
        raise errors.no_ann_files(directory)
    out, discontinuous = {}, 0
    for f in files:
        units, split = _brat_document(f, relations)
        out[f.stem] = units if relations else fit_spans(units, scheme)
        discontinuous += split
    if discontinuous:
        warnings.warn(f"{discontinuous} discontinuous brat entit{'y was' if discontinuous == 1 else 'ies were'} read "
                      f"as one span from the first start to the last end in {directory}", UserWarning, stacklevel=4)
    return out


# Character offset of each token in the text obtained by joining the tokens with single spaces.
def _token_starts(tokens: Sequence[str]) -> list[int]:
    starts, position = [], 0
    for token in tokens:
        starts.append(position)
        position += len(token) + 1
    return starts


# 'B-PER' -> ('B', 'PER'); 'O' -> ('O', '').
def _split_tag(tag) -> tuple[str, str]:
    tag = str(tag)
    prefix, _, kind = tag.partition("-") if "-" in tag else (tag, "", "")
    return prefix.upper(), kind


def bio_to_spans(tokens: Sequence[str], tags: Sequence[str], *, char_offsets: bool = True) -> list[tuple]:
    """
    Turn tokens and BIO, IOB1, BIOES or BILOU tags into ``(span, type)`` tuples.

    Tags without a type (``"B"``, ``"I"``, ``"O"``, as in aspect and opinion term extraction) give spans
    whose type is None.

    Parameters
    ----------
    tokens : sequence of str
    tags : sequence of str
        One tag per token, such as ``"B-PER"``, ``"I-PER"`` or ``"O"``, or ``"B"`` and ``"I"`` without a type.
    char_offsets : bool
        Give spans as ``(text, start, end)`` with character offsets in the text obtained by joining
        the tokens with spaces; otherwise as text only.

    Returns
    -------
    list of tuple

    Examples
    --------
    >>> bio_to_spans(["Maria", "Pop", "works"], ["B-PER", "I-PER", "O"])
    [(('Maria Pop', 0, 9), 'PER')]
    >>> bio_to_spans(["the", "pizza", "crust"], ["O", "B", "I"])
    [(('pizza crust', 4, 15), None)]
    """
    if len(tokens) != len(tags):
        raise errors.tokens_tags_mismatch(len(tokens), len(tags))
    starts = _token_starts(tokens)
    spans, current = [], None

    def close():
        if current is not None:
            i, j, kind = current
            text = " ".join(tokens[i:j + 1])
            start, end = (starts[i], starts[j] + len(tokens[j])) if char_offsets else (i, j + 1)
            spans.append(((text, start, end), kind))
        return None

    for k, tag in enumerate(tags):
        prefix, kind = _split_tag(tag)
        if prefix == "O" or (not kind and prefix not in SPAN_PREFIXES):
            current = close()
            continue
        kind = kind or None
        # A new span starts at B (or S/U), at an I without an open span (IOB1), or when the type changes.
        if prefix in BEGIN or current is None or current[2] != kind:
            current = close()
            current = [k, k, kind]
        else:
            current[1] = k
        # S/U tags are one-token spans and E/L tags end the open span (BIOES, BILOU).
        if prefix in SINGLE_TOKEN or prefix in LAST_TOKEN:
            current = close()
    close()
    return spans


def _category_entries(task: str, s: str) -> list[str]:
    if task == "acsa":
        return s.split(";")
    entries = []
    for segment in s.split("||"):
        m = CLAUSE_PATTERN.search(segment)
        if m:
            entries.extend(m.group(1).split(";"))
    return entries


def _entries(entries) -> list[str]:
    return [e.strip() for e in entries if e.strip()]


def _category_tuples(task: str, entries) -> list[tuple]:
    out = []
    for entry in _entries(entries):
        parts = [p.strip() for p in entry.split(":")]
        if len(parts) < 2 or not parts[0] or not parts[1]:
            raise errors.unreadable_compact_entry(task, entry)
        implicit = to_flag(parts[2]) if len(parts) > 2 and parts[2] else None
        out.append((parts[0], parts[1], implicit))
    return out


def _span_tuples(task: str, s: str) -> list[tuple]:
    needed = 1 if task == "atsa" else 2
    out = []
    for entry in _entries(s.split(";")):
        identity, _, label = entry.rpartition(":")
        spans = [(t, int(a), int(b)) for t, a, b in SPAN_PATTERN.findall(identity)]
        if len(spans) != needed or not label.strip():
            raise errors.unreadable_compact_entry(task, entry)
        out.append((*spans, label.strip()))
    return out


def parse_compact(task: str, s: str | None) -> list[tuple]:
    """
    Parse one cell of the compact ACAT export into tuples.

    ACSA cells read ``"food: positive; price: negative"`` (with an optional third part, the implicit
    flag); ATSA cells ``"pizza [4, 9]: positive"``; ASTE cells name two spans before the polarity.

    Examples
    --------
    >>> parse_compact("atsa", "pizza [4, 9]: positive; service [28, 35]: negative")
    [(('pizza', 4, 9), 'positive'), (('service', 28, 35), 'negative')]
    """
    task = task.lower()
    if task not in COMPACT_TASKS:
        raise errors.unknown_name("compact-format task", task, COMPACT_TASKS)
    s = "" if s is None else str(s).strip()
    if not s or s.lower() in COMPACT_EMPTY:
        return []
    if task in ("acsa", "clause"):
        return _category_tuples(task, _category_entries(task, s))
    return _span_tuples(task, s)


parse_acat = parse_compact
