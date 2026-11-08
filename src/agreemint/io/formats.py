"""Standoff and compact formats: CoNLL, brat, BIO tags and the compact ABSA strings (internal)."""
from __future__ import annotations

import ast
import re
import warnings
from collections.abc import Sequence
from pathlib import Path

from .. import errors
from ..text import align_tokens
from .values import to_flag

__all__ = ["read_conll", "read_brat", "read_webanno", "read_sentence_tuples", "bio_to_spans", "parse_compact",
           "COMPACT_TASKS", "DISCONTINUOUS_MODES", "WEBANNO_HEADER", "TUPLE_SEPARATOR"]

COMPACT_TASKS = ("acsa", "clause", "atsa", "aste")
COMPACT_EMPTY = ("nan", "none", "[]")
SPAN_PATTERN = re.compile(r"[\s:]*(.*?)\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]")
CLAUSE_PATTERN = re.compile(r"\{(.*)\}\s*$", re.S)
SENTENCE_ID = re.compile(r"#\s*(?:sent_id|id|doc_id)\s*[=:]\s*(.+)")
TAG = re.compile(r"^(?:O|[BIESLU](?:-.+)?)$", re.I)
DEFAULT_CONLL_COLUMNS = (0, -1)
#: How a discontinuous brat entity is read: one span from its first start to its last end, its first fragment,
#: one span per fragment, or an error.
DISCONTINUOUS_MODES = ("join", "first", "split", "error")
#: First line of an INCEpTION or WebAnno TSV 3 file.
WEBANNO_HEADER = "#FORMAT=WebAnno TSV 3"
WEBANNO_RESERVED = re.compile(r"\\(->|.)")
WEBANNO_LABEL = re.compile(r"^(.*?)(?:\[(\d+)\])?$", re.S)
#: Separator between a sentence and its tuples in the ASTE, TASD, ASQP and ACOS line files.
TUPLE_SEPARATOR = "####"
#: Polarities of ASTE-Data-V2.
SHORT_POLARITIES = {"POS": "positive", "NEG": "negative", "NEU": "neutral"}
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
    if not (isinstance(token_column, int) and isinstance(tag_column, int)):
        raise errors.conll_columns_not_numbers(tags)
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
    return entity_id, kind, text, pieces


def _fragment_texts(text, pieces: list) -> list:
    """The text of each fragment; brat joins the fragments of an entity with single spaces."""
    lengths = [end - start for start, end in pieces]
    if len(text) != sum(lengths) + len(pieces) - 1:
        return [None] * len(pieces)
    out, at = [], 0
    for n in lengths:
        out.append(text[at:at + n])
        at += n + 1
    return out


def _brat_spans(kind, text, pieces: list, mode: str, where: str) -> list:
    """The ``(span, type)`` units of one entity; for relations, the first one stands for the entity."""
    if len(pieces) == 1:
        return [((text, *pieces[0]), kind)]
    if mode == "error":
        raise errors.discontinuous_brat_entity(where)
    if mode == "join":
        return [((text, pieces[0][0], pieces[-1][1]), kind)]
    spans = [((t, start, end), kind) for t, (start, end) in zip(_fragment_texts(text, pieces), pieces)]
    return spans[:1] if mode == "first" else spans


def _brat_relation(line: str):
    _, info = line.split("\t")[:2]
    relation, *arguments = info.split()
    roles = dict(a.split(":", 1) for a in arguments)
    return relation, roles.get("Arg1"), roles.get("Arg2")


def _brat_event(line: str):
    """``(id, type, trigger id, [(role, argument id)])`` of an event line; ``Theme2`` is the role ``Theme``."""
    event_id, info = line.split("\t")[:2]
    kind, *arguments = info.split()
    kind, _, trigger = kind.partition(":")
    roles = [(re.sub(r"\d+$", "", role), argument) for role, _, argument in (a.partition(":") for a in arguments)]
    return event_id, kind, trigger, roles


def _brat_attribute(line: str):
    """``(annotation id, name, value)`` of an attribute line; a binary attribute has the value True."""
    _, info = line.split("\t")[:2]
    name, target, *value = info.split()
    return target, name, value[0] if value else True


class _BratDocument:
    """The annotations of one ``.ann`` file: entities, relations, events and the attributes of any of them."""
    def __init__(self, path: Path, mode: str):
        self.entities, self.links, self.events, self.attributes, self.discontinuous = {}, [], {}, {}, 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("T"):
                entity_id, kind, text, pieces = _brat_entity(line)
                self.entities[entity_id] = _brat_spans(kind, text, pieces, mode, f"{path}: {entity_id}")
                self.discontinuous += len(pieces) > 1
            elif line.startswith("R"):
                self.links.append(_brat_relation(line))
            elif line.startswith("E"):
                event_id, kind, trigger, roles = _brat_event(line)
                self.events[event_id] = (kind, trigger, roles)
            elif line.startswith(("A", "M")):
                target, name, value = _brat_attribute(line)
                self.attributes.setdefault(target, {})[name] = value

    def _attributes(self, annotation_id: str, fields) -> dict:
        """The attributes of an annotation that the scheme has a field for (matched without regard to case)."""
        named = {f.lower(): f for f in fields}
        return {named[name.lower()]: value for name, value in self.attributes.get(annotation_id, {}).items()
                if name.lower() in named}

    def _span_of(self, annotation_id: str):
        if annotation_id in self.events:                    # an event as an argument stands for its trigger
            annotation_id = self.events[annotation_id][1]
        found = self.entities.get(annotation_id)
        return found[0][0] if found else None

    def relations(self) -> list:
        entities = self.entities
        return [(entities[h][0][0], entities[h][0][1], r, entities[t][0][0], entities[t][0][1])
                for r, h, t in self.links if h in entities and t in entities]

    def event_units(self, fields) -> list:
        # One unit per argument of an event, (trigger, event, argument, role), with the event's attributes; an event
        # without arguments is one unit with its trigger alone.
        units = []
        for event_id, (kind, trigger, roles) in self.events.items():
            base = {"trigger": self._span_of(trigger), "event": kind, **self._attributes(event_id, fields)}
            arguments = [(role, self._span_of(argument)) for role, argument in roles] or [(None, None)]
            units += [{**base, "argument": span, "role": role} for role, span in arguments]
        return units

    def entity_units(self, scheme) -> list:
        units = [(unit, entity_id) for entity_id, found in self.entities.items() for unit in found
                 if entity_id not in self._triggers]
        if scheme is None or not any(self._attributes(i, scheme.fields) for _, i in units):
            return [unit for unit, _ in units]
        span_field = scheme.spans[0] if scheme.spans else scheme.fields[0]
        type_field = scheme.label or next((f for f in scheme.fields if f != span_field), None)
        return [{span_field: span, **({type_field: kind} if type_field else {}), **self._attributes(i, scheme.fields)}
                for (span, kind), i in units]

    @property
    def _triggers(self) -> set:
        return {trigger for _, trigger, _ in self.events.values()}


def read_brat(directory, scheme, discontinuous: str = "join") -> dict:
    """
    Read a folder of brat ``.ann`` files as ``{document: entities, relations or events}``.

    What is read follows the scheme: relations for a scheme with a ``relation`` field (`agreemint.relations`),
    events for one with a ``trigger`` field, one unit ``(trigger, event, argument, role)`` per argument of an event
    (an event as an argument stands for its trigger, and ``Theme2`` is the role ``Theme``), and entities
    otherwise; entity triggers of events are not entities. Attributes (``A1 Negation E1``, ``A2 Confidence T1
    High``) fill the fields of the same name, without regard to case: True for a binary attribute, else its value.

    A discontinuous entity (``T1 Food 4 9;18 23``) is read as ``discontinuous`` says (see `DISCONTINUOUS_MODES`):
    by default as one span from its first start to its last end, with a warning, as spans have a single range.
    """
    fields = scheme.fields if scheme is not None else ()
    files = sorted(Path(directory).glob("*.ann"))
    if not files:
        raise errors.no_ann_files(directory)
    out, count = {}, 0
    for f in files:
        document = _BratDocument(f, discontinuous)
        if "trigger" in fields:
            out[f.stem] = document.event_units(fields)
        elif "relation" in fields:
            out[f.stem] = document.relations()
        else:
            units = document.entity_units(scheme)
            out[f.stem] = units if units and isinstance(units[0], dict) else fit_spans(units, scheme)
        count += document.discontinuous
    if count and discontinuous == "join":
        warnings.warn(f"{count} discontinuous brat entit{'y was' if count == 1 else 'ies were'} read as one span "
                      f"from the first start to the last end in {directory}; discontinuous='first' or 'split' "
                      f"reads the fragments instead", UserWarning, stacklevel=4)
    return out


class _SentenceKeys:
    """Item keys of the sentences of one file: the sentence id, or the text (numbered when it repeats)."""
    def __init__(self):
        self.used, self.seen = set(), {}

    def key(self, text: str, sentence_id=None) -> str:
        if sentence_id is not None:
            if sentence_id in self.used:
                raise errors.duplicate_sentence_id(sentence_id)
            self.used.add(sentence_id)
            return sentence_id
        self.seen[text] = self.seen.get(text, 0) + 1
        return text if self.seen[text] == 1 else f"{text} #{self.seen[text]}"


def read_sentence_tuples(path, scheme=None, texts: dict | None = None) -> dict:
    """
    Read a file with one sentence per line, followed by ``####`` and its tuples, as ``{sentence: tuples}``.

    This is the format of the ASTE, TASD, ASQP and ACOS datasets. Two notations are read. ASTE-Data-V2
    (Xu et al. 2020) gives token indices and short polarities, ``The food is great .####[([1], [3], 'POS')]``:
    the aspect and the opinion become spans with character offsets in the sentence (its tokens joined by single
    spaces) and the polarity is spelled out. The others give the elements as text, in the order of the scheme's
    fields, such as ``the food is great####[['food', 'food quality', 'positive', 'great']]`` for ASQP and ACOS
    (``NULL`` marks an implicit element). The sentence of each item is added to ``texts`` when it is given.

    Examples
    --------
    >>> import tempfile, os
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = os.path.join(folder, "aste.txt")
    ...     _ = open(path, "w").write("The food is great .####[([1], [3], 'POS')]")
    ...     read_sentence_tuples(path)
    {'The food is great .': [(('food', 4, 8), ('great', 12, 17), 'positive')]}
    """
    keys, out = _SentenceKeys(), {}
    with open(path, encoding="utf-8-sig") as fh:
        for number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            sentence, _, tuples = line.rstrip("\n").partition(TUPLE_SEPARATOR)
            sentence = sentence.strip()
            try:
                values = ast.literal_eval(tuples.strip()) if tuples.strip() else []
            except (ValueError, SyntaxError):
                raise errors.bad_tuple_line(path, number) from None
            key = keys.key(sentence)
            out[key] = [_tuple_of(sentence, v, (path, number)) for v in values]
            if texts is not None:
                texts.setdefault(key, sentence)
    return out


def _tuple_of(sentence: str, value, where: tuple) -> tuple:
    """One tuple of a sentence-tuple file; token indices (ASTE-Data-V2) become spans with offsets."""
    value = tuple(value) if isinstance(value, (list, tuple)) else (value,)
    if len(value) == 3 and all(isinstance(v, list) for v in value[:2]):
        starts = _token_starts(sentence.split())
        tokens = sentence.split()
        spans = []
        for indices in value[:2]:
            if not indices or not all(isinstance(i, int) for i in indices):
                raise errors.bad_tuple_line(*where)
            first, last = min(indices), max(indices)
            if first < 0 or last >= len(tokens):
                raise errors.token_index_out_of_range(*where, len(tokens))
            start, end = starts[first], starts[last] + len(tokens[last])
            spans.append((" ".join(tokens[first:last + 1]), start, end))
        return spans[0], spans[1], SHORT_POLARITIES.get(value[2], value[2])
    return value


def _unescape(text: str) -> str:
    return WEBANNO_RESERVED.sub(lambda m: {"t": "\t", "n": "\n", "r": "\r"}.get(m.group(1), m.group(1)), text)


def _stacked(cell: str) -> list[str]:
    """The annotations of one cell, split at the ``|`` that are not escaped."""
    parts, current, escaped = [], [], False
    for char in cell:
        if escaped:
            current.append("\\" + char)
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == "|":
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    parts.append("".join(current))
    return parts


def _webanno_columns(lines: list[str]) -> list[tuple]:
    """``(layer, feature)`` of each annotation column, from the header; chains and relations hold places."""
    columns = []
    for line in lines:
        if not line.startswith("#T_"):
            continue
        kind, _, spec = line[1:].partition("=")
        layer, *features = spec.split("|")
        if kind == "T_SP":
            columns += [(layer, feature) for feature in features] or [(layer, None)]
        elif kind == "T_CH":
            columns += [(None, None)] * 2
        else:
            columns += [(None, None)] * len(features)
    return columns


def _webanno_column(columns: list[tuple], layer: str | None, path) -> int:
    span_layers = list(dict.fromkeys(name for name, _ in columns if name is not None))
    wanted, _, feature = (layer or "").partition("|")

    def short(name):
        return name.rsplit(".", 1)[-1]

    if wanted:
        matches = [name for name in span_layers if wanted in (name, short(name))]
    else:
        matches = span_layers if len(span_layers) == 1 else [n for n in span_layers if short(n) == "NamedEntity"]
    if len(matches) != 1:
        raise errors.choose_webanno_layer(path, [short(n) for n in span_layers])
    features = [f for name, f in columns if name == matches[0]]
    if not feature:
        feature = "value" if "value" in features else features[0]
    if feature not in features:
        raise errors.choose_webanno_layer(path, [f"{short(matches[0])}|{f}" for f in features if f])
    return columns.index((matches[0], feature))


def read_webanno(path, layer: str | None = None, scheme=None) -> dict:
    """
    Read an INCEpTION or WebAnno TSV 3 file as ``{sentence: (span, label) list}``.

    The spans of one span layer are read, with one of its features as the label. A span is the run of tokens
    that share an annotation (the same label and disambiguation id); offsets are those of the file.

    Parameters
    ----------
    path : str
        The file.
    layer : str, optional
        ``"Layer"`` or ``"Layer|feature"``; the layer by its full or short name (``"NamedEntity"``). By default
        the only span layer, or the named-entity layer, with its ``value`` feature (or its first one).
    scheme : Scheme, optional
        For a scheme with a single span field, the spans are returned without labels.
    """
    with open(path, encoding="utf-8-sig") as fh:
        lines = fh.read().splitlines()
    column = 3 + _webanno_column(_webanno_columns(lines), layer, path)
    keys, out = _SentenceKeys(), {}
    text, sentence_id, tokens = [], None, []

    def flush():
        if tokens:
            out[keys.key(" ".join(t for t, *_ in tokens) if not text else "\n".join(text), sentence_id)] = (
                fit_spans(_webanno_spans(tokens), scheme))

    for line in lines:
        if line.startswith("#Text="):
            if tokens:
                flush()
                text, sentence_id, tokens = [], None, []
            text.append(_unescape(line[len("#Text="):]))
        elif line.startswith("#Sentence.id="):
            if tokens:
                flush()
                text, tokens = [], []
            sentence_id = line[len("#Sentence.id="):]
        elif line and not line.startswith("#"):
            cells = line.split("\t")
            start, _, end = cells[1].partition("-")
            tokens.append((_unescape(cells[2]), int(start), int(end), cells[column] if column < len(cells) else "_"))
    flush()
    return out


def _webanno_spans(tokens: list[tuple]) -> list[tuple]:
    """The ``(span, label)`` pairs of one sentence's tokens: tokens sharing a label and an id form one span."""
    spans: dict = {}
    for position, (_, start, end, cell) in enumerate(tokens):
        if cell == "_":
            continue
        for annotation in _stacked(cell):
            label, number = WEBANNO_LABEL.match(annotation).groups()
            label = None if label == "*" else _unescape(label)
            key = (label, number) if number is not None else (label, f"token {position}")
            spans.setdefault(key, []).append(position)
    out = []
    for (label, _), positions in sorted(spans.items(), key=lambda kv: kv[1][0]):
        first, last = positions[0], positions[-1]
        words = [tokens[first][0]]
        for k in range(first + 1, last + 1):
            words.append((" " if tokens[k][1] > tokens[k - 1][2] else "") + tokens[k][0])
        out.append((("".join(words), tokens[first][1], tokens[last][2]), label))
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


def bio_to_spans(tokens: Sequence[str], tags: Sequence[str], *, char_offsets: bool = True,
                 text: str | None = None) -> list[tuple]:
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
    text : str, optional
        The item text the tokens come from: offsets are then those of the tokens in it (see
        `agreemint.text.align_tokens`), so that annotators who tokenised the text differently get the same
        character offsets for the same words.

    Returns
    -------
    list of tuple

    Examples
    --------
    >>> bio_to_spans(["Maria", "Pop", "works"], ["B-PER", "I-PER", "O"])
    [(('Maria Pop', 0, 9), 'PER')]
    >>> bio_to_spans(["the", "pizza", "crust"], ["O", "B", "I"])
    [(('pizza crust', 4, 15), None)]
    >>> bio_to_spans(["The", "pizza", "'s", "crust"], ["O", "B", "I", "O"], text="The pizza's crust")
    [(("pizza's", 4, 11), None)]
    """
    if len(tokens) != len(tags):
        raise errors.tokens_tags_mismatch(len(tokens), len(tags))
    offsets = align_tokens(text, tokens) if text is not None else None
    starts = _token_starts(tokens)
    spans, current = [], None

    def close():
        if current is not None:
            i, j, kind = current
            if offsets is not None:
                start, end = offsets[i][0], offsets[j][1]
                spans.append(((text[start:end], start, end), kind))
                return None
            words = " ".join(tokens[i:j + 1])
            start, end = (starts[i], starts[j] + len(tokens[j])) if char_offsets else (i, j + 1)
            spans.append(((words, start, end), kind))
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


# ------------------------------------------------------------------------------------- ACOS TSV
#: One quadruple of the original ACOS files: aspect tokens, category, sentiment (0, 1, 2) and opinion tokens.
ACOS_QUAD = re.compile(r"^(-?\d+),(-?\d+)\s+(\S+)\s+([012])\s+(-?\d+),(-?\d+)$")
#: The sentiment codes of the ACOS files (Cai, Xia and Yu 2021).
ACOS_SENTIMENTS = {"0": "negative", "1": "neutral", "2": "positive"}


def is_acos_line(line: str) -> bool:
    """Whether a line is a review followed by tab-separated ACOS quadruples."""
    _, *quads = line.rstrip("\n").split("\t")
    return bool(quads) and all(ACOS_QUAD.match(q.strip()) for q in quads)


def _acos_span(tokens: list, starts: list, first: int, last: int, where: tuple):
    if (first, last) == (-1, -1):
        return None                                   # -1,-1 marks an implicit aspect or opinion (NULL)
    if not 0 <= first < last <= len(tokens):
        raise errors.token_index_out_of_range(*where, len(tokens))
    return " ".join(tokens[first:last]), starts[first], starts[last - 1] + len(tokens[last - 1])


def read_acos_tsv(path, scheme=None, texts: dict | None = None) -> dict:
    """
    Read a file of the original ACOS datasets (Restaurant-ACOS, Laptop-ACOS) as ``{review: quadruples}``.

    Each line holds a tokenised review and, after tabs, its quadruples ``a_start,a_end CATEGORY sentiment
    o_start,o_end``: token positions (end exclusive), with ``-1,-1`` for an implicit aspect or opinion, read as NULL,
    and the sentiment as 0, 1 or 2 for negative, neutral and positive. The quadruples come in the order of the
    `asqp` (and `acos`) scheme, ``(aspect, category, polarity, opinion)``, with the spans as character offsets in the
    review. The review of each item is added to ``texts`` when it is given.

    Examples
    --------
    >>> import tempfile, os
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = os.path.join(folder, "rest16_quad_dev.tsv")
    ...     line = "the food was great .\\t1,2 FOOD#QUALITY 2 3,4\\t-1,-1 SERVICE#GENERAL 0 -1,-1\\n"
    ...     _ = open(path, "w").write(line)
    ...     read_acos_tsv(path)
    {'the food was great .': [(('food', 4, 8), 'food#quality', 'positive', ('great', 13, 18)), \
(None, 'service#general', 'negative', None)]}
    """
    keys, out = _SentenceKeys(), {}
    with open(path, encoding="utf-8-sig") as fh:
        for number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            review, *quads = line.rstrip("\n").split("\t")
            tokens = review.split()
            starts = _token_starts(tokens)
            units = []
            for quad in quads:
                found = ACOS_QUAD.match(quad.strip())
                if found is None:
                    raise errors.bad_acos_line(path, number, quad)
                a0, a1, category, sentiment, o0, o1 = found.groups()
                where = (path, number)
                units.append((_acos_span(tokens, starts, int(a0), int(a1), where), category.lower(),
                              ACOS_SENTIMENTS[sentiment], _acos_span(tokens, starts, int(o0), int(o1), where)))
            key = keys.key(" ".join(tokens))
            out[key] = units
            if texts is not None:
                texts.setdefault(key, " ".join(tokens))
    return out


# ------------------------------------------------------------------------------------- UIMA CAS XMI
SENTENCE_TYPE = "de.tudarmstadt.ukp.dkpro.core.api.segmentation.type.Sentence"
#: Annotation types of DKPro Core and UIMA that are not span layers an annotator fills in.
XMI_SKIPPED = ("uima.", "de.tudarmstadt.ukp.dkpro.core.api.segmentation.",
               "de.tudarmstadt.ukp.dkpro.core.api.metadata.",
               "de.tudarmstadt.ukp.dkpro.core.api.lexmorph.", "de.tudarmstadt.ukp.dkpro.core.api.syntax.",
               "de.tudarmstadt.ukp.clarin.webanno.api.type.", "de.tudarmstadt.ukp.inception.")
XMI_RESERVED_FEATURES = ("begin", "end", "sofa")


def _typesystem_path(path: Path) -> Path:
    found = [p for p in path.parent.iterdir() if p.name.lower() == "typesystem.xml"]
    if not found:
        raise errors.no_typesystem(path)
    return found[0]


def _xmi_layer(cas, typesystem, layer: str | None, path) -> tuple:
    """The span layer and its label feature, chosen as for INCEpTION's TSV files (see `read_webanno`)."""
    annotation = typesystem.get_type("uima.tcas.Annotation")
    layers = [t for t in typesystem.get_types() if typesystem.subsumes(annotation, t)
              and not t.name.startswith(XMI_SKIPPED) and t.name != annotation.name]
    wanted, _, feature = (layer or "").partition("|")

    def short(name):
        return name.rsplit(".", 1)[-1]

    if wanted:
        matches = [t for t in layers if wanted in (t.name, short(t.name))]
    else:
        used = [t for t in layers if cas.select(t.name)]
        matches = used if len(used) == 1 else [t for t in used if short(t.name) == "NamedEntity"]
    if len(matches) != 1:
        raise errors.choose_webanno_layer(path, [short(t.name) for t in layers])
    chosen = matches[0]
    features = [f.name for f in chosen.all_features if f.name not in XMI_RESERVED_FEATURES
                and f.rangeType.name in ("uima.cas.String", "uima.cas.Boolean", "uima.cas.Integer")]
    if not feature:
        feature = "value" if "value" in features else (features[0] if features else None)
    if feature is not None and feature not in features:
        raise errors.choose_webanno_layer(path, [f"{short(chosen.name)}|{f}" for f in features])
    return chosen.name, feature


def read_xmi(path, layer: str | None = None, scheme=None) -> dict:
    """
    Read a UIMA CAS XMI file, as INCEpTION exports it, as ``{sentence: (span, label) list}``; needs dkpro-cassis
    (``pip install "agreemint[uima]"``).

    The type system is read from ``TypeSystem.xml`` in the same folder. The spans of one span layer are read, with
    one of its features as the label, chosen as for INCEpTION's TSV files: ``layer="Layer"`` or
    ``"Layer|feature"``, by default the only span layer used, or the named-entity layer, with its ``value``
    feature (or its first one). Offsets are those of the document, and each span belongs to the sentence it starts
    in (the whole document when there are no sentences).

    Parameters
    ----------
    path : str
        The XMI file.
    layer : str, optional
        The span layer and label feature.
    scheme : Scheme, optional
        For a scheme with a single span field, the spans are returned without labels.
    """
    from ..utils import require
    cassis = require("cassis", "reading UIMA CAS XMI files", '"agreemint[uima]"')
    path = Path(path)
    with open(_typesystem_path(path), "rb") as fh:
        typesystem = cassis.load_typesystem(fh)
    with open(path, "rb") as fh:
        cas = cassis.load_cas_from_xmi(fh, typesystem=typesystem, lenient=True)
    name, feature = _xmi_layer(cas, typesystem, layer, path)
    text = cas.sofa_string or ""
    try:
        sentences = sorted(((s.begin, s.end) for s in cas.select(SENTENCE_TYPE)))
    except Exception:                                 # a type system without DKPro's Sentence type
        sentences = []
    if not sentences:
        sentences = [(0, len(text))]
    keys = _SentenceKeys()
    out = {keys.key(text[b:e].strip() or path.stem): [] for b, e in sentences}
    names = list(out)
    for annotation in sorted(cas.select(name), key=lambda a: (a.begin, a.end)):
        label = annotation.get(feature) if feature is not None else None
        # A span belongs to the sentence it starts in (one that crosses into the next sentence too).
        where = max((k for k, (b, _) in enumerate(sentences) if b <= annotation.begin), default=0)
        out[names[where]].append(((text[annotation.begin:annotation.end], annotation.begin, annotation.end), label))
    return {key: fit_spans(spans, scheme) for key, spans in out.items()}
