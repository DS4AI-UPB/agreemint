"""
The read summary: what was read and how units will be compared.

`agreemint.read` returns its data with a summary (``data.summary``), and `Agreement.summary` adds how the
`Agreement` compares the units; the command line prints it after reading. It lists the annotators, the items, the
units per item, the layout of the files, the field mapping (`Scheme.resolve_keys`) and the parts of the signature
that say how units are matched: the matching rule, whether spans have offsets (and how many were anchored in the item
text) and the normaliser.
"""
from __future__ import annotations

from collections.abc import Mapping

from .utils import counted, fixed

__all__ = ["ReadSummary", "span_mode_of"]


def span_mode_of(spans: list) -> str | None:
    """How spans of one field are compared: by offsets when all have them, by text when all have text."""
    if not spans:
        return None
    if all(s.has_offsets for s in spans):
        return "offsets"
    return "text" if all(s.text is not None for s in spans) else "mixed"


def _where(spec) -> str:
    if isinstance(spec, list):                          # files or records that name the field differently
        return " or ".join(_where(one) for one in spec)
    if isinstance(spec, tuple):
        text, start, end = spec
        parts = [repr(text)] if text is not None else []
        if start is not None:
            parts.append(f"offsets {start!r}, {end!r}")
        return " with ".join(parts) if parts else "?"
    return "a function" if callable(spec) else repr(spec)


class ReadSummary:
    """
    What was read and how units will be compared.

    Attributes
    ----------
    annotators : list
        The annotators.
    items : int
        The items at least one annotator finished.
    units : dict
        ``mean``, ``min`` and ``max`` of the units in one annotator's annotation of one item.
    layout : str or None
        The layout or format the files were read with (None for data given in Python).
    fields : dict
        ``{field: where it was read from}`` (the field mapping), when known; a list when files or records used
        different names.
    notes : list of str
        Notes on the field mapping, such as an alias that was ignored.
    comparison : dict
        How units are compared: ``match``, ``offsets`` and ``norm``, the parts of the signature (see
        `agreemint.signature`), and ``anchored`` (units anchored in the item text, of those that could be).
    """
    def __init__(self, annotators: list, items: int, units: dict, *, layout=None, fields=None, notes=(),
                 comparison=None, single: bool = False):
        self.annotators, self.items, self.units = list(annotators), items, units
        self.layout, self.fields, self.notes = layout, dict(fields or {}), list(notes)
        self.comparison = dict(comparison or {})
        self.single = single

    @classmethod
    def of(cls, data: Mapping, scheme, *, layout=None, fields=None, notes=(), comparison=None) -> ReadSummary:
        """The summary of ``{annotator: {item: annotation}}`` read with ``scheme``."""
        counts = []
        items = set()
        for item_annotations in data.values():
            for item, annotation in item_annotations.items():
                if annotation is None:
                    continue
                items.add(item)
                counts.append(1 if scheme.single else (len(annotation) if isinstance(annotation, list) else 1))
        units = ({"mean": sum(counts) / len(counts), "min": min(counts), "max": max(counts)} if counts
                 else {"mean": 0.0, "min": 0, "max": 0})
        return cls(list(data), len(items), units, layout=layout, fields=fields, notes=notes, comparison=comparison,
                   single=scheme.single)

    def _comparison_line(self) -> str | None:
        c = self.comparison
        if not c:
            return None
        parts = [f"match {c['match']}"] if c.get("match") else []
        if c.get("offsets"):
            parts.append(f"offsets {c['offsets']}")
        if c.get("norm"):
            parts.append(f"normaliser {c['norm']}")
        anchored = c.get("anchored")
        if anchored is not None and anchored[1]:
            parts.append(f"{anchored[0]} of {counted(anchored[1], 'unit')} anchored in the item text")
        return "compared: " + ", ".join(parts) if parts else None

    def lines(self, *, brief: bool = False) -> list[str]:
        """The summary as lines of text; ``brief`` leaves out what a report already says (annotators, items)."""
        out = []
        if not brief:
            out.append(f"{counted(len(self.annotators), 'annotator')} ({', '.join(map(str, self.annotators))}), "
                       f"{counted(self.items, 'item')}")
            if not self.single:
                u = self.units
                out.append(f"units per item: mean {fixed(u['mean'], 2)}, min {u['min']}, max {u['max']}")
        if self.layout is not None:
            out.append(f"layout: {self.layout}")
        if self.fields:
            out.append("fields: " + ", ".join(f"{f} <- {_where(spec)}" for f, spec in self.fields.items()))
        out += [f"note: {note}" for note in self.notes]
        line = self._comparison_line()
        if line:
            out.append(line)
        return out

    def to_dict(self) -> dict:
        """The summary as a plain dict, for JSON."""
        def plain(spec):
            if isinstance(spec, list):
                return [plain(one) for one in spec]
            return list(spec) if isinstance(spec, tuple) else spec if isinstance(spec, str) else repr(spec)

        fields = {f: plain(spec) for f, spec in self.fields.items()}
        comparison = dict(self.comparison)
        if comparison.get("anchored") is not None:
            comparison["anchored"] = {"units": comparison["anchored"][0], "of": comparison["anchored"][1]}
        return {"annotators": [str(a) for a in self.annotators], "items": self.items, "units_per_item": self.units,
                "layout": self.layout, "fields": fields, "notes": self.notes, "comparison": comparison}

    def __str__(self):
        return "\n".join(["read summary"] + [f"  {line}" for line in self.lines()])

    __repr__ = __str__
