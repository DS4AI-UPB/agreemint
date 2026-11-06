"""
Presets of `read` for annotation tools and formats.

Each preset is a function of the scheme that returns the layout arguments of `read` (paths of the item,
the annotator, the units and the fields) for Label Studio, doccano, Prodigy, the SemEval 2014 and 2016
ABSA XML formats and the compact export of ACAT.
"""
from __future__ import annotations

from .formats import COMPACT_TASKS

__all__ = ["PRESETS"]

SPAN_VALUE = ("value.text", "value.start", "value.end")
SEMEVAL_XML = {"format": "xml", "record": ".//sentence", "item": "@id"}


def _main_span(scheme) -> str:
    return scheme.spans[0] if scheme.spans else scheme.fields[0]


def _label_studio_fields(scheme):
    if scheme is None:
        return None
    if scheme.single:
        return {scheme.fields[0]: "value.choices.0"}
    if len(scheme.fields) == 1:
        return {scheme.fields[0]: SPAN_VALUE} if scheme.spans else None
    span = _main_span(scheme)
    label = scheme.label or next(f for f in scheme.fields if f != span)
    return {span: SPAN_VALUE, label: "value.labels.0"}


def _is_label_list(scheme) -> bool:
    return scheme is not None and not scheme.single and not scheme.spans and len(scheme.fields) == 1


def _label_studio(scheme):
    units = "result.0.value.choices" if _is_label_list(scheme) else "result"
    return dict(item="id", group="annotations", annotator="completed_by", units=units,
                fields=_label_studio_fields(scheme), text="data.text")


def _span_fields(scheme, start, end, label):
    if scheme is None or scheme.single or _is_label_list(scheme):
        return None
    fields = {_main_span(scheme): (None, start, end)}
    if scheme.label:
        fields[scheme.label] = label
    return fields


def _doccano(scheme):
    return dict(units="label", fields=_span_fields(scheme, "0", "1", "2"), text="text", item="id")


def _accepted(record) -> bool:
    return record.get("answer", "accept") == "accept"


def _prodigy_spans(record) -> list:
    return record.get("spans") or []


def _prodigy(scheme):
    return dict(item="text", annotator="_annotator_id", units=_prodigy_spans,
                fields=_span_fields(scheme, "start", "end", "label"), text="text", where=_accepted)


SEMEVAL16_FIELDS = {"aspect": ("@target", "@from", "@to"), "category": "@category", "polarity": "@polarity"}
SEMEVAL16_KEEP = {"acsa": ("category", "polarity"), "acd": ("category",), "atsa": ("aspect", "polarity"),
                  "ate": ("aspect",)}


def _semeval2016(scheme):
    name = scheme.name if scheme is not None else "tasd"
    keep = SEMEVAL16_KEEP.get(name, ("aspect", "category", "polarity"))
    return dict(SEMEVAL_XML, units="Opinions/Opinion", fields={k: SEMEVAL16_FIELDS[k] for k in keep})


SEMEVAL14_CATEGORIES = {"category": "@category", "polarity": "@polarity"}
SEMEVAL14_TERMS = {"aspect": ("@term", "@from", "@to"), "polarity": "@polarity"}


def _semeval2014(scheme):
    name = scheme.name if scheme is not None else "atsa"
    if name in ("acsa", "acd"):
        keep = ("category", "polarity") if name == "acsa" else ("category",)
        return dict(SEMEVAL_XML, units="aspectCategories/aspectCategory",
                    fields={k: SEMEVAL14_CATEGORIES[k] for k in keep})
    keep = ("aspect",) if name == "ate" else ("aspect", "polarity")
    return dict(SEMEVAL_XML, units="aspectTerms/aspectTerm", fields={k: SEMEVAL14_TERMS[k] for k in keep})


COMPACT_COLUMNS = {"acsa": "aspects", "clause": "clause", "atsa": "atsa", "aste": "aste"}


def _compact(scheme):
    task = scheme.name if scheme is not None else None
    return dict(item="text", units=COMPACT_COLUMNS.get(task), parse=task if task in COMPACT_TASKS else "json")


PRESETS = {"label_studio": _label_studio, "doccano": _doccano, "prodigy": _prodigy,
           "semeval2016": _semeval2016, "semeval2014": _semeval2014, "compact": _compact, "acat": _compact}
