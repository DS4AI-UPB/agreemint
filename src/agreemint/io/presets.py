"""
Presets of `read` for annotation tools and formats.

Each preset is a function of the scheme that returns the layout arguments of `read` (paths of the item,
the annotator, the units and the fields) for Label Studio, doccano, Prodigy, INCEpTION, the SemEval 2014
(and MAMS) and 2016 ABSA XML formats, the ASTE, ASQP and ACOS line files, DimABSA and the compact export of
ACAT.

For relation schemes, the Label Studio and doccano presets read the relations between annotated spans, each
as a flat list ``[head text, head start, head end, head type, relation, tail text, tail start, tail end,
tail type]`` that the fields point into.
"""
from __future__ import annotations

from collections.abc import Mapping

from .formats import COMPACT_TASKS
from .paths import get

__all__ = ["PRESETS"]

SPAN_VALUE = ("value.text", "value.start", "value.end")


def _sentence_id(record):
    """The id of a SemEval sentence, or its text for files without ids such as MAMS."""
    sentence_id = get(record, "@id")
    return sentence_id if sentence_id is not None else get(record, "text")


SEMEVAL_XML = {"format": "xml", "record": ".//sentence", "item": _sentence_id}
#: Keys of the annotations of the DimABSA subtasks (quadruplets, triplets, aspects with ratings).
DIMABSA_UNITS = ("Quadruplet", "Triplet", "Aspect_VA")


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


def _is_relation_scheme(scheme) -> bool:
    return scheme is not None and scheme.symmetric is not None


# Paths of the relation fields in the flat list of one relation.
RELATION_PATHS = {"head": ("0", "1", "2"), "head_type": "3", "relation": "4", "tail": ("5", "6", "7"),
                  "tail_type": "8"}


def _relation_fields(scheme) -> dict:
    """``{field: path}`` into the flat relation lists, for the fields the relation scheme has."""
    first, second = scheme.symmetric
    names = {first[0]: "head", second[0]: "tail", scheme.label: "relation"}
    if len(first) > 1:
        names.update({first[1]: "head_type", second[1]: "tail_type"})
    return {field: RELATION_PATHS[role] for field, role in names.items() if field in scheme.fields}


def _flat_relation(head: tuple, relation, tail: tuple) -> list:
    """A relation as a flat list; ``head`` and ``tail`` are ``(text, start, end, type)``."""
    return [*head, relation, *tail]


def _label_studio_relations(block) -> list | None:
    """The relations of one Label Studio annotation, between its labeled regions, as flat lists."""
    if not isinstance(block, Mapping):
        return None
    results = [r for r in block.get("result") or [] if isinstance(r, Mapping)]
    regions = {}
    for r in results:
        value = r.get("value") if isinstance(r.get("value"), Mapping) else {}
        if r.get("id") is not None and value.get("start") is not None and value.get("end") is not None:
            labels = value.get("labels") or [None]
            regions[r["id"]] = (value.get("text"), value["start"], value["end"], labels[0])
    out = []
    for r in results:
        head, tail = regions.get(r.get("from_id")), regions.get(r.get("to_id"))
        if r.get("type") != "relation" or head is None or tail is None:
            continue
        if r.get("direction") == "left":                   # drawn from the second region to the first
            head, tail = tail, head
        out += [_flat_relation(head, relation, tail) for relation in (r.get("labels") or [None])]
    return out


def _label_studio(scheme):
    if _is_relation_scheme(scheme):
        return dict(item="id", group="annotations", annotator="completed_by", units=_label_studio_relations,
                    fields=_relation_fields(scheme), text="data.text")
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


def _doccano_spans(record) -> list | None:
    """
    The spans of one doccano record as ``[start, end, label]`` lists, from the ``label`` list of sequence
    labeling exports or from the ``entities`` of exports with relations; None when it has neither.
    """
    if not isinstance(record, Mapping):
        return None
    if isinstance(record.get("entities"), list):
        return [[e.get("start_offset"), e.get("end_offset"), e.get("label")] for e in record["entities"]
                if isinstance(e, Mapping)]
    return record.get("label")


def _doccano_relations(record) -> list | None:
    """The relations of one doccano record (``entities`` and ``relations``) as flat lists."""
    if not isinstance(record, Mapping) or not isinstance(record.get("relations"), list):
        return None
    entities = {e.get("id"): (None, e.get("start_offset"), e.get("end_offset"), e.get("label"))
                for e in record.get("entities") or [] if isinstance(e, Mapping)}
    out = []
    for r in record["relations"]:
        head, tail = entities.get(r.get("from_id")), entities.get(r.get("to_id"))
        if head is not None and tail is not None:
            out.append(_flat_relation(head, r.get("type"), tail))
    return out


def _doccano(scheme):
    if _is_relation_scheme(scheme):
        return dict(units=_doccano_relations, fields=_relation_fields(scheme), text="text", item="id")
    if scheme is None or scheme.single or _is_label_list(scheme):
        return dict(units="label", fields=None, text="text", item="id")
    return dict(units=_doccano_spans, fields=_span_fields(scheme, "0", "1", "2"), text="text", item="id")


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


def _dimabsa_units(record) -> list | None:
    return next((record[key] for key in DIMABSA_UNITS if isinstance(record.get(key), list)), None)


def _dimabsa(scheme):
    return dict(item="ID", text="Text", units=_dimabsa_units)


def _sentence_tuples(scheme):
    return dict(format="tuples")


def _inception(scheme):
    return dict(format="webanno")


PRESETS = {"label_studio": _label_studio, "doccano": _doccano, "prodigy": _prodigy, "inception": _inception,
           "semeval2016": _semeval2016, "semeval2014": _semeval2014, "aste_v2": _sentence_tuples,
           "asqp": _sentence_tuples, "acos": _sentence_tuples, "dimabsa": _dimabsa, "compact": _compact,
           "acat": _compact}
