"""
Signatures: a short string, the same for the same settings, that says how a number was computed.

Agreement measures have parameters: one "F1" can mean exact or overlapping spans, compared by offsets or by text,
with or without case folding. BLEU scores became comparable across machine translation papers once sacreBLEU printed
a version string of its settings (Post 2018), and relation extraction papers that compared scores computed under
different settings overstated their gains (Taillé et al. 2020). Every number agreemint reports therefore carries a
signature; two numbers are comparable only when their signatures agree.

The keys come in a fixed order (`KEYS`), and a key that does not apply to a measure is left out:

    preset=aste|measure=exact_f1|match=exact|offsets=yes|norm=none|ci=percentile|agreemint=0.1.0

``scope=all`` marks a coefficient over all annotators (Krippendorff's alpha, Fleiss' kappa) rather than over a pair.
"""
from __future__ import annotations

from .version import __version__

__all__ = ["signature", "KEYS"]

#: The keys of a signature, in the order they appear.
KEYS = ("preset", "measure", "scope", "match", "offsets", "norm", "orient", "scale", "metric", "ci", "agreemint")
WEIGHTS = {"weighted_kappa_linear": "linear", "weighted_kappa_quadratic": "quadratic",
           "label_weighted_kappa_linear_matched": "linear", "label_weighted_kappa_quadratic_matched": "quadratic"}
#: Measures that use the distance of the scale (alpha, mean absolute difference), not equality of categories.
SCALED = ("krippendorff_alpha", "label_alpha_matched")
#: Measures that are counts, without an interval.
COUNTS = ("matched_pairs", "direction_pairs", "relation_pairs", "pairs_only_one", "conditional_pairs",
          "anchored_units", "units", "n_items", "items_all_annotators")
#: Measures of one label per item, or of the label of matched units, whose values lie on the scheme's scale.
LABEL_MEASURES = ("label_agreement_matched", "label_kappa_matched", "label_alpha_matched",
                  "label_weighted_kappa_linear_matched", "label_weighted_kappa_quadratic_matched")


def _lenient(measure: str) -> bool:
    return measure.split(".")[0] == "lenient_f1"


def _match(ag, measure: str) -> str:
    if not _lenient(measure):
        return "exact"
    rule = "lenient"
    if "text" in ag.span_modes.values():
        rule += ":" + getattr(ag, "lenient", "containment")
    if ag.min_overlap:
        rule += f",iou>={ag.min_overlap:g}"
    return rule


def _offsets(ag, measure: str) -> str:
    modes = set(ag.span_modes.values())
    if modes == {"offsets"}:
        return "yes"
    # Lenient matching anchors text spans in the item text when the text is known (see Agreement).
    if _lenient(measure) and getattr(ag, "texts", None):
        return "anchored"
    return "no" if modes == {"text"} else "partly"


def _norm(ag) -> str:
    if "text" not in ag.span_modes.values():
        return "none"
    return "+".join(ag.scheme.normalizer_names)


def _orientation(scheme) -> str:
    if not scheme.directed or scheme.label is None:
        orient = "symmetric"
    else:
        orient = "mixed" if scheme.undirected_labels else "directed"
    return orient + ("+inverses" if getattr(scheme, "inverses", None) else "")


def _scale(scheme, measure: str) -> tuple:
    base = measure.split(".")[0]
    if not scheme.single and not (base in LABEL_MEASURES and scheme.level != "nominal"):
        return None, None
    if base in WEIGHTS:
        return scheme.level, WEIGHTS[base]
    if base == "mean_absolute_difference":
        return scheme.level, "absolute"
    if base in SCALED:
        return scheme.level, scheme.level
    return scheme.level, "nominal"


def _interval(ag) -> str:
    method = getattr(ag, "ci_method", "percentile")
    confidence = getattr(ag, "confidence", 0.95)
    return method if confidence == 0.95 else f"{method}:{confidence:g}"


def signature(ag, measure: str, *, interval: bool = True, scope: str | None = None) -> str:
    """
    The signature of one measure of an `Agreement`: preset, measure, how units were matched and the interval.

    Parameters
    ----------
    ag : Agreement
        The agreement object the number comes from.
    measure : str
        The measure, such as ``"exact_f1"``; ``"value_set_f1.aspect"`` for one field of a per-field measure.
    interval : bool
        Whether the number has a bootstrap interval (``ci=none`` otherwise).
    scope : str, optional
        ``"all"`` for a coefficient over all annotators rather than over a pair.

    Returns
    -------
    str
        ``key=value`` parts joined by ``|``, in the order of `KEYS`.

    Examples
    --------
    >>> import agreemint as am
    >>> a = [(("burgers", 4, 11), ("top-notch", 17, 26), "positive")]
    >>> ag = am.Agreement({"A": {1: a}, "B": {1: a}}, am.aste(), bootstrap=0)
    >>> signature(ag, "exact_f1", interval=False)
    'preset=aste|measure=exact_f1|match=exact|offsets=yes|norm=none|ci=none|agreemint=0.1.0'
    """
    scheme = ag.scheme
    spans = bool(ag.span_modes)
    scale, metric = _scale(scheme, measure)
    values = {
        "preset": scheme.name,
        "measure": measure.replace("|", "/"),
        "scope": scope,
        "match": None if scheme.single else _match(ag, measure),
        "offsets": _offsets(ag, measure) if spans else None,
        "norm": _norm(ag) if spans else None,
        "orient": _orientation(scheme) if scheme.symmetric else None,
        "scale": scale,
        "metric": metric,
        "ci": None if measure.split(".")[0] in COUNTS else (_interval(ag) if interval else "none"),
        "agreemint": __version__,
    }
    return "|".join(f"{key}={values[key]}" for key in KEYS if values[key] is not None)
