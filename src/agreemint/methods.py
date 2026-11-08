"""The methods paragraph of a report: how the numbers were computed, in words (internal)."""
from __future__ import annotations

import math

from .bootstrap import DEFAULT_CONFIDENCE
from .metrics import measure_words
from .utils import counted, fixed
from .version import __version__

__all__ = ["methods_text"]

#: How the methods paragraph says what each built-in normaliser does to span text.
NORMALIZER_WORDS = {"whitespace": "collapsing spacing", "case": "ignoring case", "punctuation": "removing punctuation",
                    "articles": "removing a leading article"}


def _join(words: list[str]) -> str:
    words = [w for w in words if w]
    return ", ".join(words[:-1]) + " and " + words[-1] if len(words) > 1 else "".join(words)


def _rating(scheme) -> str:
    dims = "" if scheme.rating_dims == ("rating",) else "-".join(scheme.rating_dims) + " "
    return f"the {dims}rating"


def _unit(scheme) -> str:
    if scheme.single:
        return "Each item received one label from each annotator."
    compared = [f"the {scheme.label} as the label"] if scheme.label else []
    if scheme.rating:
        compared.append(_rating(scheme))
    label = (f", with {_join(compared)} compared on units both annotators marked" if compared
             else "; marking a unit was the whole annotation")
    attributes = (f"; {_join(list(scheme.attributes))} {'was' if len(scheme.attributes) == 1 else 'were'} "
                  f"compared on matched units" if scheme.attributes else "")
    if scheme.symmetric:
        direction = ", the direction being part of the label" if scheme.directed and scheme.label else ""
        return (f"Each annotation was split into relations identified by the unordered pair of arguments{label}"
                f"{direction}{attributes}.")
    return f"Each annotation was split into units identified by {_join(list(scheme.identity))}{label}{attributes}."


def _normalised(scheme) -> str:
    steps = [NORMALIZER_WORDS.get(name, f"applying {name.removeprefix('custom:')}") for name in scheme.normalizer_names]
    return f", after {_join(steps)}" if steps else ""


def _spans(ag) -> str:
    modes = set(ag.span_modes.values())
    if not modes:
        return ""
    if modes == {"offsets"}:
        compared = "by their character offsets"
    elif modes == {"text"}:
        compared = "by their text" + _normalised(ag.scheme)
    else:
        compared = "by offsets where every span had them and by text otherwise" + _normalised(ag.scheme)
    overlap = ("any overlap" if not ag.min_overlap else
               f"an intersection over union of at least {ag.min_overlap:g}")
    if modes == {"offsets"}:
        labels = " and whose labels agree" if ag.scheme.label else ""
        return (f" Spans were compared {compared}; lenient F1 pairs units whose spans overlap ({overlap}){labels} by "
                f"a maximum bipartite matching.")
    # Without offsets, lenient matching is containment (or also overlap at an end), and spans that occur once in the
    # item text are compared by their positions there (see Agreement).
    rule = ("one span must contain the other" if getattr(ag, "lenient", "containment") == "containment"
            else "one span must contain the other or end where the other starts")
    if getattr(ag, "texts", None):
        rule += f", unless both occur exactly once in the item text, where their positions must overlap ({overlap})"
    elif ag.min_overlap:
        rule += f", with {overlap} of their words"
    offsets = "" if modes == {"text"} else f"spans with offsets must overlap ({overlap}); "
    labels = "whose labels agree and " if ag.scheme.label else ""
    return (f" Spans were compared {compared}; lenient F1 pairs units {labels}whose spans match by a maximum "
            f"bipartite matching: {offsets}without offsets, {rule}.")


def _headline(ag) -> str:
    scheme = ag.scheme
    name = measure_words(scheme.headline)
    if scheme.headline != scheme.default_headline:
        return (f" The headline measure is {name}, declared in place of {measure_words(scheme.default_headline)}, "
                f"the convention of the task.")
    if scheme.headline == "krippendorff_alpha" and scheme.single:
        distance = "(a - b)^2" if scheme.level == "interval" else "((a - b) / (a + b))^2"
        return (f" The labels lie on a declared {scheme.level} scale, so the headline measure is Krippendorff's alpha "
                f"with the {scheme.level} distance {distance}, which counts a small difference as a small "
                f"disagreement; the mean absolute difference gives the size of the differences in the units of the "
                f"scale.")
    if scheme.headline == "weighted_kappa_quadratic":
        return f" The headline measure is {name} (Cohen 1968), which counts near misses on the ordered scale."
    if scheme.headline == "cohen_kappa" and scheme.closed:
        return (f" The units form a closed set of {len(scheme.universe)}, where a unit nobody marked counts as "
                f"agreement, so the headline measure is {name}.")
    if scheme.headline == "cohen_kappa":
        light = ", averaged over pairs of annotators (Light's kappa)" if len(ag.annotators) > 2 else ""
        return f" The headline measure is {name}{light}."
    decomposition = (" It is the product of detection F1 (whether the same units were marked) and label agreement on "
                     "matched units when each unit has one label." if scheme.headline == "exact_f1" else "")
    return (f" Units come only from what annotators marked, so there are no true negatives for kappa, and the "
            f"headline measure is pairwise {name}.{decomposition}")


def _intervals(ag, rounds: int) -> str:
    if not rounds:
        return ""
    method = "bias-corrected and accelerated" if getattr(ag, "ci_method", "percentile") == "bca" else "percentile"
    level = f"{100 * getattr(ag, 'confidence', DEFAULT_CONFIDENCE):g}%"
    kept = "with" if ag.scheme.single else "keeping the units of an item together and"
    return (f" Intervals are {level} {method} bootstrap intervals over items ({rounds} resamples, seed {ag.seed}), "
            f"{kept} the annotators fixed.")


def _result(report, rounds: int) -> str:
    ag, scheme = report.agreement, report.scheme
    if not report.pairs:
        return ""
    mean = ag.mean_interval(bootstrap=rounds)
    value, interval = mean["score"], mean.get("score_ci")
    name = measure_words(scheme.headline)
    if len(report.pairs) == 1:
        (a, b), = report.pairs
        where = f"The {name} between {a} and {b}"
    else:
        where = f"The mean {name} over the {len(report.pairs)} pairs of annotators"
    if value is None or math.isnan(value):
        return f" {where} is undefined."
    level = f"{100 * getattr(ag, 'confidence', DEFAULT_CONFIDENCE):g}%"
    defined = interval is not None and not any(math.isnan(x) for x in interval)
    ci = f" ({level} CI {fixed(interval[0])} to {fixed(interval[1])})" if defined else ""
    return f" {where} is {fixed(value)}{ci}."


def methods_text(report, bootstrap: int | None = None) -> str:
    """The methods paragraph of a `Report`; see `Report.methods`."""
    ag = report.agreement
    rounds = report.bootstrap if bootstrap is None else bootstrap
    everyone = report.dataset.get("items_all_annotators")
    finished = f", {everyone} of them finished by all" if everyone is not None and len(ag.annotators) > 2 else ""
    empty = "" if ag.scheme.single else ", an empty annotation counting as finished"
    signature = f" Signature of the headline: {report.signature(report.headline)}." if report.pairs else ""
    return (f"Agreement was computed with agreemint {__version__} on {counted(len(ag.items), 'item')} annotated by "
            f"{counted(len(ag.annotators), 'annotator')}{finished}. {_unit(ag.scheme)}{_spans(ag)}{_headline(ag)} "
            f"Two annotators were compared on the items both finished{empty}.{_intervals(ag, rounds)}"
            f"{_result(report, rounds)}{signature}")
