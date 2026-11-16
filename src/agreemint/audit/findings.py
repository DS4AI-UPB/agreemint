"""
The findings of the audit page: explicit rules that turn the numbers into sentences.

The thresholds (a gap of 0.1, an annotator 0.15 below the pairs of the others, pairs with fewer than 30 shared
items, ...) are conventions, stated as such on the page.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..bootstrap import DEFAULT_CONFIDENCE
from ..metrics import ci_label, measure_words
from ..utils import NAN, is_missing, nanmean
from .markup import escape, number

__all__ = ["findings", "kappa_band"]

INFO, WARN = "info", "warn"
# Landis and Koch (1977) bands for kappa: upper bound and name (below 0 is 'poor').
BANDS = [(0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial"), (1.0001, "almost perfect")]
# Krippendorff's (2004) limits for alpha: reliable data, and data for tentative conclusions.
ALPHA_RELIABLE, ALPHA_TENTATIVE = 0.8, 0.667
# Gap between two measures reported as a detection, labeling or boundary problem; change between the first and
# last block reported as a trend when no bootstrap interval is available; distance of an annotator's mean below
# the mean over the pairs of the other annotators.
GAP, DRIFT, WEAK_ANNOTATOR = 0.1, 0.15, 0.15
# High observed agreement with low kappa is reported as the kappa paradox (Feinstein and Cicchetti 1990).
PARADOX_OBSERVED, PARADOX_KAPPA = 0.85, 0.5
# Pairs that share fewer items are flagged; at most this many are listed.
SMALL_SAMPLE, SHOWN_SMALL = 30, 6
MIN_BLOCKS, MIN_ANNOTATORS = 3, 3
KAPPA_HEADLINES = ("cohen_kappa", "weighted_kappa_quadratic")


def kappa_band(k: float) -> str:
    """The Landis and Koch (1977) band of a kappa value, from "poor" to "almost perfect"."""
    if is_missing(k):
        return "undefined"
    if k < 0:
        return "poor"
    return next((name for hi, name in BANDS if k <= hi), "almost perfect")


def _defined(*values) -> bool:
    return all(not is_missing(v) for v in values)


@dataclass
class _Context:
    ag: object
    report: object
    against: dict | None
    threshold: float | None

    @property
    def mean(self):
        """Means over pairs."""
        return self.report.mean

    @property
    def scheme(self):
        """The annotation scheme."""
        return self.ag.scheme


def _headline(c: _Context):
    score = c.mean.get("score", NAN)
    if c.scheme.headline != c.scheme.default_headline:
        return [(INFO, f"Mean {measure_words(c.scheme.headline)} over annotator pairs is {number(score)}; it was "
                       f"chosen as the headline instead of the convention of the task, "
                       f"{measure_words(c.scheme.default_headline)}.")]
    if c.scheme.headline == "krippendorff_alpha":
        return [(INFO, f"Mean Krippendorff's alpha with the {c.scheme.level} distance over annotator pairs is "
                       f"{number(score)}; small differences on the scale count as small disagreements. The annotators' "
                       f"ratings differ by {number(c.mean.get('mean_absolute_difference', NAN))} on average, in the "
                       f"units of the scale.")]
    if c.scheme.headline == "cohen_kappa":
        return [(INFO, f"Mean Cohen's kappa over annotator pairs is {number(score)} "
                       f"({kappa_band(score)} on the Landis & Koch scale, a convention rather than a "
                       f"quality standard).")]
    if c.scheme.headline == "weighted_kappa_quadratic":
        return [(INFO, f"Mean quadratic weighted kappa over annotator pairs is {number(score)} "
                       f"({kappa_band(score)} on the Landis & Koch scale, a convention rather than a quality "
                       f"standard). Near misses on the ordered scale count as partial agreement; unweighted kappa, "
                       f"which counts every disagreement in full, is {number(c.mean.get('cohen_kappa', NAN))}.")]
    if c.scheme.headline == "exact_f1":
        return [(INFO, f"Mean exact-tuple F1 over annotator pairs is {number(score)}: the share of labeled units "
                       f"that both annotators marked with the same label. With one label per unit, it is the "
                       f"product of detection F1 and label agreement on matched units, which show where the "
                       f"disagreement comes from. Kappa is not the headline because this task has no true negatives "
                       f"(units come only from what someone marked).")]
    return [(INFO, f"Mean detection F1 over annotator pairs is {number(score)}. Kappa is not reported because "
                   f"this task has no true negatives (units come only from what someone marked).")]


def _alpha(c: _Context):
    alpha = c.report.dataset.get("krippendorff_alpha")
    if not _defined(alpha):
        return []
    if not (c.scheme.single or c.scheme.closed):
        # On an open set of units, annotators who did not mark a unit someone else marked agree on 'not marked',
        # and there are more such pairs the more annotators there are, so Krippendorff's limits do not apply.
        return [(INFO, f"Krippendorff's alpha across all annotators is {number(alpha)}, with 'not marked' as a "
                       f"value. On an open set of units this alpha rises with the number of annotators, so it is "
                       f"not graded against Krippendorff's limits; compare it only between rounds with the same "
                       f"number of annotators.")]
    verdict = ("reliable for most purposes" if alpha >= ALPHA_RELIABLE else
               "acceptable only for tentative conclusions" if alpha >= ALPHA_TENTATIVE else "below 0.667")
    return [(INFO if alpha >= ALPHA_TENTATIVE else WARN,
             f"Krippendorff's alpha across all annotators is {number(alpha)}: {verdict} by Krippendorff's "
             f"(2004) guideline of 0.8, with 0.667 as the lowest acceptable limit.")]


def _detection_or_labeling(c: _Context):
    det, lab = c.mean.get("detection_f1"), c.mean.get("label_agreement_matched")
    if not _defined(det, lab):
        return []
    if det < lab - GAP:
        return [(WARN, f"Disagreement is mostly about <b>which units to mark</b> (detection F1 {number(det)}) "
                       f"rather than how to label them (label agreement on units both marked {number(lab)}). "
                       f"Guidelines on what counts as a unit would help most.")]
    if lab < det - GAP:
        return [(WARN, f"Annotators find the same units (detection F1 {number(det)}) but <b>label them "
                       f"differently</b> (label agreement on matched units {number(lab)}). See the confusion "
                       f"matrix for the labels involved.")]
    return [(INFO, f"Detection (F1 {number(det)}) and labeling (agreement on matched units {number(lab)}) "
                   f"contribute about equally to disagreement.")]


def _boundaries(c: _Context):
    lenient, exact = c.mean.get("lenient_f1"), c.mean.get("exact_f1")
    if lenient is None or exact is None or math.isnan(lenient) or not lenient - exact > GAP:
        return []
    return [(WARN, f"Lenient F1 ({number(lenient)}) is well above exact F1 ({number(exact)}): many spans "
                   f"overlap but have <b>different boundaries</b>. Boundary rules (articles, adjectives, "
                   f"punctuation) are worth fixing in the guidelines.")]


def _kappa_paradox(c: _Context):
    observed, kappa = c.mean.get("observed_agreement"), c.mean.get("cohen_kappa")
    if c.scheme.headline not in KAPPA_HEADLINES:
        return []
    if not _defined(observed, kappa) or observed < PARADOX_OBSERVED or kappa > PARADOX_KAPPA:
        return []
    return [(WARN, f"Observed agreement is high ({number(observed)}) but kappa is low ({number(kappa)}): one label "
                   f"dominates (the 'kappa paradox'). Gwet's AC1 ({number(c.mean.get('gwet_ac1'))}) is less "
                   f"sensitive to this.")]


def field_pairs(report) -> dict:
    """The matched pairs behind the conditional agreement of each field, summed over the annotator pairs."""
    totals: dict = {}
    for m in report.pairs.values():
        for f, n in m.get("conditional_pairs", {}).items():
            totals[f] = totals.get(f, 0) + n
    return totals


def _weakest_field(c: _Context):
    # Fields are ranked by conditional agreement: the agreement on a field among the units that agree on every other
    # field, which is tuple F1 divided by the tuple F1 that leaves the field out. Value-set F1 would rank a label
    # given opposite values on two units as perfect.
    fields = {k: v for k, v in c.mean.get("conditional_agreement", {}).items() if not math.isnan(v)}
    if len(fields) < 2:
        return []
    pairs = field_pairs(c.report)
    worst = min(fields, key=fields.get)
    others = ", ".join(f"{escape(k)} {number(v)} ({pairs.get(k, 0)} pairs)" for k, v in fields.items() if k != worst)
    # The values are means over the annotator pairs and the counts are summed over them.
    over = f", the mean over {len(c.report.pairs)} pairs of annotators," if len(c.report.pairs) > 1 else ""
    return [(INFO, f"Of the fields, <b>{escape(worst)}</b> agrees least once the others agree: conditional agreement "
                   f"{number(fields[worst])}{over} on {pairs.get(worst, 0)} matched pairs in all (the units that agree "
                   f"on every other field); {others}.")]


def _weakest_label(c: _Context):
    if c.scheme.presence or not c.report.pairs:
        return []
    labels = {k: m["specific_agreement"] for k, m in c.ag.per_label(bootstrap=0).items()
              if not math.isnan(m["specific_agreement"])}
    if len(labels) < 2:
        return []
    worst, best = min(labels, key=labels.get), max(labels, key=labels.get)
    if labels[best] - labels[worst] <= GAP:
        return []
    return [(INFO, f"Of the labels, <b>{escape(worst)}</b> agrees least (specific agreement "
                   f"{number(labels[worst])}, against {number(labels[best])} for {escape(best)}).")]


def _annotator_means(c: _Context) -> dict:
    means = {}
    for name in c.ag.annotators:
        means[name] = nanmean(m["score"] for (a, b), m in c.report.pairs.items() if name in (a, b))
    return {n: v for n, v in means.items() if not math.isnan(v)}


def _weak_annotator(c: _Context):
    if len(c.ag.annotators) < MIN_ANNOTATORS:
        return []
    means = _annotator_means(c)
    if len(means) < MIN_ANNOTATORS:
        return []
    low = min(means, key=means.get)
    # The pairs without the annotator: the means of the others include their pairs with it, which would pull the
    # comparison towards it.
    rest = nanmean(m["score"] for (a, b), m in c.report.pairs.items() if low not in (a, b))
    if math.isnan(rest) or rest - means[low] <= WEAK_ANNOTATOR:
        return []
    return [(WARN, f"Annotator <b>{escape(low)}</b> agrees less with the others (mean score {number(means[low])} "
                   f"vs {number(rest)} among the rest). Check their disagreements below before "
                   f"blaming the guidelines.")]


def _small_samples(c: _Context):
    small = [f"{escape(a)}–{escape(b)} ({m['n_items']})" for (a, b), m in c.report.pairs.items()
             if m["n_items"] < SMALL_SAMPLE]
    if not small:
        return []
    more = " …" if len(small) > SHOWN_SMALL else ""
    return [(WARN, "Few shared items for " + ", ".join(small[:SHOWN_SMALL]) + more
             + ": the intervals will be wide; treat these scores as rough.")]


def _incomplete_items(c: _Context):
    n_items, n_all = len(c.ag.items), c.report.dataset.get("items_all_annotators", 0)
    if len(c.ag.annotators) <= 2 or n_all >= n_items:
        return []
    return [(INFO, f"{n_all} of {n_items} items were finished by every annotator; Fleiss' kappa uses only "
                   f"those, Krippendorff's alpha uses every item at least two finished.")]


def _open_set_kappa(c: _Context):
    s = c.scheme
    if s.label is None or s.closed or s.single:
        return []
    return [(INFO, "Kappa in the pair table runs over the units either annotator marked, with 'not marked' as a "
                   "category. No unit is 'not marked' by both, so every missed unit lowers it, and it can fall "
                   "below 0 even when all labels agree; read it together with detection F1 and label agreement on "
                   "matched units.")]


def _reference_threshold(c: _Context):
    if not c.against or c.threshold is None:
        return []
    failing = [n for n, m in c.against.items() if m.get("passes") is False]
    if not failing:
        return [(INFO, f"Every annotator reaches the threshold of {c.threshold:g} against the reference.")]
    names = ", ".join(f"<b>{escape(n)}</b> ({number(c.against[n]['score'])})" for n in failing)
    return [(WARN, f"Below the threshold of {c.threshold:g} against the reference: {names}.")]


def _changed(m: dict, change: float) -> bool:
    # With a bootstrap interval for the change between the first and last block, a trend is reported only when
    # the interval excludes 0 (blocks of a few dozen items vary a lot by chance); without one, the change must
    # exceed DRIFT.
    ci = m.get("block_change_ci")
    if ci is not None and _defined(*ci):
        return ci[0] > 0 or ci[1] < 0
    return abs(change) > DRIFT


def _trend(name, m: dict, first: float, last: float, ci_label: str):
    change = last - first
    if not _changed(m, change):
        return None
    ci = m.get("block_change_ci")
    detail = (f"{number(first)} in the first block, {number(last)} in the last; change {number(change)}"
              + (f", {ci_label} [{number(ci[0])}, {number(ci[1])}]" if ci is not None and _defined(*ci) else ""))
    if change > 0:
        return (INFO, f"{escape(name)} agrees more with the reference over time ({detail}).")
    return (WARN, f"{escape(name)} drifts away from the reference ({detail}). Look at this annotator's recent "
                  f"disagreements.")


def _reference_trends(c: _Context):
    if not c.against:
        return []
    out = []
    label = ci_label(getattr(c.ag, "confidence", DEFAULT_CONFIDENCE))
    for name, m in c.against.items():
        scores = [b["score"] for b in m.get("blocks", []) if not math.isnan(b["score"])]
        trend = _trend(name, m, scores[0], scores[-1], label) if len(scores) >= MIN_BLOCKS else None
        if trend:
            out.append(trend)
    return out


CHECKS = (_headline, _alpha, _detection_or_labeling, _boundaries, _kappa_paradox, _weakest_field, _weakest_label,
          _weak_annotator, _small_samples, _incomplete_items, _open_set_kappa, _reference_threshold,
          _reference_trends)


def findings(ag, report=None, against=None, threshold=None) -> list[tuple[str, str]]:
    """The list of ``(level, sentence)`` findings for an `Agreement` and its report."""
    context = _Context(ag, report or ag.report(bootstrap=0), against, threshold)
    return [finding for check in CHECKS for finding in check(context)]
