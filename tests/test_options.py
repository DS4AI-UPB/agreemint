"""Interval options (confidence level, undefined resamples, overall intervals) and the lenient overlap rule."""
import math

import numpy as np
import pytest

import agreemint as am
from agreemint.bootstrap import _resampled_counts, interval, item_samples
from agreemint.spans import Span

LABELS = {"ana": {f"d{i}": v for i, v in enumerate("ppnnpnppnppnpnpp")},
          "ion": {f"d{i}": v for i, v in enumerate("ppnppnpnnppnpnnp")},
          "eva": {f"d{i}": v for i, v in enumerate("pnnnppppnppnpnpp")}}


# ------------------------------------------------------------------------------------- confidence level
def test_default_level_prints_95_and_adds_no_key():
    m = am.Agreement(LABELS).pair("ana", "ion")
    assert "ci_level" not in m
    assert "95% CI [" in repr(m)


def test_lower_level_gives_narrower_interval_and_its_label():
    wide = am.Agreement(LABELS).pair("ana", "ion").score_ci
    narrow = am.Agreement(LABELS, confidence=0.8).pair("ana", "ion")
    assert narrow.ci_level == 0.8
    assert wide[0] <= narrow.score_ci[0] <= narrow.score_ci[1] <= wide[1]
    assert "80% CI [" in repr(narrow)


def test_level_is_not_averaged_in_report():
    report = am.Agreement(LABELS, confidence=0.9).report()
    assert "ci_level" not in report.mean
    assert all(p.ci_level == 0.9 for p in report.pairs.values())


@pytest.mark.parametrize("bad", [0, 1, 1.5, -0.1])
def test_confidence_must_be_inside_zero_one(bad):
    with pytest.raises(am.errors.OptionError, match="confidence"):
        am.Agreement(LABELS, confidence=bad)


def test_interval_helper_tails_and_undefined_count():
    (lo, hi), undefined = interval([0.0, 0.25, 0.5, 0.75, 1.0, float("nan")], confidence=0.5)
    assert (lo, hi) == (0.25, 0.75)
    assert undefined == 1
    assert interval([float("nan")])[0][0] != interval([float("nan")])[0][0]     # (nan, nan)


# ------------------------------------------------------------------------------------- undefined resamples
def test_undefined_resamples_are_counted_and_reported():
    # Three items with one label throughout and one item that differs: many resamples draw only the
    # constant items, where kappa is undefined (p_e = 1).
    data = {"a": {"x1": "p", "x2": "p", "x3": "p", "x4": "n"},
            "b": {"x1": "p", "x2": "p", "x3": "p", "x4": "p"}}
    m = am.Agreement(data, bootstrap=500).pair("a", "b")
    assert m.score_ci_undefined > 0
    assert "undefined resamples left out" in repr(m)


def test_no_undefined_key_when_every_resample_is_defined():
    m = am.Agreement(LABELS).pair("ana", "ion")
    assert "score_ci_undefined" not in m


# ------------------------------------------------------------------------------------- overall intervals
def test_alpha_interval_matches_alpha_and_contains_it():
    ag = am.Agreement(LABELS)
    m = ag.alpha_interval()
    assert m.krippendorff_alpha == pytest.approx(ag.alpha())
    lo, hi = m.krippendorff_alpha_ci
    assert lo <= m.krippendorff_alpha <= hi
    assert m.krippendorff_alpha_ci == ag.alpha_interval().krippendorff_alpha_ci   # fixed seed


def test_fleiss_interval_and_bootstrap_off():
    ag = am.Agreement(LABELS)
    assert ag.fleiss_interval().fleiss_kappa == pytest.approx(ag.fleiss())
    assert "fleiss_kappa_ci" not in ag.fleiss_interval(bootstrap=0)


def test_alpha_interval_for_structured_scheme():
    a = [(("burgers", 4, 11), ("top-notch", 17, 26), "positive")]
    b = [(("burgers", 4, 11), ("top-notch", 17, 26), "negative")]
    data = {"A": {f"s{i}": a for i in range(6)}, "B": {f"s{i}": (a if i % 2 else b) for i in range(6)}}
    m = am.Agreement(data, am.aste()).alpha_interval()
    assert not math.isnan(m.krippendorff_alpha)
    assert len(m.krippendorff_alpha_ci) == 2


def test_item_samples_repeat_items_as_drawn():
    samples = item_samples([[1.0], [3.0]], lambda pooled: float(np.mean(pooled)), rounds=50, seed=1)
    assert set(np.round(samples, 6)) <= {1.0, 2.0, 3.0}


# ------------------------------------------------------------------------------------- lenient overlap
def test_span_overlap_threshold_with_offsets():
    p, q = Span("the big pizza", 0, 13), Span("pizza place", 8, 19)     # 5 shared of 19 characters
    assert p.overlaps(q, "offsets")
    assert p.overlaps(q, "offsets", min_overlap=0.25)
    assert not p.overlaps(q, "offsets", min_overlap=0.3)


def test_span_overlap_threshold_with_text():
    p, q = Span("the pizza"), Span("pizza place")                        # 1 shared of 3 tokens
    assert p.overlaps(q, "text")
    assert not p.overlaps(q, "text", min_overlap=0.5)
    assert Span("the thin pizza").overlaps(Span("thin pizza"), "text", min_overlap=0.6)   # 2 of 3 tokens


# Without offsets, two spans overlap only if their words could overlap in the text: one inside the other, or the
# end of one being the start of the other.
@pytest.mark.parametrize("x,y,overlap", [
    ("the pizza", "pizza", True), ("thin crust pizza", "crust pizza", True),
    ("great thin crust", "thin crust pizza", True), ("the pizza", "the service", False), ("pizza", "wine", False)])
def test_text_spans_overlap_only_where_they_could_in_the_text(x, y, overlap):
    assert Span(x).overlaps(Span(y), "text") is overlap


def test_min_overlap_changes_lenient_f1_only():
    data = {"A": {"s1": [(("the big pizza", 0, 13), "FOOD")]},
            "B": {"s1": [(("pizza place", 8, 19), "FOOD")]}}
    loose = am.Agreement(data, am.spans()).pair("A", "B", bootstrap=0)
    strict = am.Agreement(data, am.spans(), min_overlap=0.5).pair("A", "B", bootstrap=0)
    assert loose.lenient_f1 == 1.0
    assert strict.lenient_f1 == 0.0
    assert loose.detection_f1 == strict.detection_f1 == 0.0


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_min_overlap_must_be_a_proportion(bad):
    with pytest.raises(ValueError, match="min_overlap"):
        am.Agreement(LABELS, min_overlap=bad)


# ------------------------------------------------------------------------------------- means over pairs
SPANS = {"ana": {"s1": [("pizza", "food")], "s2": [("service", "staff"), ("wine", "drink")], "s3": [],
                 "s4": [("pasta", "food")], "s5": [("view", "place")]},
         "ion": {"s1": [("pizza", "food")], "s2": [("service", "food")], "s3": [("bread", "food")],
                 "s5": [("view", "place"), ("music", "place")]},
         "eva": {"s1": [("the pizza", "food")], "s3": [], "s4": [("pasta", "food")], "s5": [("view", "staff")],
                 "s6": [("wine", "drink")]}}


def test_mean_interval_of_two_annotators_is_the_pair_interval():
    data = {a: {f"d{i:02d}": v for i, v in enumerate(LABELS[a].values())} for a in ("ana", "ion")}
    ag = am.Agreement(data)
    m = ag.mean_interval()
    assert m.score_metric == "cohen_kappa" and m.n_pairs == 1
    assert m.score == pytest.approx(ag.pair("ana", "ion").score)
    assert m.score_ci == ag.pair("ana", "ion").score_ci


@pytest.mark.parametrize("metric", ["score", "detection_f1", "cohen_kappa"])
def test_mean_interval_matches_explicit_resampling_of_items(metric):
    # Each resample, rebuilt as data with every item repeated as often as it was drawn, gives the same mean.
    rounds, seed = 30, 7
    ag = am.Agreement(SPANS, am.spans(), seed=seed)
    items = ["s1", "s2", "s3", "s4", "s5"]          # s6 was finished by one annotator only
    expected = []
    for counts in _resampled_counts(len(items), rounds, np.random.default_rng(seed)):
        for row in counts.astype(int):
            data = {a: {f"{item}#{k}": SPANS[a][item] for item, times in zip(items, row) if item in SPANS[a]
                        for k in range(times)} for a in SPANS}
            again = am.Agreement(data, am.spans())
            expected.append(again.score() if metric == "score" else
                            again.f1() if metric == "detection_f1" else again.cohen())
    m = ag.mean_interval(metric, bootstrap=rounds)
    assert m[metric] == pytest.approx(ag.report(bootstrap=0).mean[metric])
    assert m[f"{metric}_ci"] == pytest.approx(interval(expected)[0])


def test_mean_interval_options_and_errors():
    ag = am.Agreement(SPANS, am.spans())
    assert "score_ci" not in ag.mean_interval(bootstrap=0)
    assert ag.mean_interval(bootstrap=0).n_pairs == 3
    with pytest.raises(am.AgreemintError):
        am.Agreement(LABELS).mean_interval("detection_f1")
    with pytest.raises(am.AgreemintError):
        ag.mean_interval("lenient_f1")
    assert am.Agreement(SPANS, am.spans(), confidence=0.8).mean_interval().ci_level == 0.8
