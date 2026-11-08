"""Interval options (confidence level, measures, method, undefined resamples, overall intervals, annotators) and the
lenient overlap rule."""
import math
import random

import numpy as np
import pytest

import agreemint as am
from agreemint.bootstrap import _resampled_counts, interval, item_samples
from agreemint.spans import Span

LABELS = {"ana": {f"d{i}": v for i, v in enumerate("ppnnpnppnppnpnpp")},
          "ion": {f"d{i}": v for i, v in enumerate("ppnppnpnnppnpnnp")},
          "eva": {f"d{i}": v for i, v in enumerate("pnnnppppnppnpnpp")}}


def _spans(seed: int, n: int = 40) -> dict:
    """Four annotators who mark three typed spans per item with growing error rates."""
    rng = random.Random(seed)
    out = {}
    for name, error in (("ana", 0.1), ("ion", 0.2), ("eva", 0.3), ("dan", 0.45)):
        out[name] = {i: [((f"w{k}", 6 * k, 6 * k + 4), rng.choice("xy") if rng.random() < error else "x")
                         for k in range(3) if rng.random() > error] for i in range(n)}
    return out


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


# ------------------------------------------------------------------------------------- measures with intervals
def test_every_measure_gets_an_interval_on_request():
    data = _spans(1)
    default = am.Agreement(data, am.spans()).pair("ana", "ion")
    assert {k for k in default if k.endswith("_ci")} == {"score_ci", "detection_f1_ci", "cohen_kappa_ci"}
    m = am.Agreement(data, am.spans(), intervals="all").pair("ana", "ion")
    for key in ("exact_f1", "lenient_f1", "label_agreement_matched", "label_kappa_matched", "observed_agreement",
                "krippendorff_alpha"):
        lo, hi = m[f"{key}_ci"]
        assert lo <= m[key] <= hi, key
    assert set(m.conditional_agreement_ci) == set(m.conditional_agreement) == {"entity", "type"}
    with pytest.raises(am.errors.OptionError, match="intervals"):
        am.Agreement(data, am.spans(), intervals="some")


def test_exact_f1_headline_of_a_presence_task_gets_its_interval():
    # Open presence tasks have no kappa; the headline may still be set to exact-tuple F1 (equal to detection F1).
    a, b = [("pizza", 4, 9)], [("pizza", 4, 9), ("wine", 14, 18)]
    ag = am.Agreement({"A": {1: a, 2: b}, "B": {1: b, 2: a}}, am.ate(headline="exact_f1"), bootstrap=50)
    m = ag.pair("A", "B")
    assert m.score == m.exact_f1 == m.detection_f1 and "score_ci" in m and "cohen_kappa" not in m
    assert [k for k, _ in ag.report().measures()][:2] == ["exact_f1", "detection_f1"]


def test_weighted_kappa_interval_for_ordinal_labels():
    rng = random.Random(4)
    a = [rng.randint(1, 5) for _ in range(60)]
    b = [min(5, max(1, x + rng.choice([-1, 0, 0, 1]))) for x in a]
    m = am.Agreement({"a": dict(enumerate(a)), "b": dict(enumerate(b))}, am.labels(order=[1, 2, 3, 4, 5]),
                     intervals="all").pair("a", "b")
    for key in ("weighted_kappa_linear", "weighted_kappa_quadratic", "cohen_kappa"):
        lo, hi = m[f"{key}_ci"]
        assert lo <= m[key] <= hi, key
    assert m.score_ci == m.weighted_kappa_quadratic_ci


# ------------------------------------------------------------------------------------- BCa intervals
def test_bca_interval_agrees_with_scipy():
    stats = pytest.importorskip("scipy.stats")
    data = _spans(2, n=60)
    shared = [len(set(data["ana"][i]) & set(data["ion"][i])) for i in range(60)]
    total = [len(data["ana"][i]) + len(data["ion"][i]) for i in range(60)]
    m = am.Agreement(data, am.spans(), bootstrap=4000, ci_method="bca").pair("ana", "ion")
    reference = stats.bootstrap((np.array(shared, float), np.array(total, float)),
                                lambda x, y, axis=-1: 2 * x.sum(axis) / y.sum(axis), paired=True, vectorized=True,
                                n_resamples=4000, method="BCa", random_state=1).confidence_interval
    assert m.score_ci == pytest.approx((reference.low, reference.high), abs=0.02)
    assert m.ci_method == "bca" and "95% BCa CI [" in repr(m)


def test_bca_falls_back_to_percentile_and_needs_a_known_method():
    samples, jackknife = [0.1, 0.2, 0.3], [0.2, 0.2, 0.3]
    assert interval(samples, 0.5, method="bca", estimate=0.9, jackknife=jackknife) == interval(samples, 0.5)
    with pytest.raises(am.errors.OptionError, match="ci_method"):
        am.Agreement(LABELS, ci_method="normal")


def test_block_change_keeps_a_percentile_interval_and_says_so():
    rng = random.Random(4)
    data = {name: {i: rng.choice("xxy") for i in range(60)} for name in "abc"}
    ag = am.Agreement(data, bootstrap=200, ci_method="bca")
    m = ag.against("a", block_size=20)["b"]
    assert m.ci_method == "bca" and m.block_change_ci_method == "percentile"
    lines = repr(m).splitlines()
    assert any(line.split()[0] == "score" and "95% BCa CI" in line for line in lines)
    assert any(line.split()[0] == "block_change" and "95% CI [" in line for line in lines)
    assert "block_change_ci_method" not in am.Agreement(data, bootstrap=200).against("a", block_size=20)["b"]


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


def test_bca_overall_intervals():
    ag = am.Agreement(LABELS, ci_method="bca")
    m = ag.alpha_interval()
    lo, hi = m.krippendorff_alpha_ci
    assert lo <= m.krippendorff_alpha <= hi and m.ci_method == "bca"
    assert m.krippendorff_alpha_ci != am.Agreement(LABELS).alpha_interval().krippendorff_alpha_ci


# ------------------------------------------------------------------------------------- lenient overlap
def test_span_overlap_threshold_with_offsets():
    p, q = Span("the big pizza", 0, 13), Span("pizza place", 8, 19)     # 5 shared of 19 characters
    assert p.overlaps(q, "offsets")
    assert p.overlaps(q, "offsets", min_overlap=0.25)
    assert not p.overlaps(q, "offsets", min_overlap=0.3)


def test_span_overlap_threshold_with_text():
    p, q = Span("the pizza"), Span("pizza place")                        # 1 shared of 3 tokens
    assert not p.overlaps(q, "text") and p.overlaps(q, "text", rule="overlap")
    assert not p.overlaps(q, "text", min_overlap=0.5, rule="overlap")
    assert Span("the thin pizza").overlaps(Span("thin pizza"), "text", min_overlap=0.6)   # 2 of 3 tokens


# Without offsets, two spans match leniently if one contains the other or, with rule="overlap", also if the end of
# one is the start of the other; spans that only share a word elsewhere never do.
@pytest.mark.parametrize("x,y,contains,overlap", [
    ("the pizza", "pizza", True, True), ("thin crust pizza", "crust pizza", True, True),
    ("great thin crust", "thin crust pizza", False, True), ("the pizza", "the service", False, False),
    ("pizza", "wine", False, False)])
def test_text_spans_overlap_only_where_they_could_in_the_text(x, y, contains, overlap):
    assert Span(x).overlaps(Span(y), "text") is contains
    assert Span(x).overlaps(Span(y), "text", rule="overlap") is overlap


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


def test_a_setting_changed_after_a_first_result_is_used():
    ag = am.Agreement({"A": {"s": [(("the pizza", 0, 9), "FOOD")]}, "B": {"s": [(("pizza", 4, 9), "FOOD")]}},
                      am.spans(), bootstrap=0)
    assert ag.f1(kind="lenient") == 1.0
    ag.min_overlap = 0.9                                                       # "pizza" covers 5 of 9 characters
    assert ag.f1(kind="lenient") == 0.0
    same = am.Agreement({"A": {1: "x", 2: "x"}, "B": {1: "x", 2: "x"}}, bootstrap=0)
    assert math.isnan(same.cohen())
    same.degenerate = "one"
    assert same.cohen() == 1.0
    ag = am.Agreement(LABELS, bootstrap=200)
    wide = ag.pair("ana", "ion").score_ci
    ag.confidence = 0.5
    narrow = ag.pair("ana", "ion").score_ci
    assert wide[0] <= narrow[0] <= narrow[1] <= wide[1] and narrow != wide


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
            again = am.Agreement(data, am.spans(), min_shared=0)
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
        ag.mean_interval("weighted_kappa_quadratic")
    assert am.Agreement(SPANS, am.spans(), confidence=0.8).mean_interval().ci_level == 0.8


def test_counts_below_their_least_value_are_errors():
    ag = am.Agreement(SPANS, am.spans(), bootstrap=0)
    with pytest.raises(am.errors.OptionError, match="bootstrap must be 0 or more, not -1"):
        am.Agreement(SPANS, am.spans(), bootstrap=-1)
    with pytest.raises(am.errors.OptionError, match="bootstrap must be 0 or more, not -5"):
        ag.pair("ana", "ion", bootstrap=-5)
    with pytest.raises(am.errors.OptionError, match="expected_pairs must be 1 or more"):
        ag.distance_alpha(expected_pairs=0)
    with pytest.raises(am.errors.OptionError, match="block_size must be 1 or more"):
        ag.against("ana", block_size=0)
    two = {name: SPANS[name] for name in ("ana", "ion")}
    with pytest.raises(am.errors.OptionError, match="three annotators or more"):
        am.Agreement(two, am.spans()).mean_interval(annotators="sampled")


def test_mean_interval_of_lenient_and_per_field_measures():
    ag = am.Agreement(SPANS, am.spans())
    lenient = ag.mean_interval("lenient_f1")
    assert lenient.lenient_f1 == pytest.approx(ag.f1(kind="lenient"))
    lo, hi = lenient.lenient_f1_ci
    assert lo <= lenient.lenient_f1 <= hi
    fields = ag.mean_interval("conditional_agreement", bootstrap=200)
    assert fields.conditional_agreement == pytest.approx(
        {f: m.conditional_agreement for f, m in ag.conditional_agreement().items()})
    assert set(fields.conditional_agreement_ci) == {"entity", "type"}
    with pytest.raises(am.errors.OptionError, match="value_set_f1"):
        ag.value_set_f1()                                                    # one identity field: detection F1


def test_sampled_annotators_widen_the_mean_interval():
    ag = am.Agreement(_spans(3), am.spans())
    fixed, sampled = ag.mean_interval(), ag.mean_interval(annotators="sampled")
    assert fixed.score == sampled.score and "ci_annotators" not in fixed and sampled.ci_annotators == "sampled"
    assert sampled.score_ci[1] - sampled.score_ci[0] > fixed.score_ci[1] - fixed.score_ci[0]
    with pytest.raises(am.errors.OptionError, match="BCa"):
        am.Agreement(_spans(3), am.spans(), ci_method="bca").mean_interval(annotators="sampled")


# ------------------------------------------------------------------------------------- lenient matching without offsets
SERVICE = "The service was slow and the service charge was steep"


def _lenient(x, y, **options):
    options.setdefault("bootstrap", 0)
    return am.Agreement({"A": {1: [x]}, "B": {1: [y]}}, am.ate(), **options).pair("A", "B").lenient_f1


def test_spans_found_once_in_the_item_text_are_matched_by_their_offsets():
    texts = {1: SERVICE}
    assert _lenient("The service", "service charge", texts=texts) == 0.0   # both anchored, no overlap
    assert _lenient("the service", "service charge", texts=texts) == 1.0   # both anchored, overlapping
    assert _lenient("service", "the service", texts=texts) == 1.0          # "service" occurs twice: containment
    assert _lenient("the service", "service charge") == 0.0                # without the text: containment only
    assert _lenient("the service", "service") == 1.0
    assert _lenient("the service", "service charge", lenient="overlap") == 1.0
    ag = am.Agreement({"A": {1: ["service"]}, "B": {1: ["the service"]}}, am.ate(), texts=texts, bootstrap=0)
    assert ag.anchoring() == {"anchored_units": 1, "text_units": 2}        # the units that could be anchored
    signature = ag.report().signature("lenient_f1")
    assert "match=lenient:containment|offsets=anchored|norm=whitespace+case" in signature
    overlap = am.Agreement({"A": {1: ["x"]}, "B": {1: ["x"]}}, am.ate(), lenient="overlap", bootstrap=0)
    assert "match=lenient:overlap|offsets=no" in overlap.report().signature("lenient_f1")
    with pytest.raises(am.errors.OptionError, match="lenient"):
        am.Agreement({"A": {1: ["x"]}, "B": {1: ["x"]}}, am.ate(), lenient="partial")


# ------------------------------------------------------------------------------------- equivalent spans
def _exact(x, y, scheme=None, **options):
    data = {"A": {1: [x]}, "B": {1: [y]}}
    return am.Agreement(data, scheme or am.ate(), bootstrap=0, **options).pair("A", "B").exact_f1


def _no_brand(text):
    return text.replace("™", "")


def test_normalisers_make_equivalent_spans_match_exactly():
    articles = am.ate(normalizers=("whitespace", "case", "articles"))
    assert _exact("the service", "service") == 0.0
    assert _exact("the service", "service", articles) == 1.0                  # only with the article normaliser
    assert _exact("An  Appetizer", "appetizer", articles) == 1.0
    assert _exact("the", "the", articles) == 1.0                                # a lone article stays
    punctuation = am.ate(normalizers=("whitespace", "case", "punctuation"))
    assert _exact("pizza!", "pizza") == 0.0 and _exact("pizza!", "Pizza", punctuation) == 1.0
    assert _exact("crust (thin)", "crust thin", punctuation) == 1.0
    words = am.ate(normalizers=("articles",), articles=("le", "la"))           # a word list of one's own
    assert _exact("la pizza", "pizza", words) == 1.0 and _exact("the pizza", "pizza", words) == 0.0
    custom = am.ate(normalizers=("whitespace", _no_brand))
    assert _exact("Pizza™", "Pizza", custom) == 1.0 and _exact("Pizza", "pizza", custom) == 0.0   # no case folding
    signature = am.Agreement({"A": {1: ["x"]}, "B": {1: ["x"]}}, custom).report().signature("exact_f1")
    assert "norm=whitespace+custom:test_options._no_brand|" in signature
    assert "norm=whitespace+case+articles|" in am.Agreement({"A": {1: ["x"]}, "B": {1: ["x"]}},
                                                            articles).report().signature("exact_f1")
    with pytest.raises(am.errors.OptionError, match="normalizer"):
        am.ate(normalizers=("stemming",))


def test_alternative_spans_match_if_any_alternative_does():
    service = {"text": "service", "alternatives": ["the service", "service staff"]}
    assert _exact(service, "the service") == 1.0                               # exact: any alternative
    assert _exact(service, "staff") == 0.0
    a = [(service, "negative")]
    data = {"A": {1: a}, "B": {1: [("the service", "negative")]}, "C": {1: [("service staff", "positive")]}}
    ag = am.Agreement(data, am.atsa(), bootstrap=0)
    assert ag.pair("A", "B").exact_f1 == 1.0 and ag.pair("A", "C").detection_f1 == 1.0
    with_offsets = {"A": {1: [{"text": "service", "start": 4, "end": 11, "alternatives": [(0, 11)]}]},
                    "B": {1: [("The service", 0, 11)]}}
    assert am.Agreement(with_offsets, am.ate(), bootstrap=0).pair("A", "B").exact_f1 == 1.0
    lenient = {"A": {1: [{"text": "slow", "alternatives": ["very slow service"]}]}, "B": {1: ["slow service"]}}
    m = am.Agreement(lenient, am.ate(), bootstrap=0).pair("A", "B")
    assert m.exact_f1 == 0.0 and m.lenient_f1 == 1.0                          # an alternative contains the other


def test_two_tokenisations_of_one_sentence_give_the_same_character_offsets():
    from agreemint.text import align_tokens, token_span
    text = "The pizza's crust wasn't great."
    a = ["The", "pizza", "'s", "crust", "was", "n't", "great", "."]
    b = ["The", "pizza's", "crust", "wasn't", "great."]
    assert token_span(text, a, 3, 4) == token_span(text, b, 2, 3) == ("crust", 12, 17)
    assert align_tokens(text, a)[1:3] == [(4, 9), (9, 11)] and align_tokens(text, b)[1] == (4, 11)
    with pytest.raises(am.errors.SpanError, match="not found"):
        align_tokens(text, ["The", "crust", "pizza"])                          # out of order
    records = [{"id": 1, "annotator": "ana", "text": text, "tokens": a, "tags": ["O"] * 3 + ["B"] + ["O"] * 4},
               {"id": 1, "annotator": "ion", "text": text, "tokens": b, "tags": ["O", "O", "B", "O", "O"]}]
    data = am.read(records, am.ate(), item="id", tags=("tokens", "tags"), text="text")
    assert data["ana"][1] == data["ion"][1] == [("crust", 12, 17)]
    assert am.Agreement(data, am.ate(), bootstrap=0).pair("ana", "ion").exact_f1 == 1.0


def test_the_range_sweep_finds_every_pair_of_spans_that_can_overlap():
    from agreemint.compare import overlapping_ranges
    rng = random.Random(9)
    for _ in range(200):
        def ranges(n):
            out = []
            for _ in range(n):
                start = rng.randint(0, 30)
                out.append(None if rng.random() < 0.1 else (start, start + rng.choice([0, 1, 2, 5, 9])))
            return out
        left, right = ranges(rng.randint(0, 12)), ranges(rng.randint(0, 12))
        found = overlapping_ranges(left, right)
        for i, x in enumerate(left):
            for j, y in enumerate(right):
                can = (x is None and y is None) or (x is not None and y is not None and (
                    Span(None, *x).overlaps(Span(None, *y), "offsets")))
                assert not can or j in found[i], (x, y)
