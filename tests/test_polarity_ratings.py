"""Polarity sets beyond positive/negative/neutral, ordered polarity scales, and DimABSA valence-arousal ratings."""
import math

import numpy as np
import pytest

import agreemint as am

FIVE = ["very negative", "negative", "neutral", "positive", "very positive"]


def triplets(*rows):
    return [((a, s, s + len(a)), (o, s + 20, s + 20 + len(o)), p) for a, o, s, p in rows]


# ------------------------------------------------------------------------------------- nominal polarity sets
def test_any_number_of_nominal_polarities():
    a = triplets(("food", "good", 0, "positive"), ("staff", "rude", 40, "conflict"), ("view", "nice", 80, "mixed"))
    b = triplets(("food", "good", 0, "positive"), ("staff", "rude", 40, "conflict"), ("view", "nice", 80, "neutral"))
    m = am.Agreement({"A": {"s": a}, "B": {"s": b}}, am.aste(), bootstrap=0).pair("A", "B")
    assert m.detection_f1 == 1.0
    assert m.label_agreement_matched == pytest.approx(2 / 3)
    assert "label_weighted_kappa_linear_matched" not in m          # nominal: no order, no weights


# ------------------------------------------------------------------------------------- interval and ratio scales
def _ratings(seed, annotators=3, items=40, missing=0.15, low=1.0):
    rng = np.random.default_rng(seed)
    truth = rng.uniform(low, 5, items)
    data = {}
    for k in range(annotators):
        values = np.round(truth + rng.normal(0, 0.6, items), 1).clip(low, 5)
        data[f"r{k}"] = {i: float(v) for i, v in enumerate(values) if rng.random() >= missing}
    return data


@pytest.mark.parametrize("level", ["interval", "ratio"])
@pytest.mark.parametrize("seed", range(5))
def test_interval_and_ratio_alpha_match_the_krippendorff_package(level, seed):
    kp = pytest.importorskip("krippendorff")
    data = _ratings(seed)                                           # three annotators, ratings missing at random
    ag = am.Agreement(data, am.labels(level=level), bootstrap=0)
    assert ag.scheme.headline == "krippendorff_alpha"
    items = sorted({i for d in data.values() for i in d})
    matrix = np.array([[d.get(i, np.nan) for i in items] for d in data.values()])
    assert ag.alpha() == pytest.approx(kp.alpha(reliability_data=matrix, level_of_measurement=level), abs=1e-9)
    pair = ag.pair("r0", "r1")
    assert pair.score == pair.krippendorff_alpha == pytest.approx(
        kp.alpha(reliability_data=matrix[:2], level_of_measurement=level), abs=1e-9)
    shared = [i for i in items if i in data["r0"] and i in data["r1"]]
    assert pair.mean_absolute_difference == pytest.approx(np.mean([abs(data["r0"][i] - data["r1"][i]) for i in shared]))


def test_interval_alpha_counts_near_misses_that_kappa_does_not():
    rng = np.random.default_rng(3)
    a = rng.integers(1, 6, 60).astype(float)
    b = a + rng.choice([-0.1, 0.1], 60)                              # ratings 1-5 that differ by +-0.1
    data = {"A": dict(enumerate(a.tolist())), "B": dict(enumerate(b.tolist()))}
    m = am.Agreement(data, am.labels(level="interval"), bootstrap=0).pair("A", "B")
    assert m.score_metric == "krippendorff_alpha" and m.score > 0.99
    assert m.cohen_kappa < 0.1                                       # every rating differs, so kappa is low
    assert m.mean_absolute_difference == pytest.approx(0.1)
    rep = am.Agreement(data, am.labels(level="interval"), bootstrap=0).report()
    assert [k for k, _ in rep.measures()] == ["krippendorff_alpha", "mean_absolute_difference", "cohen_kappa"]
    assert "scale=interval|metric=interval" in rep.signature("krippendorff_alpha")
    assert "scale=interval|metric=absolute" in rep.signature("mean_absolute_difference")


def test_the_headline_follows_the_declared_scale_not_the_look_of_the_labels():
    data = {"A": {1: 1, 2: 2, 3: 3, 4: 4}, "B": {1: 1, 2: 3, 3: 3, 4: 4}}
    with pytest.warns(UserWarning, match="labels are numbers but the scale is nominal"):
        ag = am.Agreement(data, bootstrap=0)
    assert ag.scheme.headline == "cohen_kappa"                     # numbers alone do not make a scale
    assert am.Agreement(data, am.labels(level="interval"), bootstrap=0).scheme.headline == "krippendorff_alpha"


def test_labels_on_an_interval_scale_get_no_table_per_label():
    # Points on a scale are not categories: specific agreement on 2.5 against 3.0 says nothing.
    data = {"A": {1: 1.5, 2: 3.0, 3: 4.0, 4: 2.0}, "B": {1: 2.5, 2: 3.0, 3: 1.0, 4: 2.0}}
    report = am.Agreement(data, am.labels(level="interval"), bootstrap=0).report()
    assert report.labels is None and "per label" not in str(report) and "per_label" not in report.to_dict()
    assert am.Agreement(data, am.labels(level="ordinal"), bootstrap=0).report().labels    # ordered categories keep it


def test_the_ratio_distance_needs_strictly_positive_values():
    with pytest.raises(am.errors.CoefficientError, match="strictly positive"):
        am.Agreement({"A": {1: 0, 2: 2}, "B": {1: 0, 2: 3}}, am.labels(level="ratio"))
    with pytest.raises(am.errors.CoefficientError, match="strictly positive"):
        am.krippendorff_alpha([[0, 0], [1, 2]], level="ratio")
    ratios = am.Agreement({"A": {1: 1, 2: 2}, "B": {1: 1, 2: 4}}, am.labels(level="ratio"), bootstrap=0)
    assert ratios.alpha() == pytest.approx(am.krippendorff_alpha([[1, 1], [2, 4]], level="ratio"))


# ------------------------------------------------------------------------------------- ordered scales
def test_five_point_scale_adds_weighted_kappa_and_ordinal_alpha():
    s = am.aste(polarities=FIVE)
    assert s.level == "ordinal" and s.order == tuple(FIVE)
    a = triplets(("food", "good", 0, "positive"), ("staff", "rude", 40, "very negative"),
                 ("view", "nice", 80, "very positive"), ("bill", "high", 120, "negative"))
    near = triplets(("food", "good", 0, "very positive"), ("staff", "rude", 40, "negative"),
                    ("view", "nice", 80, "positive"), ("bill", "high", 120, "very negative"))
    far = triplets(("food", "good", 0, "very negative"), ("staff", "rude", 40, "very positive"),
                   ("view", "nice", 80, "very negative"), ("bill", "high", 120, "very positive"))
    ag = am.Agreement({"A": {"s": a}, "near": {"s": near}, "far": {"s": far}}, s, bootstrap=0)
    m_near, m_far = ag.pair("A", "near"), ag.pair("A", "far")
    assert m_near.label_agreement_matched == m_far.label_agreement_matched == 0.0   # no exact matches
    assert m_near.label_weighted_kappa_quadratic_matched > m_far.label_weighted_kappa_quadratic_matched
    assert m_near.label_alpha_matched > m_far.label_alpha_matched


def test_weighted_kappa_matches_coefficient_function():
    s = am.atsa(polarities=FIVE)
    a = [(("w%d" % k, 5 * k, 5 * k + 2), p) for k, p in enumerate(FIVE + FIVE[::-1])]
    b = [(("w%d" % k, 5 * k, 5 * k + 2), p) for k, p in enumerate(FIVE[1:] + FIVE[:1] + FIVE[::-1])]
    m = am.Agreement({"A": {"s": a}, "B": {"s": b}}, s, bootstrap=0).pair("A", "B")
    la, lb = [p for _, p in a], [p for _, p in b]
    expected = am.cohen_kappa(la, lb, labels=FIVE, weights="linear")
    assert m.label_weighted_kappa_linear_matched == pytest.approx(expected)


def test_label_outside_the_scale_is_left_out_of_ordered_measures():
    s = am.atsa(polarities=["negative", "neutral", "positive"])
    a = [(("x", 0, 1), "positive"), (("y", 2, 3), "negative"), (("z", 4, 5), "positive")]
    b = [(("x", 0, 1), "positive"), (("y", 2, 3), "neutral"), (("z", 4, 5), "positive"), (("z", 4, 5), "neutral")]
    m = am.Agreement({"A": {"s": a}, "B": {"s": b}}, s, bootstrap=0).pair("A", "B")
    assert not math.isnan(m.label_weighted_kappa_linear_matched)   # "neutral|positive" on z is skipped


def test_numeric_scale_without_order_spaces_its_categories_on_matched_units():
    la, lb = [1, 2, 4, 5, 2], [2, 2, 5, 4, 1]                                     # nobody used 3
    a = [((f"w{k}", 5 * k, 5 * k + 2), p) for k, p in enumerate(la)]
    b = [((f"w{k}", 5 * k, 5 * k + 2), p) for k, p in enumerate(lb)]
    data = {"A": {"s": a}, "B": {"s": b}}
    spaced = am.Agreement(data, am.atsa(level="ordinal", categories=[1, 2, 3, 4, 5]), bootstrap=0).pair("A", "B")
    assert spaced.label_weighted_kappa_linear_matched == pytest.approx(
        am.cohen_kappa(la, lb, labels=[1, 2, 3, 4, 5], weights="linear"))
    used = am.Agreement(data, am.atsa(level="ordinal"), bootstrap=0).pair("A", "B")
    assert used.label_weighted_kappa_linear_matched == pytest.approx(am.cohen_kappa(la, lb, weights="linear"))
    assert used.label_weighted_kappa_linear_matched != pytest.approx(spaced.label_weighted_kappa_linear_matched)


def test_numeric_scale_takes_labels_written_as_text():
    s = am.aste(polarities=[1, 2, 3, 4, 5])
    a = [("pizza", "great", "5"), ("staff", "rude", "1")]                  # as read from a CSV file
    b = [("pizza", "great", "4"), ("staff", "rude", "2")]
    m = am.Agreement({"A": {"s": a}, "B": {"s": b}}, s, bootstrap=0).pair("A", "B")
    assert m.label_weighted_kappa_quadratic_matched == pytest.approx(
        am.cohen_kappa([5, 1], [4, 2], labels=[1, 2, 3, 4, 5], weights="quadratic"))
    assert m.label_alpha_matched == pytest.approx(
        am.krippendorff_alpha([(5, 4), (1, 2)], level="ordinal", order=[1, 2, 3, 4, 5]))


def test_ordinal_alpha_leaves_out_units_with_two_labels():
    s = am.aste(polarities=["negative", "neutral", "positive"])
    pizza = (("pizza", 4, 9), ("great", 14, 19))
    a = {"s1": [(*pizza, "positive")], "s2": [(*pizza, "negative")], "s3": [(*pizza, "positive"), (*pizza, "neutral")]}
    b = {"s1": [(*pizza, "neutral")], "s2": [(*pizza, "negative")], "s3": [(*pizza, "positive")]}
    with pytest.warns(UserWarning, match="two or more labels"):
        ag = am.Agreement({"A": a, "B": b}, s, bootstrap=0)
    expected = am.krippendorff_alpha([("positive", "neutral"), ("negative", "negative")], level="ordinal",
                                     order=s.order)                     # s3: "neutral|positive" is not on the scale
    assert ag.alpha(level="ordinal") == pytest.approx(expected)


def test_interval_scale_leaves_out_units_with_two_labels():
    s = am.tuples(["aspect", "score"], label="score", spans=["aspect"], level="interval")
    a = {1: [(("pizza", 0, 5), 3), (("pizza", 0, 5), 4)], 2: [(("staff", 0, 5), 2)], 3: [(("view", 0, 4), 5)]}
    b = {1: [(("pizza", 0, 5), 3)], 2: [(("staff", 0, 5), 2)], 3: [(("view", 0, 4), 4)]}
    with pytest.warns(UserWarning, match="interval alpha leaves them out"):
        ag = am.Agreement({"A": a, "B": b}, s, bootstrap=100, intervals="all")
    m = ag.pair("A", "B")                                               # item 1: "3|4" is not a number
    assert m.label_alpha_matched == pytest.approx(am.krippendorff_alpha([(2, 2), (5, 4)], level="interval"))
    assert "label_alpha_matched_ci" in m
    assert ag.alpha(level="interval") == pytest.approx(am.krippendorff_alpha([(2, 2), (5, 4)], level="interval"))


# ------------------------------------------------------------------------------------- DimABSA ratings
def test_rating_is_read_from_many_shapes():
    s = am.dimaste()
    rows = [("pizza", "great", "7.50#6.25"), {"Aspect": "pizza", "Opinion": "great", "VA": [7.5, 6.25]},
            ("pizza", "great", {"valence": 7.5, "arousal": 6.25})]
    assert {s.normalize(s.row(r))["va"] for r in rows} == {(7.5, 6.25)}
    with pytest.raises(am.errors.AnnotationError, match="rating"):
        am.Agreement({"A": {"s": [("pizza", "great", "7.5")]}}, s)


def test_rating_is_not_part_of_the_unit():
    s = am.dimasqp()
    assert s.identity == ("aspect", "category", "opinion")
    assert s.presence and s.headline == "detection_f1"
    assert "va" not in s.value_set_fields and "va" not in s.conditional_fields


def test_rating_measures_on_matched_units():
    a = [("pizza", "great", "7.00#6.00"), ("service", "slow", "3.00#5.00"), ("wine", "cheap", "6.00#4.00")]
    b = [("pizza", "great", "8.00#6.00"), ("service", "slow", "2.00#6.00"), ("bread", "stale", "3.00#4.00")]
    m = am.Agreement({"A": {"s1": a}, "B": {"s1": b}}, am.dimaste(), bootstrap=0).pair("A", "B")
    assert m.detection_f1 == pytest.approx(2 / 3)
    assert m.va_rmse == pytest.approx(math.sqrt((1 + 2) / 2))          # squared distances 1 and 1 + 1
    assert m.valence_rmse == pytest.approx(1.0)
    assert m.arousal_rmse == pytest.approx(math.sqrt(0.5))
    credit = (1 - 1 / math.sqrt(128)) + (1 - math.sqrt(2) / math.sqrt(128))
    assert m.continuous_f1 == pytest.approx(2 * credit / 6)


def test_continuous_f1_equals_dimabsa_cf1_with_one_annotator_as_gold():
    rng = np.random.default_rng(3)
    gold, pred = {}, {}
    for i in range(30):
        units = [(f"a{k}", f"o{k}") for k in range(int(rng.integers(1, 4)))]
        gold[i] = [(x, y, f"{rng.uniform(1, 9):.2f}#{rng.uniform(1, 9):.2f}") for x, y in units]
        kept = units[: int(rng.integers(0, len(units) + 1))] + [("extra", "o")] * int(rng.integers(0, 2))
        pred[i] = [(x, y, f"{rng.uniform(1, 9):.2f}#{rng.uniform(1, 9):.2f}") for x, y in kept]
    # cF1 as in the official DimABSA evaluation script (exact match of aspect and opinion).
    ctp = n_gold = n_pred = 0
    for i in gold:
        n_gold += len(gold[i])
        n_pred += len(pred[i])
        for ga, go, gva in gold[i]:
            for pa, po, pva in pred[i]:
                if (ga, go) == (pa, po):
                    gv, garo = map(float, gva.split("#"))
                    pv, paro = map(float, pva.split("#"))
                    ctp += max(0.0, 1 - math.hypot(pv - gv, paro - garo) / math.sqrt(128))
    precision, recall = ctp / n_pred, ctp / n_gold
    cf1 = 2 * precision * recall / (precision + recall)
    ag = am.Agreement({"gold": gold, "pred": pred}, am.dimaste(case_sensitive=True), bootstrap=0)
    assert ag.pair("gold", "pred").continuous_f1 == pytest.approx(cf1)


def test_rating_alpha_over_all_annotators():
    rng = np.random.default_rng(7)
    data = {name: {} for name in ("A", "B", "C")}
    for i in range(40):
        v = rng.uniform(2, 8)
        for name, noise in (("A", 0.2), ("B", 0.4), ("C", 2.0)):
            data[name][i] = [("food", "good", f"{v + rng.normal(0, noise):.2f}#{rng.uniform(1, 9):.2f}")]
    ag = am.Agreement(data, am.dimaste(), bootstrap=0)
    alphas = ag.rating_alpha()
    assert set(alphas) == {"valence", "arousal"}
    assert alphas["valence"] > 0.5 > alphas["arousal"]                 # arousal is noise here
    assert ag.rating_alpha("valence") == alphas["valence"]
    assert ag.report().dataset["valence_alpha"] == pytest.approx(alphas["valence"])


def test_rating_alpha_needs_a_rating():
    with pytest.raises(ValueError, match="rating_alpha"):
        am.Agreement({"A": {1: "x"}, "B": {1: "x"}}).rating_alpha()


def test_custom_one_dimensional_intensity():
    s = am.tuples(["aspect", "intensity"], spans=["aspect"], rating="intensity", rating_dims=("intensity",),
                  rating_range=(1, 5))
    a = [(("food", 0, 4), 4)]
    b = [(("food", 0, 4), 5)]
    m = am.Agreement({"A": {"s": a}, "B": {"s": b}}, s, bootstrap=0).pair("A", "B")
    assert m.intensity_rmse == 1.0
    assert m.continuous_f1 == pytest.approx(1 - 1 / 4)


@pytest.mark.parametrize("bad", [dict(rating="x"), dict(label="b", rating="b"), dict(rating="b", rating_range=(9, 1)),
                                 dict(identity=("a", "b"), rating="b")])
def test_bad_rating_options(bad):
    with pytest.raises(ValueError):
        am.Scheme(fields=("a", "b"), **bad)
