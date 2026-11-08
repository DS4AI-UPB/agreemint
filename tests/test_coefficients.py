import math
import random

import numpy as np
import pytest

import agreemint as am
from agreemint import coefficients as co

# Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability": 4 coders, 12 units, missing data.
KRIPP = [
    [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],
    [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
    [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None],
    [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None],
]
KRIPP_UNITS = [list(u) for u in zip(*KRIPP)]

# Fleiss (1971) as on Wikipedia: 10 subjects, 14 raters, 5 categories; kappa = 0.210.
FLEISS = [[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
          [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]]


@pytest.mark.parametrize("level,expected", [("nominal", 0.743), ("ordinal", 0.815), ("interval", 0.849),
                                            ("ratio", 0.797)])
def test_krippendorff_published_example(level, expected):
    assert co.krippendorff_alpha(KRIPP_UNITS, level=level) == pytest.approx(expected, abs=5e-4)


def test_fleiss_published_example():
    assert co.fleiss_kappa(FLEISS, counts=True) == pytest.approx(0.20993, abs=1e-5)


def test_fleiss_from_ratings_equals_counts():
    ratings = [[c for c, k in enumerate(row) for _ in range(k)] for row in FLEISS]
    assert co.fleiss_kappa(ratings) == pytest.approx(co.fleiss_kappa(FLEISS, counts=True))


def test_fleiss_needs_equal_raters():
    with pytest.raises(ValueError):
        co.fleiss_kappa([["a", "b"], ["a"]])


def test_cohen_textbook():
    # 50 items: both yes 20, A yes/B no 5, A no/B yes 10, both no 15 -> po=.7, pe=.5, kappa=.4
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert co.cohen_kappa(a, b) == pytest.approx(0.4)
    assert co.observed_agreement(a, b) == pytest.approx(0.7)
    # Scott's pi uses pooled marginals: p_y = (25+30)/100
    pe = 0.55 ** 2 + 0.45 ** 2
    assert co.scott_pi(a, b) == pytest.approx((0.7 - pe) / (1 - pe))
    assert co.bennett_s(a, b) == pytest.approx((0.7 - 0.5) / 0.5)
    pe1 = 2 * 0.55 * 0.45
    assert co.gwet_ac1(a, b) == pytest.approx((0.7 - pe1) / (1 - pe1))


def test_degenerate_conventions():
    a = b = ["pos"] * 5
    assert math.isnan(co.cohen_kappa(a, b))
    assert co.cohen_kappa(a, b, degenerate="one") == 1.0
    assert co.krippendorff_alpha(zip(a, b), degenerate="one") == 1.0
    assert math.isnan(co.krippendorff_alpha(zip(a, b)))
    # disagreement on a single-label pair is not perfect: still undefined, never 1
    assert co.cohen_kappa(["x", "x"], ["y", "y"]) == 0.0
    with pytest.raises(ValueError):
        co.cohen_kappa(a, b, degenerate="zero")


def test_empty_and_mismatched():
    assert math.isnan(co.cohen_kappa([], []))
    assert math.isnan(co.krippendorff_alpha([[1], [2]]))
    with pytest.raises(ValueError):
        co.cohen_kappa([1, 2], [1])


def test_f1_helpers():
    assert co.f1(2, 3, 5) == pytest.approx(0.5)
    assert math.isnan(co.f1(0, 0, 0))
    assert co.macro_f1(["a", "b"], ["a", "a"], ["a", "b"]) == pytest.approx((2 / 3 + 0) / 2)


def test_ordinal_order_argument():
    units = [["low", "mid"], ["mid", "mid"], ["high", "low"]]
    # sorting alphabetically would put "high" < "low" < "mid"; the given order changes the result
    a1 = co.krippendorff_alpha(units, level="ordinal", order=["low", "mid", "high"])
    a2 = co.krippendorff_alpha(units, level="ordinal")
    assert a1 != pytest.approx(a2)
    with pytest.raises(ValueError):
        co.krippendorff_alpha(units, level="ordinal", order=["low", "mid"])


def _random_pairs(seed, n=40, labels=("pos", "neg", "neu")):
    rng = random.Random(seed)
    a = [rng.choice(labels) for _ in range(n)]
    b = [x if rng.random() < 0.6 else rng.choice(labels) for x in a]
    return a, b


@pytest.mark.parametrize("seed", range(20))
def test_matches_sklearn(seed):
    sk = pytest.importorskip("sklearn.metrics")
    a, b = _random_pairs(seed)
    assert co.cohen_kappa(a, b) == pytest.approx(sk.cohen_kappa_score(a, b))
    order = ["neg", "neu", "pos"]
    for w in ("linear", "quadratic"):
        assert co.cohen_kappa(a, b, labels=order, weights=w) == pytest.approx(
            sk.cohen_kappa_score(a, b, labels=order, weights=w))
    assert co.macro_f1(a, b, order) == pytest.approx(
        sk.f1_score(a, b, labels=order, average="macro", zero_division=0))


@pytest.mark.parametrize("seed", range(20))
def test_matches_krippendorff_package(seed):
    kp = pytest.importorskip("krippendorff")
    rng = random.Random(seed)
    data = [[rng.choice([1, 2, 3, 4, None]) for _ in range(30)] for _ in range(3)]
    units = [list(u) for u in zip(*data)]
    mat = np.array([[np.nan if v is None else v for v in row] for row in data], dtype=float)
    for level in ("nominal", "ordinal", "interval", "ratio"):
        assert co.krippendorff_alpha(units, level=level) == pytest.approx(
            kp.alpha(reliability_data=mat, level_of_measurement=level), abs=1e-9)


def test_nan_marks_a_missing_value_like_none():
    kp = pytest.importorskip("krippendorff")
    nan = np.nan
    mat = np.array([[1, 2, 3, 3, nan, 1, nan], [1, 2, nan, 3, 2, nan, nan], [nan, 2, 3, 1, 2, 2, nan]])
    units = mat.T.tolist()                                     # NaN, as NumPy and pandas mark a missing value
    for level in ("nominal", "ordinal", "interval", "ratio"):
        assert co.krippendorff_alpha(units, level=level) == pytest.approx(
            kp.alpha(reliability_data=mat, level_of_measurement=level), abs=1e-9)
    with_none = [[None if math.isnan(v) else v for v in u] for u in units]
    assert co.krippendorff_alpha(list(mat.T)) == co.krippendorff_alpha(with_none)   # NumPy floats too


@pytest.mark.parametrize("seed", range(10))
def test_matches_statsmodels_fleiss(seed):
    ir = pytest.importorskip("statsmodels.stats.inter_rater")
    rng = np.random.default_rng(seed)
    ratings = rng.integers(0, 4, size=(25, 5))
    table, _ = ir.aggregate_raters(ratings)
    assert co.fleiss_kappa(ratings.tolist()) == pytest.approx(ir.fleiss_kappa(table))


def test_top_level_exports():
    assert am.cohen_kappa is co.cohen_kappa
    assert am.krippendorff_alpha is co.krippendorff_alpha
