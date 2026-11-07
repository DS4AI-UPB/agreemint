"""Real crowd annotation: a sample of the TOXICSPANS dataset, checked against independent computations."""
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

import agreemint as am

SAMPLE = Path(__file__).parent / "data" / "toxic_spans" / "toxic_spans_sample.csv"
FIELDS = {"entity": (None, "start", "end"), "type": "type"}


def load_by_hand():
    """{rater: {comment: {(start, end): {types}}}}, read with the csv module only."""
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    with open(SAMPLE, newline="") as f:
        for row in csv.DictReader(f):
            spans = data[row["rater"]][row["comment_id"]]
            if row["start"]:
                spans[(int(row["start"]), int(row["end"]))].add(row["type"])
    return data


@pytest.fixture(scope="module")
def typed():
    return am.Agreement.read(SAMPLE, am.spans(), item="comment_id", annotator="rater", fields=FIELDS)


def test_sample_is_read_completely(typed):
    assert typed.annotators == ["r1", "r2", "r3"]
    assert len(typed.items) == 200
    assert typed.span_modes == {"entity": "offsets"}


def test_detection_f1_matches_hand_computation(typed):
    data = load_by_hand()
    for a, b in combinations(["r1", "r2", "r3"], 2):
        shared = total = 0
        for comment in data[a]:
            sa, sb = set(data[a][comment]), set(data[b][comment])
            shared += len(sa & sb)
            total += len(sa) + len(sb)
        assert typed.pair(a, b, bootstrap=0).detection_f1 == pytest.approx(2 * shared / total)


def test_alpha_matches_krippendorff_package(typed):
    krippendorff = pytest.importorskip("krippendorff")
    data = load_by_hand()
    raters = ["r1", "r2", "r3"]
    columns = []
    for comment in data["r1"]:
        # Units of analysis: every span any rater marked; its value is the (combined) type, or
        # "not marked" for a rater who finished the comment without marking it.
        for span in sorted(set().union(*(data[r][comment] for r in raters))):
            columns.append(["|".join(sorted(data[r][comment][span])) if span in data[r][comment] else "none"
                            for r in raters])
    codes = {v: k for k, v in enumerate(sorted({v for c in columns for v in c}))}
    matrix = np.array([[codes[c[k]] for c in columns] for k in range(len(raters))], dtype=float)
    expected = krippendorff.alpha(reliability_data=matrix, level_of_measurement="nominal")
    assert typed.alpha() == pytest.approx(expected, abs=1e-12)


def test_kappa_on_open_set_is_low_but_detection_and_labels_are_not(typed):
    # Without true negatives, kappa over the union of units counts every span marked by one rater
    # as a disagreement; detection F1 and label agreement on matched spans separate the two stages.
    m = typed.pair("r1", "r2", bootstrap=0)
    assert m.cohen_kappa < 0 < m.detection_f1
    assert m.label_agreement_matched > m.detection_f1


def test_lenient_f1_shows_boundary_disagreement():
    untyped = am.Agreement.read(SAMPLE, am.spans(typed=False), item="comment_id", annotator="rater",
                                fields={"entity": (None, "start", "end")}, bootstrap=0)
    assert untyped.f1(kind="lenient") > untyped.f1(kind="exact") + 0.1
    strict = am.Agreement.read(SAMPLE, am.spans(typed=False), item="comment_id", annotator="rater",
                               fields={"entity": (None, "start", "end")}, bootstrap=0, min_overlap=0.5)
    assert untyped.f1(kind="exact") <= strict.f1(kind="lenient") <= untyped.f1(kind="lenient")


def test_overall_alpha_interval_on_real_data(typed):
    m = typed.alpha_interval(bootstrap=200)
    lo, hi = m.krippendorff_alpha_ci
    assert lo <= m.krippendorff_alpha <= hi


def test_mean_interval_on_real_data(typed):
    # The raters of a comment are interchangeable, so the mean over pairs is the quantity of interest.
    m = typed.mean_interval(bootstrap=200)
    assert m.score_metric == "exact_f1" and m.n_pairs == 3
    assert m.score == pytest.approx(typed.score())
    lo, hi = m.score_ci
    assert lo < m.score < hi
