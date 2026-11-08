import json
import math
import random
import warnings
from pathlib import Path

import pytest

import agreemint as am
from agreemint.metrics import format_value

DATA = Path(__file__).parent / "data"

# Two annotators on one ASTE sentence: one shared triplet, one with a different sentiment, one extra.
A_ASTE = [(("burgers", 4, 11), ("top-notch", 17, 26), "positive"), (("fries", 32, 37), ("ok", 43, 45), "neutral")]
B_ASTE = [(("burgers", 4, 11), ("top-notch", 17, 26), "positive"), (("fries", 32, 37), ("ok", 43, 45), "negative"),
          (("cost", 60, 64), ("arm", 75, 78), "negative")]


def test_aste_hand_worked():
    m = am.Agreement({"A": {0: A_ASTE}, "B": {0: B_ASTE}}, am.aste(), bootstrap=0).pair("A", "B")
    # union of 3 units, labels (pos,pos) (neu,neg) (None,neg): po = 1/3, pe = 1/9 -> kappa = 0.25
    assert m.cohen_kappa == pytest.approx(0.25)
    # open set of units: the headline is exact-tuple F1 = detection F1 x label agreement = 0.8 x 0.5
    assert m.score == m.exact_f1 == pytest.approx(0.4) and m.score_metric == "exact_f1"
    assert m.detection_f1 == pytest.approx(2 * 2 / 5)
    assert m.exact_f1 == pytest.approx(2 * 1 / 5)
    assert m.label_agreement_matched == pytest.approx(0.5)
    assert m.element_f1 == pytest.approx({"aspect": 0.8, "opinion": 0.8, "polarity": 0.5})
    assert m.item_agreement == 0.0
    assert m.units_a == 2 and m.units_b == 3


def test_identical_annotations_score_one():
    data = {"A": {0: A_ASTE, 1: []}, "B": {0: list(A_ASTE), 1: []}}
    m = am.Agreement(data, am.aste(), bootstrap=0).pair("A", "B")
    for k in ("cohen_kappa", "detection_f1", "exact_f1", "lenient_f1", "item_agreement", "label_agreement_matched"):
        assert m[k] == pytest.approx(1.0), k


def test_closed_set_gives_true_negatives():
    cats = ["food", "service", "price", "ambience"]
    data = {"A": {0: [("food", "positive")]}, "B": {0: [("food", "positive"), ("price", "negative")]}}
    closed = am.Agreement(data, am.acsa(cats), bootstrap=0)
    opened = am.Agreement(data, am.acsa(), bootstrap=0)
    assert closed.cohen() == pytest.approx(5 / 9)       # po 3/4, pe 7/16
    assert opened.cohen() == pytest.approx(1 / 3)       # po 1/2, pe 1/4


def test_presence_task_headline_is_f1():
    data = {"A": {0: ["pizza", "service"]}, "B": {0: ["pizza"]}}
    ag = am.Agreement(data, am.ate(), bootstrap=0)
    m = ag.pair("A", "B")
    assert m.score_metric == "detection_f1" and m.score == pytest.approx(2 / 3)
    assert "cohen_kappa" not in m
    with pytest.raises(ValueError):
        ag.cohen()


def test_lenient_matching_is_optimal_not_greedy():
    # A: [0,10) and [8,12); B: [9,11) and [0,5). Greedy pairs B1 with A1 and strands B2.
    data = {"A": {0: [(0, 10), (8, 12)]}, "B": {0: [(9, 11), (0, 5)]}}
    m = am.Agreement(data, am.ate(), bootstrap=0).pair("A", "B")
    assert m.detection_f1 == 0.0
    assert m.lenient_f1 == pytest.approx(1.0)


def test_lenient_is_never_below_exact():
    # Units whose spans are all implicit (common in ACOS) and units with two labels still count.
    a = [(None, "food#quality", "positive", None), (("pizza", 0, 5), "food#quality", "positive", ("hot", 10, 13))]
    b = [(None, "food#quality", "positive", None), (("wine", 20, 24), "drinks#quality", "negative", ("cold", 30, 34))]
    m = am.Agreement({"A": {0: a}, "B": {0: b}}, am.asqp(), bootstrap=0).pair("A", "B")
    assert m.exact_f1 == m.lenient_f1 == pytest.approx(0.5)
    rng = random.Random(0)
    for _ in range(200):
        data = {who: {0: [(None if rng.random() < 0.3 else (rng.choice("abc"), s, s + rng.randint(1, 6)),
                           rng.choice("xy"), rng.choice(["positive", "negative"]), None)
                          for s in (rng.randint(0, 20) for _ in range(rng.randint(0, 4)))]} for who in "AB"}
        m = am.Agreement(data, am.asqp(), bootstrap=0).pair("A", "B")
        if not (math.isnan(m.exact_f1) or math.isnan(m.lenient_f1)):
            assert m.lenient_f1 >= m.exact_f1 - 1e-12


def test_text_lenient_needs_overlapping_words():
    # "the pizza" and "the service" share "the" but cannot overlap in the text.
    data = {"A": {0: [("the pizza", "FOOD")]}, "B": {0: [("the service", "FOOD")]}}
    assert am.Agreement(data, am.spans(), bootstrap=0).f1(kind="lenient") == 0.0


def test_only_shared_items_are_compared_and_none_means_not_done():
    data = {"A": {1: "x", 2: "y", 3: "x", 4: None}, "B": {1: "x", 2: "y", 4: "x"}}
    ag = am.Agreement(data, bootstrap=0)
    assert ag.pair("A", "B").n_items == 2
    assert ag.items == [1, 2, 3, 4]


def test_no_shared_items_warns():
    with pytest.warns(UserWarning, match="no two annotators share an item"):
        am.Agreement({"A": {"s1": "pos"}, "B": {"s2": "pos"}}, bootstrap=0)


def test_item_ids_written_differently_warn():
    with pytest.warns(UserWarning, match="written differently"):
        am.Agreement({"A": {"s1": "pos", 2: "neg", "s3": "pos"}, "B": {"S1 ": "pos", "2": "neg", "s3": "pos"}},
                     bootstrap=0)


def test_empty_everywhere_is_degenerate():
    data = {"A": {0: [], 1: []}, "B": {0: [], 1: []}}
    assert math.isnan(am.Agreement(data, am.ate(), bootstrap=0).score())
    assert am.Agreement(data, am.ate(), degenerate="one", bootstrap=0).score() == 1.0


def test_degenerate_one_covers_every_f1():
    data = {"A": {0: [], 1: []}, "B": {0: [], 1: []}}
    m = am.Agreement(data, am.spans(), degenerate="one", bootstrap=0).pair("A", "B")
    assert m.detection_f1 == m.exact_f1 == m.lenient_f1 == 1.0 and m.element_f1 == {"entity": 1.0, "type": 1.0}
    m = am.Agreement(data, am.spans(), bootstrap=0).pair("A", "B")
    assert math.isnan(m.lenient_f1) and math.isnan(m.element_f1["entity"])
    data = {"A": {0: [], 1: [(("x", 0, 1), "P")], 2: []}, "B": {0: [], 1: [(("x", 0, 1), "P")], 2: []}}
    m = am.Agreement(data, am.spans(), degenerate="one", bootstrap=200, intervals="all").pair("A", "B")
    assert m.lenient_f1_ci == m.exact_f1_ci == (1.0, 1.0) and "lenient_f1_ci_undefined" not in m


def test_three_annotators_light_alpha_fleiss():
    data = {"A": {i: v for i, v in enumerate("aabbcab")},
            "B": {i: v for i, v in enumerate("abbbcaa")},
            "C": {i: v for i, v in enumerate("aabbcbb")}}
    ag = am.Agreement(data, bootstrap=0)
    pairs = [am.cohen_kappa([data[x][i] for i in range(7)], [data[y][i] for i in range(7)])
             for x, y in (("A", "B"), ("A", "C"), ("B", "C"))]
    assert ag.cohen() == pytest.approx(sum(pairs) / 3)                       # Light's kappa
    units = [[data[a][i] for a in "ABC"] for i in range(7)]
    assert ag.alpha() == pytest.approx(am.krippendorff_alpha(units))
    assert ag.fleiss() == pytest.approx(am.fleiss_kappa(units))
    assert ag.cohen("A", "B") == pytest.approx(pairs[0])
    with pytest.raises(ValueError):
        ag.cohen("A")


def test_alpha_with_missing_items_uses_pairable_ones():
    data = {"A": {1: "x", 2: "y", 3: "x"}, "B": {1: "x", 2: "x"}, "C": {3: "y", 4: "x"}}
    ag = am.Agreement(data, bootstrap=0)
    assert ag.alpha() == pytest.approx(am.krippendorff_alpha([["x", "x"], ["y", "x"], ["x", "y"]]))
    assert math.isnan(ag.fleiss())                     # no item done by everyone


def test_distance_alpha_matches_its_definition():
    a = {0: [("pizza", "pos")], 1: [("staff", "neg"), ("wine", "pos")], 2: [], 3: [("view", "pos")]}
    b = {0: [("pizza", "pos")], 1: [("staff", "pos")], 2: [("bread", "neg")], 3: [("view", "pos")]}

    def distance(x, y):
        x, y = set(x), set(y)
        return 1 - 2 * len(x & y) / (len(x) + len(y)) if x or y else 0.0

    observed = sum(distance(a[i], b[i]) for i in a) / len(a)
    annotations = [(i, ann) for i in a for ann in (a[i], b[i])]
    between = [distance(x, y) for n, (i, x) in enumerate(annotations) for j, y in annotations[n + 1:] if i != j]
    m = am.Agreement({"A": a, "B": b}, am.atsa(), bootstrap=0).distance_alpha()
    assert m.observed_distance == pytest.approx(observed)
    assert m.expected_distance == pytest.approx(sum(between) / len(between))
    assert m.distance_alpha == pytest.approx(1 - observed / m.expected_distance)


def test_distance_alpha_gives_partial_credit():
    a = {i: [((f"w{i}", 3 * i, 3 * i + 2), "pos")] for i in range(20)}
    b = {i: [((f"w{i}", 3 * i, 3 * i + (2 if i % 2 else 3)), "pos")] for i in range(20)}    # half the boundaries differ
    ag = am.Agreement({"A": a, "B": b}, am.atsa(), bootstrap=200)
    exact, lenient = ag.distance_alpha(), ag.distance_alpha("lenient")
    assert lenient.distance_alpha == 1.0 > exact.distance_alpha
    lo, hi = exact.distance_alpha_ci
    assert lo <= exact.distance_alpha <= hi
    assert am.Agreement({"A": a, "B": a}, am.atsa(), bootstrap=0).distance_alpha().distance_alpha == 1.0


def test_ordinal_labels():
    sk = pytest.importorskip("sklearn.metrics")
    order = ["bad", "ok", "good", "great"]
    a = ["bad", "ok", "good", "great", "ok", "good", "bad", "great"]
    b = ["ok", "ok", "great", "great", "bad", "good", "bad", "good"]
    ag = am.Agreement({"A": dict(enumerate(a)), "B": dict(enumerate(b))}, am.labels(order=order), bootstrap=0)
    assert ag.weighted_kappa() == pytest.approx(sk.cohen_kappa_score(a, b, labels=order, weights="quadratic"))
    assert ag.weighted_kappa(weights="linear") == pytest.approx(
        sk.cohen_kappa_score(a, b, labels=order, weights="linear"))
    assert ag.alpha() == pytest.approx(am.krippendorff_alpha(zip(a, b), level="ordinal", order=order))
    _, labels = ag.confusion()
    assert labels == order


def test_ordinal_labels_off_the_scale():
    order = ["bad", "ok", "good"]
    a, b = ["bad", "ok", "good", "okay"], ["bad", "ok", "good", "good"]
    with pytest.warns(UserWarning, match="not on the ordered scale"):
        ag = am.Agreement({"A": dict(enumerate(a)), "B": dict(enumerate(b))}, am.labels(order=order), bootstrap=0)
    m = ag.pair("A", "B")
    assert m.cohen_kappa == pytest.approx(am.cohen_kappa(a, b))        # nominal measures keep the item
    assert m.weighted_kappa_quadratic == 1.0 and ag.alpha() == 1.0      # ordered ones leave it out


def test_ordinal_labels_without_an_order_must_be_numbers():
    sk = pytest.importorskip("sklearn.metrics")
    a, b = ["low", "mid", "high", "mid"], ["low", "high", "high", "mid"]
    with pytest.raises(am.errors.SchemeError, match="need their order"):
        am.Agreement({"A": dict(enumerate(a)), "B": dict(enumerate(b))}, am.labels(level="ordinal"))
    a, b = ["1", "2", "10", "2"], ["1", "10", "10", "2"]                  # numbers as read from a CSV file
    m = am.Agreement({"A": dict(enumerate(a)), "B": dict(enumerate(b))}, am.labels(level="ordinal"),
                     bootstrap=0).pair("A", "B")
    assert m.score == pytest.approx(sk.cohen_kappa_score([1, 2, 10, 2], [1, 10, 10, 2], weights="quadratic"))
    with pytest.raises(am.errors.SchemeError, match="interval labels must be numbers"):
        am.Agreement({"A": {1: "1", 2: "n/a"}, "B": {1: "1", 2: "2"}}, am.labels(level="interval"))


def test_nan_text_on_a_numeric_scale_is_a_missing_label():
    data = {"A": {1: "3", 2: "nan", 3: "4", 4: "2"}, "B": {1: "3", 2: "2", 3: "NaN", 4: "2"}}
    m = am.Agreement(data, am.labels(level="interval"), bootstrap=0).pair("A", "B")
    assert m.n_items == 2 and m.observed_agreement == 1.0               # not a label that never agrees
    with pytest.raises(am.errors.SchemeError, match="interval labels must be numbers"):
        am.Agreement({"A": {1: "3"}, "B": {1: "inf"}}, am.labels(level="interval"))


def test_categories_space_an_ordinal_scale_without_an_order():
    sk = pytest.importorskip("sklearn.metrics")
    a, b = [1, 2, 2, 4, 5, 5, 4, 1, 2, 4], [2, 2, 4, 4, 5, 4, 5, 1, 1, 2]           # nobody used 3
    data = {"A": dict(enumerate(a)), "B": dict(enumerate(b))}
    by_order = am.Agreement(data, am.labels(order=[1, 2, 3, 4, 5]), bootstrap=200).pair("A", "B")
    scheme = am.labels(level="ordinal", categories=[1, 2, 3, 4, 5])
    by_categories = am.Agreement(data, scheme, bootstrap=200).pair("A", "B")
    assert by_categories.score == by_order.score == pytest.approx(
        sk.cohen_kappa_score(a, b, labels=[1, 2, 3, 4, 5], weights="quadratic"))
    assert by_categories.score_ci == by_order.score_ci                   # the bootstrap spaces the scale the same way
    used_only = am.Agreement(data, am.labels(level="ordinal"), bootstrap=0).score()
    assert used_only == pytest.approx(sk.cohen_kappa_score(a, b, weights="quadratic"))   # 1, 2, 4, 5: one step apart
    beyond = {"A": {**data["A"], 10: 6}, "B": {**data["B"], 10: 6}}       # a label off the list still counts
    assert am.Agreement(beyond, scheme, bootstrap=0).score() == pytest.approx(
        sk.cohen_kappa_score(a + [6], b + [6], labels=[1, 2, 3, 4, 5, 6], weights="quadratic"))


def test_ordinal_headline_is_quadratic_weighted_kappa():
    sk = pytest.importorskip("sklearn.metrics")
    order = ["bad", "ok", "good", "great"]
    a = ["bad", "ok", "good", "great", "ok", "good", "bad", "great"]
    b = ["ok", "ok", "great", "great", "bad", "good", "bad", "good"]
    m = am.Agreement({"A": dict(enumerate(a)), "B": dict(enumerate(b))}, am.labels(order=order)).pair("A", "B")
    assert m.score_metric == "weighted_kappa_quadratic"
    assert m.score == pytest.approx(sk.cohen_kappa_score(a, b, labels=order, weights="quadratic"))
    lo, hi = m.score_ci
    assert lo <= m.score <= hi


def test_relations_end_to_end():
    a = [{"head": "coffee", "head_category": "drink", "relation": "content-container", "tail": "cup",
          "tail_category": "container"}]
    b = [("cup", "container", "content-container", "coffee", "drink")]      # reversed direction
    m = am.Agreement({"A": {0: a}, "B": {0: b}}, am.relations(), bootstrap=0).pair("A", "B")
    assert m.detection_f1 == 1.0
    assert m.label_agreement_matched == 0.0
    assert m.label_agreement_ignoring_direction == 1.0
    assert m.head_type_agreement == 1.0 and m.tail_type_agreement == 1.0


def test_relation_lenient_f1_when_boundaries_change_the_order_of_the_arguments():
    a = [("the pizza", "food", "served_by", "service", "org")]          # "the pizza" sorts after "service"
    b = [("pizza", "food", "served_by", "service", "org")]
    m = am.Agreement({"A": {"s": a}, "B": {"s": b}}, am.relations(), bootstrap=0).pair("A", "B")
    assert m.exact_f1 == 0.0 and m.lenient_f1 == 1.0
    reversed_b = {"A": {"s": a}, "B": {"s": [("service", "org", "served_by", "pizza", "food")]}}
    assert am.Agreement(reversed_b, am.relations(), bootstrap=0).pair("A", "B").lenient_f1 == 0.0
    assert am.Agreement(reversed_b, am.relations(directed=False), bootstrap=0).pair("A", "B").lenient_f1 == 1.0


def test_span_comparison_mode():
    # every span has text -> compared by text
    ag = am.Agreement({"A": {0: [("pizza", 4, 9)]}, "B": {0: ["Pizza"]}}, am.ate(), bootstrap=0)
    assert ag.span_modes == {"aspect": "text"} and ag.f1() == 1.0
    # offsets on one side, text only on the other: nothing to compare them by
    with pytest.raises(ValueError, match="offsets"):
        am.Agreement({"A": {0: [(4, 9)]}, "B": {0: ["pizza"]}}, am.ate())
    # every span has offsets -> offsets win (same text elsewhere is a different unit)
    ag = am.Agreement({"A": {0: [("pizza", 4, 9)]}, "B": {0: [("pizza", 30, 35)]}}, am.ate(), bootstrap=0)
    assert ag.span_modes == {"aspect": "offsets"} and ag.f1() == 0.0
    # by text, two mentions of the same words in one item are one unit, with a warning
    with pytest.warns(UserWarning, match="merged"):
        am.Agreement({"A": {0: [("Paris", "LOC"), ("Paris", "LOC")]}, "B": {0: [("Paris", "LOC")]}}, am.spans())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        am.Agreement({"A": {0: [(("Paris", 0, 5), "LOC"), (("Paris", 20, 25), "LOC")]},
                      "B": {0: [(("Paris", 0, 5), "LOC")]}}, am.spans())


def test_bad_input_messages():
    with pytest.raises(ValueError, match="annotator 'A', item 0"):
        am.Agreement({"A": {0: ["only-one-field"]}}, am.aste())
    with pytest.raises(ValueError, match="twice"):
        am.Agreement([("A", 0, "x"), ("A", 0, "y")])
    with pytest.raises(ValueError, match="unknown scheme"):
        am.Agreement({}, "nope")


def test_from_long_and_triples():
    recs = [{"annotator": "A", "item": 1, "annotation": "x"}, {"annotator": "B", "item": 1, "annotation": "x"},
            {"annotator": "A", "item": 2, "annotation": "y"}, {"annotator": "B", "item": 2, "annotation": "x"}]
    ag = am.Agreement.from_long(recs, bootstrap=0)
    assert ag.observed() == 0.5
    assert am.Agreement([(r["annotator"], r["item"], r["annotation"]) for r in recs], bootstrap=0).observed() == 0.5


def test_against_blocks_and_threshold():
    ref = {i: "x" if i % 2 else "y" for i in range(40)}
    good = dict(ref)
    drift = {i: (v if i < 20 else ("x" if v == "y" else "y")) for i, v in ref.items()}
    ag = am.Agreement({"ref": ref, "good": good, "drift": drift}, bootstrap=0)
    res = ag.against("ref", block_size=10, threshold=0.6)
    assert res["good"].passes is True and res["drift"].passes is False
    assert [b["score"] for b in res["drift"].blocks] == pytest.approx([1, 1, -1, -1])
    assert res["drift"].blocks[0]["range"] == (1, 10)
    assert res["drift"].block_change == pytest.approx(-2) and "block_change_ci" not in res["drift"]


def test_short_last_block_joins_the_one_before():
    ref = {i: "x" if i % 2 else "y" for i in range(45)}
    ag = am.Agreement({"ref": ref, "other": dict(ref)}, bootstrap=0)
    blocks = ag.against("ref", block_size=20)["other"].blocks
    assert [b["range"] for b in blocks] == [(1, 20), (21, 45)]
    ag = am.Agreement({"ref": {i: "x" for i in range(55)}, "other": {i: "x" for i in range(55)}}, bootstrap=0)
    assert [b["range"] for b in ag.against("ref", block_size=20)["other"].blocks] == [(1, 20), (21, 40), (41, 55)]


def test_exact_f1_headline_interval_and_kappa_interval():
    rng = random.Random(3)
    data = {who: {i: [((f"a{k}", 10 * k, 10 * k + 3), rng.choice(["pos", "neg"])) for k in range(3)
                      if rng.random() < 0.8] for i in range(40)} for who in "AB"}
    m = am.Agreement(data, am.atsa(), bootstrap=300).pair("A", "B")
    assert m.score_metric == "exact_f1" and m.score == m.exact_f1
    assert m.exact_f1 == pytest.approx(m.detection_f1 * m.label_agreement_matched)
    for key in ("score", "cohen_kappa", "detection_f1"):
        lo, hi = m[f"{key}_ci"]
        assert lo <= m[key] <= hi


def test_lenient_matching_on_a_long_chain_of_overlaps():
    # Every span of B overlaps two spans of A; the augmenting paths are as long as the item.
    n = 3000
    a = [(("x", 2 * k, 2 * k + 2), "T") for k in range(n)]
    b = [(("x", 2 * k + 1, 2 * k + 3), "T") for k in range(n)]
    ag = am.Agreement({"A": {"doc": a}, "B": {"doc": b}}, am.spans(), bootstrap=0)
    assert ag.f1(kind="lenient") == 1.0 and ag.f1() == 0.0


def test_units_outside_the_universe_warn():
    data = {"A": {"r": [("food", "positive")]}, "B": {"r": [("fod", "positive")]}}
    with pytest.warns(UserWarning, match="not in the scheme's universe"):
        am.Agreement(data, am.acsa(["food", "service"]), bootstrap=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        am.Agreement({"A": {"r": [("food", "positive")]}, "B": {"r": [("service", "negative")]}},
                     am.acsa(["food", "service"]), bootstrap=0)


def test_report_counts_undefined_pairs():
    ag = am.Agreement({"A": {1: "x", 2: "x"}, "B": {1: "x", 2: "x"}, "C": {1: "x", 2: "y"}}, bootstrap=0)
    assert ag.cohen() == 0.0
    assert "score undefined for 1 of 3 pairs" in str(ag.report())


def test_block_change_interval():
    rng = random.Random(1)
    ref = {i: rng.choice("xyz") for i in range(120)}
    other = {i: v if rng.random() < 0.8 else rng.choice("xyz") for i, v in ref.items()}
    m = am.Agreement({"ref": ref, "other": other}, bootstrap=500).against("ref", block_size=20)["other"]
    lo, hi = m.block_change_ci
    assert lo <= m.block_change <= hi


def test_disagreements_and_confusion():
    ag = am.Agreement({"A": {0: A_ASTE}, "B": {0: B_ASTE}}, am.aste(), bootstrap=0)
    (d,) = ag.disagreements("A", "B")
    assert d["only_B"] == ["cost[60,64], arm[75,78]"]
    assert d["label_differs"] == ["fries[32,37], ok[43,45]"]
    mat, labels = ag.confusion("A", "B")
    assert mat.sum() == 3 and None in labels


def test_annotator_names_that_clash_with_disagreement_keys():
    data = {who: {1: [("pizza", polarity)]} for who, polarity in (("item", "pos"), ("b", "neg"), ("only_b", "pos"))}
    ag = am.Agreement(data, am.atsa(), bootstrap=0)
    for a, b in (("item", "b"), ("b", "only_b")):
        with pytest.raises(ValueError, match="clash"):
            ag.disagreements(a, b)


def test_agreement_per_label():
    sk = pytest.importorskip("sklearn.metrics")
    a, b = list("xyxyyxzz"), list("xyyyxxzy")
    ag = am.Agreement({"A": dict(enumerate(a)), "B": dict(enumerate(b))}, bootstrap=0)
    for label, m in ag.per_label("A", "B").items():
        both = sum(x == y == label for x, y in zip(a, b))
        assert m.specific_agreement == pytest.approx(2 * both / (a.count(label) + b.count(label)))
        assert m.kappa == pytest.approx(sk.cohen_kappa_score([x == label for x in a], [y == label for y in b]))
        assert (m.units_a, m.units_b) == (a.count(label), b.count(label))
    # for tuples, specific agreement is exact-tuple F1 restricted to one label, and kappa does not apply
    tuples = am.Agreement({"A": {0: A_ASTE}, "B": {0: B_ASTE}}, am.aste(), bootstrap=0)
    per = tuples.per_label("A", "B")
    shared = sum(m.specific_agreement * (m.units_a + m.units_b) / 2 for m in per.values())
    assert 2 * shared / sum(m.units_a + m.units_b for m in per.values()) == pytest.approx(tuples.f1(kind="exact"))
    assert "kappa" not in per["positive"]
    relations = am.Agreement({"A": {0: [("coffee", "drink", "contains", "cup", "container")]},
                              "B": {0: [("cup", "container", "contains", "coffee", "drink")]}}, am.relations())
    assert list(relations.per_label("A", "B")) == ["contains"]                 # grouped without the direction
    with pytest.raises(am.errors.OptionError):
        am.Agreement({"A": {0: ["pizza"]}, "B": {0: ["pizza"]}}, am.ate()).per_label()


def test_without_shared_items_per_label_and_mean_interval_say_so():
    with pytest.warns(UserWarning, match="share an item"):
        ag = am.Agreement({"A": {1: "x", 2: "y"}, "B": {3: "x", 4: "y"}})
    for method in (ag.per_label, ag.mean_interval):
        with pytest.raises(am.errors.CoefficientError, match="no two annotators share an item"):
            method()
    with pytest.raises(am.errors.OptionError, match="at least two annotators"):
        am.Agreement({"A": {1: "x"}}).mean_interval()


def test_agreement_per_label_over_pairs():
    data = {"A": dict(enumerate("xyxyxyxyxy")), "B": dict(enumerate("xyxyxyyyxy")), "C": dict(enumerate("xxxyxyxyxx"))}
    ag = am.Agreement(data, bootstrap=200)
    per = ag.per_label()
    pairs = [ag.per_label(a, b)["x"].specific_agreement for a, b in (("A", "B"), ("A", "C"), ("B", "C"))]
    assert per["x"].specific_agreement == pytest.approx(sum(pairs) / 3)
    assert per["x"].units == sum(v.count("x") for v in ("xyxyxyxyxy", "xyxyxyyyxy", "xxxyxyxyxx"))
    assert per["x"].n_pairs == 3
    lo, hi = per["x"].specific_agreement_ci
    assert lo <= per["x"].specific_agreement <= hi


def test_terminal_friendly_output():
    ag = am.Agreement({"A": {0: A_ASTE, 1: A_ASTE}, "B": {0: B_ASTE, 1: A_ASTE}}, am.aste(), bootstrap=20)
    assert type(ag.alpha()) is float and type(ag.cohen()) is float
    text = repr(ag.pair("A", "B"))
    assert text.startswith("Metrics\n") and "\n  cohen_kappa " in text and "95% CI" in text
    same_unit = am.Agreement({"A": {0: [("Pizza", "positive")]}, "B": {0: [("pizza", "negative")]}}, am.atsa())
    (d,) = same_unit.disagreements("A", "B")                # matched by identity, not by display text
    assert d["only_A"] == d["only_B"] == [] and d["label_differs"] == ["Pizza"]


def test_values_that_round_to_zero_print_without_a_sign():
    assert format_value(-0.0) == format_value(-1e-17) == "0.000"
    assert format_value(-0.25) == "-0.250" and format_value(float("nan")) == "nan"


def test_bootstrap_interval_is_reproducible():
    data = {"A": {i: "x" if i % 3 else "y" for i in range(30)}, "B": {i: "x" if i % 4 else "y" for i in range(30)}}
    m1 = am.Agreement(data, bootstrap=300).pair("A", "B")
    m2 = am.Agreement(data, bootstrap=300).pair("A", "B")
    assert m1.score_ci == m2.score_ci
    lo, hi = m1.score_ci
    assert lo <= m1.score <= hi


def test_intervals_do_not_depend_on_the_order_of_the_items():
    rng = random.Random(3)
    a = {f"d{k}": rng.choice("xyz") for k in range(40)}                         # "d10" sorts before "d2"
    b = {i: v if rng.random() < 0.7 else rng.choice("xyz") for i, v in a.items()}
    ag = am.Agreement({"A": a, "B": b})
    again = am.Agreement({name: dict(reversed(list(d.items()))) for name, d in (("A", a), ("B", b))})
    m = ag.pair("A", "B")
    assert m.score_ci == again.pair("A", "B").score_ci
    assert ag.per_label("A", "B")["x"].specific_agreement_ci == again.per_label("A", "B")["x"].specific_agreement_ci
    assert ag.against("A")["B"].score_ci == again.against("A")["B"].score_ci
    assert ag.mean_interval().score_ci == m.score_ci                             # the interval the methods text gives
    assert f"(95% CI {m.score_ci[0]:.3f} to {m.score_ci[1]:.3f})" in ag.report().methods()
    blocks, blocks_again = (x.against("A", block_size=20)["B"].blocks for x in (ag, again))
    assert [x.score for x in blocks] == [x.score for x in blocks_again][::-1]   # blocks still follow the data


def test_report_outputs():
    ag = am.Agreement({"A": {0: A_ASTE, 1: []}, "B": {0: B_ASTE, 1: []}, "C": {0: A_ASTE}}, am.aste(), bootstrap=50)
    rep = ag.report()
    assert set(rep.pairs) == {("A", "B"), ("A", "C"), ("B", "C")}
    assert "element_f1" in rep.mean and "krippendorff_alpha" in rep.dataset
    text = str(rep)
    assert "A vs B" in text and "headline" in text
    d = rep.to_dict()
    assert d["scheme"] == "aste" and "A vs B" in d["pairs"]
    pd = pytest.importorskip("pandas")
    df = rep.to_frame()
    assert isinstance(df, pd.DataFrame) and len(df) == 3 and "element_f1.aspect" in df.columns


def test_report_tables_and_methods_paragraph():
    ag = am.Agreement({"A": {0: A_ASTE, 1: []}, "B": {0: B_ASTE, 1: []}, "C": {0: A_ASTE}}, am.aste(), bootstrap=50)
    rep = ag.report()
    rows = rep.table()
    assert rows[0] == ["pair", "items", "score", "detection F1", "label agreement", "lenient F1"]
    assert rows[1] == ["A vs B", "2", "0.400 [0.400, 0.400]", "0.800 [0.800, 0.800]", "0.500", "0.400"]
    assert rows[-1] == ["mean over pairs", "", "0.600", "0.867", "0.667", "0.600"]
    assert rep.to_markdown().splitlines()[1] == "| :--- | ---: | ---: | ---: | ---: | ---: |"
    latex = rep.to_latex(label="tab:agreement")
    assert "\\label{tab:agreement}" in latex and "95\\% CI in brackets" in latex and latex.count("\\midrule") == 2
    text = rep.methods()
    assert text.startswith(f"Agreement was computed with agreemint {am.__version__} on 2 items annotated by 3 "
                           f"annotators, 1 of them finished by all.")
    assert "the headline measure is pairwise exact-tuple F1" in text
    assert text.endswith("The mean exact-tuple F1 over the 3 pairs of annotators is 0.600 (95% CI 0.600 to 0.600).")
    names = am.Agreement({"ana_1": dict(enumerate("xyxyxyxy")), "B&C": dict(enumerate("xyxxxyyy"))}, bootstrap=0)
    assert "ana\\_1 vs B\\&C & 8 & 0.500" in names.report().to_latex()
    assert names.report().methods().endswith("The Cohen's kappa between ana_1 and B&C is 0.500.")


def test_report_tables_print_zero_without_a_sign_and_refuse_unknown_measures():
    ag = am.Agreement({"a|b": {1: "pos", 2: "pos", 3: "neu"}, "c": {1: "neg", 2: "neg", 3: "neu"}}, bootstrap=0)
    rep = ag.report()
    assert ag.pair("a|b", "c").gwet_ac1 < 0                                     # zero up to rounding error
    assert rep.table(["gwet_ac1"])[1] == ["a|b vs c", "3", "0.000"]
    assert "a\\textbar{}b vs c" in rep.to_latex()
    with pytest.raises(am.errors.OptionError, match="unknown measure 'kappa'"):
        rep.table(["kappa"])


def test_methods_paragraph_with_braces_in_names():
    ag = am.Agreement({"a{1}": dict(enumerate("xyxyxyxy")), "b{}": dict(enumerate("xyxxxyyy"))}, bootstrap=0)
    assert ag.report().methods().endswith("The Cohen's kappa between a{1} and b{} is 0.500.")


def test_methods_paragraph_names_the_rating():
    data = {"A": {"s1": [("pizza", "great", "7.50#6.25")]}, "B": {"s1": [("pizza", "great", "7.00#6.25")]}}
    text = am.Agreement(data, am.dimaste(), bootstrap=0).report().methods()
    assert ("units identified by aspect and opinion, with the valence-arousal rating compared on units both "
            "annotators marked.") in text


def test_a_field_holding_a_list_is_an_annotation_error():
    rows = [{"item": 1, "annotator": "a", "label": ["x", "y"]}, {"item": 1, "annotator": "b", "label": ["x"]}]
    with pytest.raises(am.errors.AnnotationError, match="not one value; read a list of units with units="):
        am.Agreement(am.read(rows, am.multilabel()), am.multilabel())
    data = am.read(rows, am.multilabel(), units="label")
    assert am.Agreement(data, am.multilabel(), bootstrap=0).score() == pytest.approx(2 / 3)


def test_methods_paragraph_follows_the_resamples_of_the_report():
    ag = am.Agreement({"A": dict(enumerate("xyxyxyxyxx")), "B": dict(enumerate("xyxxxyyyxx"))})
    assert ag.report(bootstrap=200).bootstrap == 200
    assert "(200 resamples" in ag.report(bootstrap=200).methods()
    assert "Intervals" not in ag.report(bootstrap=0).methods()
    with_50 = ag.report(bootstrap=0).methods(bootstrap=50)
    assert "(50 resamples" in with_50 and "(95% CI" in with_50


# ---------------------------------------------------------------------- regression against ACAT
REFERENCE = json.loads((DATA / "acat_reference.json").read_text())
NAMES = {"cohen_kappa": "cohen_kappa", "observed_agreement": "observed_agreement", "macro_f1": "macro_f1",
         "detection_f1": "detection_f1", "exact_match_f1": "exact_f1", "krippendorff_alpha": "krippendorff_alpha",
         "label_kappa_on_matched": "label_kappa_matched", "class_agreement_on_matched": "label_agreement_matched",
         "item_exact_agreement": "item_agreement", "lenient_span_f1": "lenient_f1",
         "implicit_agreement": "implicit_agreement"}


@pytest.mark.parametrize("case", REFERENCE["cases"], ids=lambda c: c["task"])
def test_matches_acat(case):
    """agreemint reproduces the metrics of the ACAT annotation tool it was extracted from."""
    task = case["task"]
    scheme = am.acsa(REFERENCE["categories"]) if task == "acsa" else getattr(am, task)()
    parse = lambda s: am.io.parse_acat(task, s)
    data = {"A": {i: parse(s) for i, s in enumerate(case["a"])}, "B": {i: parse(s) for i, s in enumerate(case["b"])}}
    m = am.Agreement(data, scheme, degenerate="one", bootstrap=1000).pair("A", "B")
    exp = case["expected"]
    for old, new in NAMES.items():
        if old in exp:
            got = m[new]
            if math.isnan(got) and old in ("cohen_kappa", "label_kappa_on_matched"):
                got = 0.0      # ACAT reported an undefined kappa as 0
            assert got == pytest.approx(exp[old], abs=1e-12), old
    if "score_ci_low" in exp:
        # ACAT's headline was kappa on the union of units for every task
        ci = m.score_ci if m.score_metric == "cohen_kappa" else m.cohen_kappa_ci
        assert ci == pytest.approx((exp["score_ci_low"], exp["score_ci_high"]), abs=1e-12)
