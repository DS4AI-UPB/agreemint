import random
import re

import pytest

import agreemint as am
from agreemint.audit import findings, kappa_band


def _boundary_data(n=40, seed=0):
    """B writes 'the pizza' where A writes 'pizza': spans overlap, boundaries differ."""
    rng = random.Random(seed)
    a, b = {}, {}
    for i in range(n):
        pol = rng.choice(["positive", "negative"])
        a[i] = [(("pizza", 4, 9), pol)]
        b[i] = [(("the pizza", 0, 9), pol)] if rng.random() < 0.6 else [(("pizza", 4, 9), pol)]
    return {"A": a, "B": b}


def test_kappa_band():
    assert kappa_band(-0.1) == "poor"
    assert kappa_band(0.5) == "moderate"
    assert kappa_band(0.95) == "almost perfect"
    assert kappa_band(float("nan")) == "undefined"


def test_findings_flag_boundaries_and_detection():
    ag = am.Agreement(_boundary_data(), am.atsa(), bootstrap=0)
    text = " ".join(t for _, t in findings(ag))
    assert "different boundaries" in text
    assert "which units to mark" in text


def test_alpha_on_open_sets_is_not_graded():
    data = _boundary_data()
    data["C"] = data["A"]
    text = " ".join(t for _, t in findings(am.Agreement(data, am.atsa(), bootstrap=0)))
    assert "rises with the number of annotators" in text and "0.667" not in text
    assert "exact-tuple F1" in text and "Landis" not in text
    closed = {w: {i: "x" if (i + k) % 3 else "y" for i in range(30)} for k, w in enumerate("ABC")}
    text = " ".join(t for _, t in findings(am.Agreement(closed, bootstrap=0)))
    assert "0.667" in text and "Landis" in text


def test_findings_flag_kappa_paradox():
    a = {i: "neg" if i == 0 else "pos" for i in range(40)}
    b = {i: "neg" if i == 1 else "pos" for i in range(40)}
    text = " ".join(t for _, t in findings(am.Agreement({"A": a, "B": b}, bootstrap=0)))
    assert "kappa paradox" in text


def test_findings_flag_weak_annotator_and_drift():
    ref = {i: "x" if i % 2 else "y" for i in range(60)}
    good = dict(ref)
    good2 = {i: v if i % 10 else ("x" if v == "y" else "y") for i, v in ref.items()}
    noisy = {i: (v if i < 20 else ("x" if v == "y" else "y")) for i, v in ref.items()}
    ag = am.Agreement({"ref": ref, "good": good, "good2": good2, "noisy": noisy}, bootstrap=0)
    against = ag.against("ref", block_size=20, threshold=0.6)
    text = " ".join(t for _, t in findings(ag, against=against, threshold=0.6))
    assert "<b>noisy</b> agrees less" in text
    assert "drifts away" in text
    assert "Below the threshold" in text


def test_a_weak_annotator_is_compared_with_the_pairs_of_the_others():
    ref = {i: "x" if i % 2 else "y" for i in range(60)}
    good = dict(ref)
    good2 = {i: v if i % 10 else ("x" if v == "y" else "y") for i, v in ref.items()}
    noisy = {i: (v if i < 20 else ("x" if v == "y" else "y")) for i, v in ref.items()}
    ag = am.Agreement({"ref": ref, "good": good, "good2": good2, "noisy": noisy}, bootstrap=0)
    pairs = ag.report().pairs
    rest = [m["score"] for (a, b), m in pairs.items() if "noisy" not in (a, b)]
    text = " ".join(t for _, t in findings(ag))
    assert len(rest) == 3 and f"vs {sum(rest) / 3:.2f} among the rest" in text


def test_the_weakest_field_says_its_value_is_a_mean_and_its_pairs_a_sum():
    a = [(("pizza", 4, 9), ("great", 14, 19), "positive"), (("fries", 24, 29), ("ok", 34, 36), "neutral")]
    b = [(("pizza", 4, 9), ("great", 14, 19), "positive"), (("fries", 24, 29), ("ok", 34, 36), "negative")]
    data = {"A": {i: a for i in range(5)}, "B": {i: b for i in range(5)}, "C": {i: a for i in range(5)}}
    text = " ".join(t for _, t in findings(am.Agreement(data, am.aste(), bootstrap=0)))
    assert "<b>polarity</b> agrees least" in text
    assert "the mean over 3 pairs of annotators, on 30 matched pairs in all" in text
    two = " ".join(t for _, t in findings(am.Agreement({"A": data["A"], "B": data["B"]}, am.aste(), bootstrap=0)))
    assert "the mean over" not in two and "on 10 matched pairs in all" in two


def test_trends_are_reported_only_beyond_chance():
    # With intervals, an annotator whose error rate does not change is rarely reported as improving or drifting...
    def round_of(seed, drift):
        rng = random.Random(seed)
        ref = {i: rng.choice("xyz") for i in range(120)}
        other = {i: v if rng.random() > 0.2 + drift * i / 120 else rng.choice([c for c in "xyz" if c != v])
                 for i, v in ref.items()}
        ag = am.Agreement({"ref": ref, "eva": other}, bootstrap=300)
        return " ".join(t for _, t in findings(ag, against=ag.against("ref", block_size=20)))
    texts = [round_of(s, 0) for s in range(20)]
    reported = sum(("over time" in text) or ("drifts away" in text) for text in texts)
    assert reported <= 3
    # ...while a real drift is
    assert "eva drifts away from the reference" in round_of(3, 0.8)


def test_audit_html(tmp_path):
    data = _boundary_data()
    data["C"] = {i: v for i, v in data["A"].items() if i % 4}
    ag = am.Agreement(data, am.atsa(), bootstrap=100)
    path = tmp_path / "audit.html"
    written = ag.audit(path, reference="A", block_size=10, threshold=0.6, title="Pilot <round>")
    assert written == path                                # with a path: returns the path, not the page
    html = path.read_text(encoding="utf-8")
    for section in ("Findings", "Annotator pairs", "Where annotators agree", "Label confusion",
                    "Against the reference", "Disagreements to adjudicate", "How these numbers were computed"):
        assert section in html, section
    assert "Pilot &lt;round&gt;" in html                 # titles are escaped
    assert "<title>" in html and "data-theme='light'" in html and "prefers-color-scheme" not in html


def test_audit_single_label_two_annotators():
    ag = am.Agreement({"A": {i: "x" if i % 3 else "y" for i in range(12)},
                       "B": {i: "x" if i % 4 else "y" for i in range(12)}})
    html = ag.audit()
    assert "Label confusion" in html and "Where annotators agree" not in html


def test_audit_page_is_light_unless_dark_is_asked_for():
    ag = am.Agreement(_boundary_data(), am.atsa(), bootstrap=0)
    light, dark = ag.audit(), ag.audit(theme="dark")
    assert "data-theme='light'" in light and "--surface:#ffffff" in light
    assert "data-theme='dark'" in dark and "prefers-color-scheme" not in light + dark
    with pytest.raises(ValueError, match="theme"):
        ag.audit(theme="blue")


def test_audit_charts_have_download_buttons():
    data = _boundary_data()
    data["C"] = data["A"]
    html = am.Agreement(data, am.atsa(), bootstrap=0).audit(reference="A", block_size=10, threshold=0.6)
    charts = html.count('<svg class="chart"')
    assert charts >= 4 and html.count("data-format='png'") == html.count("data-format='svg'") == charts
    assert set(re.findall(r"data-name='([^']+)'", html)) == {"pairwise_score", "elements", "confusion", "blocks_A"}
    assert "toBlob" in html and not re.search(r"(src|href)=[\"']https?:", html)    # no external resources


def test_audit_per_label_table_and_ordinal_headline():
    rng = random.Random(2)
    base = [rng.randint(1, 5) for _ in range(40)]
    data = {name: {i: min(5, max(1, v + rng.randint(-noise, noise))) for i, v in enumerate(base)}
            for name, noise in (("A", 0), ("B", 1), ("C", 2))}
    html = am.Agreement(data, am.labels(order=[1, 2, 3, 4, 5]), bootstrap=100, ci_method="bca").audit()
    assert "Agreement per label" in html and "mean quadratic weighted kappa" in html
    assert "quadratic weighted kappa over annotator pairs" in html
    assert "95% BCa CI" in html and "BCa bootstrap over items" in html


def test_audit_without_shared_items():
    with pytest.warns(UserWarning, match="share an item"):
        ag = am.Agreement({"A": {1: "x", 2: "y"}, "B": {3: "x", 4: "y"}}, bootstrap=50)
    html = ag.audit()
    assert html.startswith("<!doctype html>") and "Agreement per label" not in html


def test_audit_prints_zero_without_a_sign():
    ag = am.Agreement({"a": {1: "pos", 2: "pos", 3: "neu"}, "b": {1: "neg", 2: "neg", 3: "neu"}}, bootstrap=0)
    assert ag.pair("a", "b").gwet_ac1 < 0                                       # zero up to rounding error
    assert "-0.00" not in ag.audit()


def test_plots():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from agreemint import plot
    data = _boundary_data()
    data["C"] = data["A"]
    ag = am.Agreement(data, am.atsa(), bootstrap=0)
    for ax in (plot.pairwise(ag), plot.pairwise(ag, "detection_f1"), plot.confusion(ag),
               plot.confusion(ag, "A", "B", matched=True, normalize=True), plot.elements(ag),
               plot.blocks(ag, "A", 10, threshold=0.6)):
        assert ax.get_title(loc="left")
        plt.close(ax.figure)
    with pytest.raises(ValueError):
        plot.elements(am.Agreement({"A": {0: "x"}, "B": {0: "x"}}))
