import doctest
from pathlib import Path

import pytest

import agreemint as am
from agreemint.schemes import PRESENT, Span, to_span


@pytest.mark.parametrize("value,expected", [
    ("pizza", Span("pizza")),
    ("  NULL ", None),
    ("", None),
    (None, None),
    ((4, 9), Span(None, 4, 9)),
    (("pizza", 4, 9), Span("pizza", 4, 9)),
    ({"term": "burgers", "from": 4, "to": 11}, Span("burgers", 4, 11)),
    ({"text": "x", "start": -1, "end": -1}, Span("x")),
    ({"text": "null", "start": -1, "end": -1}, None),
    (("NULL", 0, 0), None),
    ({"text": "", "start": 3, "end": 3}, None),
    ({"text": "", "start": 3, "end": 8}, Span(None, 3, 8)),        # empty text: the offsets give the span
    ("nan", Span("nan")),                                           # words such as "nan" (the bread) are spans
    (("nan", 10, 13), Span("nan", 10, 13)),
    ({"text": "None", "start": 0, "end": 4}, Span("None", 0, 4)),
])
def test_to_span(value, expected):
    assert to_span(value) == expected


@pytest.mark.parametrize("bad", [(9, 4), {"start": 3}, 5, ("a", "b")])
def test_to_span_rejects(bad):
    with pytest.raises(ValueError):
        to_span(bad)


def test_span_keys_and_overlap():
    s = Span("The  Pizza", 0, 9)
    assert s.key("text") == "the pizza"
    assert s.key("text", case_sensitive=True) == "The Pizza"
    assert s.key("offsets") == (0, 9)
    assert s.overlaps(Span("pizza", 4, 9), "offsets")
    assert not s.overlaps(Span("x", 9, 12), "offsets")
    assert s.overlaps(Span("pizza"), "text")
    with pytest.raises(ValueError):
        Span("pizza").key("offsets")


def test_identity_defaults_and_headline():
    s = am.aste()
    assert s.identity == ("aspect", "opinion") and s.label == "polarity"
    assert s.headline == "exact_f1"                         # open set with a label
    assert am.ate().headline == "detection_f1"              # open set, presence only
    assert am.acd(["food"]).headline == "cohen_kappa"      # closed set: kappa has true negatives
    assert am.acsa(["food"]).headline == "cohen_kappa" and am.acsa().headline == "exact_f1"
    assert am.labels().headline == "cohen_kappa"
    assert am.acsa().attributes == ("implicit",)


def test_each_preset_declares_one_headline_and_a_short_list_of_diagnostics():
    for name, preset in am.PRESETS.items():
        scheme = preset()
        assert scheme.headline == scheme.default_headline in scheme.headline_choices, name
        assert scheme.headline not in scheme.diagnostics and len(scheme.diagnostics) <= 12, name
    for name in ("aste", "tasd", "asqp", "acos"):                       # exact tuple F1, as in their evaluation
        assert am.PRESETS[name]().headline == "exact_f1"
    changed = am.aste(headline="lenient_f1")                           # changed only explicitly
    assert changed.headline == "lenient_f1" and "exact_f1" in changed.diagnostics
    assert changed.with_(case_sensitive=True).headline == "lenient_f1"  # kept by with_
    assert "headline='lenient_f1'" in repr(changed) and "headline" not in repr(am.aste())
    assert am.aste().with_(headline="detection_f1").headline == "detection_f1"
    with pytest.raises(am.errors.OptionError, match="headline must be .cohen_kappa"):
        am.labels(headline="exact_f1")                                 # not a measure of one label per item


def test_another_headline_keeps_the_convention_among_the_diagnostics():
    assert am.labels(headline="krippendorff_alpha").diagnostics[0] == "cohen_kappa"
    assert am.labels(level="interval", headline="cohen_kappa").diagnostics[0] == "krippendorff_alpha"
    assert am.labels(order=[1, 2, 3], headline="cohen_kappa").diagnostics[0] == "weighted_kappa_quadratic"
    assert am.ate(headline="exact_f1").diagnostics[0] == "detection_f1"
    assert am.labels().diagnostics == ("krippendorff_alpha", "gwet_ac1", "observed_agreement")    # by default
    data = {"A": {i: "xyz"[i % 3] for i in range(9)}, "B": {i: "xyz"[i * 2 % 3] for i in range(9)}}
    report = am.Agreement(data, am.labels(headline="krippendorff_alpha"), bootstrap=0).report()
    assert [k for k, _ in report.measures()][:2] == ["krippendorff_alpha", "cohen_kappa"]


def test_scheme_validation():
    with pytest.raises(ValueError):
        am.Scheme(fields=("a", "b"), label="c")
    with pytest.raises(ValueError):
        am.Scheme(fields=("a", "b"), label="b", identity=("a", "b"))
    with pytest.raises(ValueError, match="both identity fields and attributes"):
        am.Scheme(fields=("a", "b", "c"), label="c", identity=("a", "b"), attributes=("b",))
    with pytest.raises(ValueError):
        am.Scheme(fields=("a",), level="ordinal")               # an ordered scale needs a label field
    with pytest.raises(ValueError, match="interval labels must be numbers"):
        am.labels(level="interval", order=["low", "mid", "high"])      # distances need numbers, not names
    assert am.labels(level="ratio", order=["1", "2", "4"]).order == (1, 2, 4)   # read as numbers, like the labels
    with pytest.raises(ValueError):
        am.acsa(categories=[("food", "extra")])


def test_rows_forms():
    s = am.aste()
    rows = s.rows([("pizza", "great", "positive"), {"aspect": "wine", "opinion": "dry", "sentiment": "neg"}])
    assert rows[0] == {"aspect": "pizza", "opinion": "great", "polarity": "positive"}
    assert rows[1]["polarity"] == "neg"                      # "sentiment" alias
    assert am.atsa().rows([("pizza",)]) == [{"aspect": "pizza", "polarity": None}]   # padded
    with pytest.raises(ValueError):
        s.rows([("a", "b", "c", "d")])
    with pytest.raises(ValueError):
        s.rows(["pizza"])                                    # bare value for a multi-field scheme
    # single-field schemes: a dict without the field name is the value itself (a span)
    assert am.ate().rows([{"term": "fries"}]) == [{"aspect": {"term": "fries"}}]
    with pytest.raises(ValueError):
        am.labels().rows(["a", "b"])


def test_units_merge_labels_and_case():
    s = am.acsa()
    rows = [s.normalize(r) for r in s.rows([("Food", "Positive"), ("food", "negative", True)])]
    item = s.units(rows, {})
    unit = item.units[("food",)]
    assert unit.classes == {"positive", "negative"}
    assert unit.cls == "negative|positive"                 # both labels kept, not overwritten
    assert unit.attributes["implicit"] == {False, True}


def test_relation_direction():
    s = am.relations()
    norm = lambda ann: [s.normalize(r) for r in s.rows(ann)]
    text = {"head": "text", "tail": "text"}
    fwd = s.units(norm([("coffee", "drink", "content-container", "cup", "container")]), text)
    rev = s.units(norm([("cup", "container", "content-container", "coffee", "drink")]), text)
    (k1, u1), = fwd.units.items()
    (k2, u2), = rev.units.items()
    assert k1 == k2 == ("coffee", "cup")                    # unordered pair
    assert u1.cls == "content-container:fwd" and u2.cls == "content-container:rev"
    assert u1.attributes == u2.attributes                   # types follow the arguments
    und = am.relations(directed=False).units(norm([("cup", "container", "content-container", "coffee", "drink")]),
                                             {"head": "text", "tail": "text"})
    assert next(iter(und.units.values())).cls == "content-container"
    oth = am.relations(undirected_labels=["other"])
    rows = [oth.normalize(r) for r in oth.rows([("b", None, "other", "a", None)])]
    u = oth.units(rows, {"head": "text", "tail": "text"})
    assert next(iter(u.units.values())).cls == "other"


def test_value_set_fields_pool_the_arguments_only_of_undirected_relations():
    assert am.relations(directed=False).value_set_groups == {"argument": ("head", "tail")}
    assert am.relations().value_set_fields == ("head", "tail")
    events = am.tuples(["trigger", "event", "argument", "role"], label="role", spans=["trigger", "argument"],
                       attributes=["event"])
    assert events.value_set_groups == {"trigger": ("trigger",), "argument": ("argument",)}
    many = am.atsa(aliases={"a1": "polarity", "a2": "polarity", "a3": "polarity"})
    with pytest.raises(am.errors.ReadError, match="which are all other names"):
        many.resolve_keys(["aspect", "a1", "a2", "a3"])


def test_presence_and_unlabeled():
    s = am.ate()
    u = s.units([s.normalize(r) for r in s.rows(["pizza"])], {"aspect": "text"})
    assert next(iter(u.units.values())).cls == PRESENT
    s = am.atsa()
    u = s.units([s.normalize(r) for r in s.rows([("pizza", None)])], {"aspect": "text"})
    assert next(iter(u.units.values())).cls == "<unlabeled>"


def test_with_and_repr_and_presets():
    s = am.acsa().with_(universe=["food", "price"])
    assert s.closed and len(s.universe) == 2
    # a default identity is derived again, so a field moved to the attributes leaves the identity...
    moved = am.aste().with_(attributes=("opinion",))
    assert moved.identity == ("aspect",)
    a, b = [(("pizza", 4, 9), ("great", 14, 19), "positive")], [(("pizza", 4, 9), ("good", 14, 18), "positive")]
    assert am.Agreement({"A": {0: a}, "B": {0: b}}, moved, bootstrap=0).f1() == 1.0
    # ...while an identity given explicitly is kept
    assert am.tuples(["a", "b", "c"], label="c", identity=("a",)).with_(case_sensitive=True).identity == ("a",)
    assert "acsa" in repr(s)
    assert set(am.PRESETS) >= {"aste", "asqp", "acos", "ner", "re", "labels"}
    assert am.acos is am.asqp


def test_categories_set_the_scale_of_gwet_ac1():
    x, y = ["pos", "neg", "neu", "pos"], ["pos", "pos", "neu", "pos"]
    scale = ["VNeg", "neg", "neu", "pos", "vpos"]
    data = {"a": dict(enumerate(x)), "b": dict(enumerate(y))}
    on_scale = am.Agreement(data, am.labels(categories=scale), bootstrap=0)
    assert on_scale.scheme.categories == ("vneg", "neg", "neu", "pos", "vpos")
    # q = 5: pi = (5/8, 1/8, 2/8), pe = sum pi (1 - pi) / 4, po = 3/4
    pe = (5 / 8 * 3 / 8 + 1 / 8 * 7 / 8 + 2 / 8 * 6 / 8) / 4
    assert on_scale.gwet_ac1() == pytest.approx((0.75 - pe) / (1 - pe))
    assert on_scale.cohen() == am.Agreement(data, bootstrap=0).cohen()      # kappa does not depend on q
    assert am.Agreement(data, bootstrap=0).gwet_ac1() == pytest.approx(am.gwet_ac1(x, y))
    # structured: the scale and 'not marked' (pairs (pos, pos), (neu, neg), (none, neg) over 5 categories)
    a = [(("burgers", 4, 11), ("top-notch", 17, 26), "positive"), (("fries", 32, 37), ("ok", 43, 45), "neutral")]
    b = a[:1] + [(("fries", 32, 37), ("ok", 43, 45), "negative"),
                 (("prices", 55, 61), ("steep", 67, 72), "negative")]
    scheme = am.aste(categories=["positive", "negative", "neutral", "conflict"])
    m = am.Agreement({"A": {0: a}, "B": {0: b}}, scheme, bootstrap=0).pair("A", "B")
    pe = (2 * (2 / 6) * (4 / 6) + 2 * (1 / 6) * (5 / 6)) / 4
    assert m.gwet_ac1 == pytest.approx((1 / 3 - pe) / (1 - pe))
    with pytest.raises(ValueError, match="categories need a label field"):
        am.ate(categories=["pizza"])


def test_categories_are_numbers_on_a_numeric_scale():
    assert am.labels(categories=["1", "2"]).categories == ("1", "2")
    assert am.labels(level="interval", categories=["1", "2.5"]).categories == (1, 2.5)
    assert am.labels(order=[1, 2, 3], categories=["1", "2", "3", "4"]).categories == (1, 2, 3, 4)



def _readme_block(heading: str) -> str:
    text = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    section = text[text.index(heading):]
    return section[section.index("```pycon") + len("```pycon"):].split("```", 1)[0]


def test_readme_category_inside_or_outside_the_tasd_identity():
    block = _readme_block("### Category inside the unit (TASD, ASQP)")
    test = doctest.DocTestParser().get_doctest(block, {"am": am}, "README", "README.md", 0)
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
    runner.run(test)
    assert runner.failures == 0 and runner.tries >= 5
    # the two limits: NULL targets share one identity, and one target can carry several categories
    view = am.tasd().with_(attributes=("category",))
    nulls = [("NULL", "SERVICE#GENERAL", "negative"), ("NULL", "AMBIENCE#GENERAL", "negative")]
    units = am.Agreement({"A": {1: nulls}, "B": {1: nulls[:1]}}, view, bootstrap=0).pair("A", "B")
    assert units.units_a == 1 and units.category_agreement == 0.0     # merged into one unit with two categories
