"""Reading annotations: every layout and format, the presets, and the ACAT fixture files."""
import json
import warnings
from pathlib import Path

import pytest

import agreemint as am
from agreemint import io

DATA = Path(__file__).parent / "data"
FMT = DATA / "formats"
SENT = {"pos": "positive", "neg": "negative", "neu": "neutral"}
TRIPLET_FIELDS = {"aspect": ("aspect", "aspect_from", "aspect_to"),
                  "opinion": ("opinion", "opinion_from", "opinion_to"),
                  "polarity": "sentiment"}


# ------------------------------------------------------------------------------------- layouts
def test_long_csv_one_row_per_unit():
    data = am.read(FMT / "triplets_long.csv", am.aste(), item="sentence_id", annotator="coder",
                   fields=TRIPLET_FIELDS, recode={"polarity": SENT})
    assert set(data) == {"ana", "ion"}
    assert data["ana"]["s2"] == []                                   # empty row: finished, nothing marked
    assert data["ana"]["s1"][0] == {"aspect": {"text": "pizza", "start": 4, "end": 9},
                                    "opinion": {"text": "great", "start": 14, "end": 19}, "polarity": "positive"}
    m = am.Agreement(data, am.aste(), bootstrap=0).pair("ana", "ion")
    assert m.n_items == 2                                            # s3 only by ana
    assert m.detection_f1 == pytest.approx(2 * 2 / 5)
    assert m.label_agreement_matched == pytest.approx(0.5)


def test_long_default_fields_follow_the_scheme():
    rows = [{"annotator": "a", "id": 1, "aspect": "pizza", "aspect_start": 4, "aspect_end": 9, "polarity": "pos"},
            {"annotator": "b", "id": 1, "aspect": "pizza", "aspect_start": 4, "aspect_end": 9, "polarity": "neg"}]
    data = am.read(rows, am.atsa())                                  # columns named like the fields
    assert data["a"][1] == [{"aspect": {"text": "pizza", "start": 4, "end": 9}, "polarity": "pos"}]
    ag = am.Agreement(data, am.atsa(), bootstrap=0)
    assert ag.span_modes == {"aspect": "offsets"} and ag.f1() == 1.0


def test_wide_labels_with_missing_cell():
    data = am.read(FMT / "labels_wide.csv", am.labels(), item="id", annotator_columns=["ana", "ion", "eva"])
    assert data["ana"] == {"1": "pos", "2": "neg", "3": "neu", "4": "neg"}
    assert "4" not in data["eva"]                                    # empty cell: not annotated
    ag = am.Agreement(data, bootstrap=0)
    assert ag.observed("ana", "ion") == pytest.approx(3 / 4)
    assert ag.pair("ana", "eva").n_items == 3


def test_wide_numeric_ratings_tsv():
    sk = pytest.importorskip("sklearn.metrics")
    scheme = am.labels(order=[1, 2, 3, 4, 5])
    ag = am.Agreement.read(FMT / "ratings_wide.tsv", scheme, item="item", annotator_columns={"A": "ana", "B": "ion"},
                           bootstrap=0)
    assert ag.weighted_kappa() == pytest.approx(
        sk.cohen_kappa_score([5, 2, 4, 1], [4, 2, 5, 2], labels=[1, 2, 3, 4, 5], weights="quadratic"))


def test_wide_multilabel_cells_with_separator():
    cats = ["food", "service", "price", "ambience"]
    data = am.read(FMT / "categories_wide.csv", am.multilabel(cats), item="id", annotator_columns=["ana", "ion"],
                   sep=";")
    assert data["ana"]["r1"] == ["food", "service"] and data["ion"]["r3"] == []
    m = am.Agreement(data, am.multilabel(cats), bootstrap=0).pair("ana", "ion")
    assert m.detection_f1 == pytest.approx(2 * 2 / 6)
    assert m.n_items == 3


def test_nested_json_units_with_null_target():
    data = am.read(FMT / "opinions_nested.json", am.atsa(), item="id", units="opinions",
                   fields={"aspect": "target", "polarity": "sentiment"})
    assert data["ion"][2] == [{"aspect": "NULL", "polarity": "neutral"}]
    m = am.Agreement(data, am.atsa(), bootstrap=0).pair("ana", "ion")
    assert m.detection_f1 == pytest.approx(2 / 3)                     # pizza == Pizza; the NULL one is extra


def test_cells_holding_json_or_compact_strings():
    rows = [{"who": "a", "id": 1, "ann": '[["pizza", "great", "positive"]]'},
            {"who": "b", "id": 1, "ann": '[["pizza", "great", "negative"]]'}]
    data = am.read(rows, am.aste(), annotator="who", units="ann")
    assert data["a"][1] == [["pizza", "great", "positive"]]
    rows = [{"who": "a", "id": 1, "ann": "pizza[4,9]:positive"}]
    assert am.read(rows, am.atsa(), annotator="who", units="ann", parse="atsa")["a"][1] == [(("pizza", 4, 9), "positive")]
    with pytest.raises(ValueError, match="parse="):
        am.read([{"who": "a", "id": 1, "ann": "pizza great"}], am.aste(), annotator="who", units="ann")


def test_one_file_per_annotator_dict_list_glob():
    by_dict = am.read({"ana": FMT / "doccano_ana.jsonl", "ion": FMT / "doccano_ion.jsonl"}, am.spans(), preset="doccano")
    by_list = am.read([FMT / "doccano_ana.jsonl", FMT / "doccano_ion.jsonl"], am.spans(), preset="doccano")
    by_glob = am.read(str(FMT / "doccano_*.jsonl"), am.spans(), preset="doccano")
    assert set(by_dict) == {"ana", "ion"}
    assert set(by_list) == set(by_glob) == {"doccano_ana", "doccano_ion"}
    assert by_list["doccano_ana"] == by_dict["ana"]
    with pytest.raises(FileNotFoundError):
        am.read(str(FMT / "nothing_*.jsonl"), am.spans())


def test_recode_where_and_text_from_offsets():
    data = am.read(FMT / "triplets_long.csv", am.aste(), item="sentence_id", annotator="coder", fields=TRIPLET_FIELDS,
                   recode={"polarity": str.upper}, where=lambda r: r["coder"] == "ana")
    assert list(data) == ["ana"] and data["ana"]["s1"][0]["polarity"] == "POS"
    rows = [{"annotator": "a", "id": 1, "text": "The pizza", "s": 4, "e": 9, "label": "FOOD"}]
    d = am.read(rows, am.spans(), fields={"entity": (None, "s", "e"), "type": "label"}, text="text")
    assert d["a"][1][0]["entity"] == {"text": "pizza", "start": 4, "end": 9}


def test_dataframe_excel_parquet(tmp_path):
    pd = pytest.importorskip("pandas")
    kw = dict(item="sentence_id", annotator="coder", fields=TRIPLET_FIELDS, recode={"polarity": SENT})
    expected = am.read(FMT / "triplets_long.csv", am.aste(), **kw)
    df = pd.read_csv(FMT / "triplets_long.csv")
    assert am.read(df, am.aste(), **kw) == expected                  # NaN cells and float offsets handled
    try:
        import openpyxl  # noqa: F401
        df.to_excel(tmp_path / "t.xlsx", index=False)
        assert am.read(tmp_path / "t.xlsx", am.aste(), **kw) == expected
    except ImportError:
        pass
    try:
        import pyarrow  # noqa: F401
        df.to_parquet(tmp_path / "t.parquet")
        assert am.read(tmp_path / "t.parquet", am.aste(), **kw) == expected
    except ImportError:
        pass


# ------------------------------------------------------------------------------------- presets
def test_label_studio_spans():
    data = am.read(FMT / "label_studio_ner.json", am.spans(), preset="label_studio")
    assert set(data) == {"7", "9"}                                    # the cancelled annotation is dropped
    assert len(data["7"][101]) == 3                                   # the relation result is not a span
    m = am.Agreement(data, am.spans(), bootstrap=0).pair("7", "9")
    assert m.detection_f1 == pytest.approx(2 * 3 / 8)
    assert m.label_agreement_matched == pytest.approx(2 / 3)


def test_label_studio_choices_and_annotator_dicts():
    data = am.read(FMT / "label_studio_choices.json", am.labels(), preset="label_studio")
    assert data == {"ana@lab.ro": {1: "pos", 2: "neg"}, "ion@lab.ro": {1: "pos", 2: "neu"}}


def test_label_studio_relations():
    data = am.read(FMT / "label_studio_ner.json", am.relations(), preset="label_studio")
    assert data["7"][101] == [{"head": {"text": "Maria Pop", "start": 0, "end": 9}, "head_type": "PER",
                               "relation": None, "tail": {"text": "Contoso", "start": 19, "end": 26},
                               "tail_type": "ORG"}]                   # the relation has no label
    assert data["9"][101] == []


def test_label_studio_relation_direction_and_label():
    def annotation(who, direction):
        pizza = {"id": "a", "type": "labels", "value": {"start": 4, "end": 9, "text": "pizza", "labels": ["FOOD"]}}
        maria = {"id": "b", "type": "labels", "value": {"start": 24, "end": 29, "text": "Maria", "labels": ["PER"]}}
        relation = {"type": "relation", "from_id": "a", "to_id": "b", "direction": direction, "labels": ["served_by"]}
        return {"completed_by": who, "result": [pizza, maria, relation]}
    task = {"id": 1, "data": {"text": "The pizza was served by Maria."},
            "annotations": [annotation("ana", "right"), annotation("ion", "left")]}
    data = am.read([task], am.relations(), preset="label_studio")
    assert data["ana"][1][0]["head"]["text"] == "pizza" and data["ana"][1][0]["relation"] == "served_by"
    assert data["ion"][1][0]["head"]["text"] == "Maria"               # drawn from the second region to the first
    m = am.Agreement(data, am.relations(), bootstrap=0).pair("ana", "ion")
    assert m.detection_f1 == 1.0 and m.label_agreement_matched == 0.0
    assert m.label_agreement_ignoring_direction == 1.0


def test_doccano_offsets_get_text():
    data = am.read({"ana": FMT / "doccano_ana.jsonl", "ion": FMT / "doccano_ion.jsonl"}, am.spans(), preset="doccano")
    assert data["ana"][1][0]["entity"] == {"text": "Maria Pop", "start": 0, "end": 9}
    m = am.Agreement(data, am.spans(), bootstrap=0).pair("ana", "ion")
    assert m.detection_f1 == pytest.approx(2 * 1 / 6)
    assert m.lenient_f1 == pytest.approx(2 * 2 / 6)                    # "Maria" overlaps "Maria Pop"


def test_doccano_entities_and_relations(tmp_path):
    record = {"id": 1, "text": "The pizza was served by Maria.",
              "entities": [{"id": 10, "label": "FOOD", "start_offset": 4, "end_offset": 9},
                           {"id": 11, "label": "PER", "start_offset": 24, "end_offset": 29}],
              "relations": [{"id": 5, "from_id": 10, "to_id": 11, "type": "served_by"}]}
    path = tmp_path / "ana.jsonl"
    path.write_text(json.dumps(record) + "\n" + json.dumps({"id": 2, "text": "Unseen."}) + "\n")
    spans = am.read(path, am.spans(), preset="doccano")
    assert spans["ana"][1] == [{"entity": {"text": "pizza", "start": 4, "end": 9}, "type": "FOOD"},
                               {"entity": {"text": "Maria", "start": 24, "end": 29}, "type": "PER"}]
    relations = am.read(path, am.relations(), preset="doccano")
    assert relations["ana"][1] == [{"head": {"text": "pizza", "start": 4, "end": 9}, "head_type": "FOOD",
                                    "relation": "served_by", "tail": {"text": "Maria", "start": 24, "end": 29},
                                    "tail_type": "PER"}]
    assert 2 not in spans["ana"] and 2 not in relations["ana"]         # no entities or relations: not annotated


def test_prodigy_drops_rejected():
    data = am.read(FMT / "prodigy_ner.jsonl", am.spans(), preset="prodigy")
    assert set(data) == {"ner-ana", "ner-ion"}
    assert "John visited Rome." not in data["ner-ion"]                 # rejected: not annotated
    m = am.Agreement(data, am.spans(), bootstrap=0).pair("ner-ana", "ner-ion")
    assert m.n_items == 1 and m.detection_f1 == pytest.approx(2 / 3)


def test_semeval2016_xml():
    src = {"ana": FMT / "semeval16_ana.xml", "ion": FMT / "semeval16_ion.xml"}
    ag = am.Agreement.read(src, am.tasd(), preset="semeval2016", bootstrap=0)
    assert ag.items == ["r1:0", "r1:1", "r1:2"]
    units = ag._units["ana"]["r1:1"].units
    assert (None, "restaurant#prices") in units                       # NULL target: implicit aspect
    assert ag._units["ana"]["r1:2"].units == {}                       # no opinions: finished, empty
    m = ag.pair("ana", "ion")
    assert m.detection_f1 == 1.0 and m.label_agreement_matched == pytest.approx(2 / 3)
    acsa = am.Agreement.read(src, am.acsa(), preset="semeval2016", bootstrap=0)
    assert acsa.f1() == 1.0 and acsa.pair("ana", "ion").label_agreement_matched == pytest.approx(2 / 3)


def test_semeval2014_xml():
    terms = am.read(FMT / "semeval14.xml", am.atsa(), preset="semeval2014")
    assert list(terms) == ["semeval14"]                               # one file: the annotator is its name
    assert terms["semeval14"]["813"][0] == {"aspect": {"text": "appetizers", "start": 8, "end": 18},
                                            "polarity": "positive"}
    cats = am.read(FMT / "semeval14.xml", am.acsa(), preset="semeval2014")
    assert cats["semeval14"]["814"] == [{"category": "service", "polarity": "negative"}]


def test_conll_files():
    data = am.read({"ana": FMT / "ner_ana.conll", "ion": FMT / "ner_ion.conll"}, am.spans())
    assert data["ana"]["d1"] == [(("Maria Pop", 0, 9), "PER"), (("Contoso", 19, 26), "ORG")]
    m = am.Agreement(data, am.spans(), bootstrap=0).pair("ana", "ion")
    assert m.detection_f1 == pytest.approx(2 * 3 / 9)


def test_conll_files_with_untyped_tags(tmp_path):
    (tmp_path / "ana.conll").write_text("The O\npizza B\ncrust I\nwas O\ngreat O\n\n")
    (tmp_path / "ion.conll").write_text("The O\npizza B-ASP\ncrust I-ASP\nwas O\ngreat O\n\n")
    data = am.read({"ana": tmp_path / "ana.conll", "ion": tmp_path / "ion.conll"}, am.ate())
    assert data["ana"]["The pizza crust was great"] == [("pizza crust", 4, 15)]
    assert am.Agreement(data, am.ate(), bootstrap=0).f1() == 1.0       # typed or not, the same aspect


def test_brat_directories():
    src = {"ana": FMT / "brat_ana", "ion": FMT / "brat_ion"}
    ents = am.Agreement.read(src, am.spans(), bootstrap=0)
    assert ents.f1() == 1.0 and ents.items == ["doc1", "doc2"]
    assert ents._rows["ana"]["doc2"][1]["entity"].end == 20            # discontinuous: outer bounds
    rels = am.Agreement.read(src, am.relations(), bootstrap=0).pair("ana", "ion")
    assert rels.detection_f1 == 1.0 and rels.label_agreement_matched == 0.0


def test_discontinuous_brat_entities_warn():
    with pytest.warns(UserWarning, match="discontinuous"):
        am.read({"ana": FMT / "brat_ana"}, am.spans())


def test_acat_preset_and_bio_in_json():
    data = am.read({"A": DATA / "03_atsa_basic.csv"}, am.atsa(), preset="acat")
    assert data["A"]["The pizza was great but the service was slow."] == [(("pizza", 4, 9), "positive")]
    bio = am.read({"A": DATA / "07_ner_bio.json"}, am.spans(), item=lambda r: " ".join(r["tokens"]),
                  tags=("tokens", "ner_tags"))
    assert bio["A"]["John visited Rome ."] == [(("John", 0, 4), "PER"), (("Rome", 13, 17), "LOC")]


# -------------------------------------------------------------------------------------- errors
def test_helpful_errors():
    with pytest.raises(ValueError, match="sentence_id"):               # lists the available columns
        am.read(FMT / "triplets_long.csv", am.aste(), item="sid", annotator="coder", fields=TRIPLET_FIELDS)
    with pytest.raises(ValueError, match="annotator 'who' not found"):
        am.read(FMT / "triplets_long.csv", am.aste(), item="sentence_id", annotator="who", fields=TRIPLET_FIELDS)
    with pytest.raises(ValueError, match="not in the scheme"):
        am.read(FMT / "triplets_long.csv", am.aste(), item="sentence_id", annotator="coder", fields={"target": "aspect"})
    with pytest.raises(ValueError, match="who annotated"):
        am.read([{"id": 1, "label": "x"}], am.labels())
    with pytest.raises(ValueError, match="columns"):
        am.read(FMT / "labels_wide.csv", am.labels(), item="id", annotator_columns=["ana", "zed"])
    with pytest.raises(ValueError, match="unknown preset"):
        am.read(FMT / "labels_wide.csv", preset="brat2")
    with pytest.raises(ValueError, match="13_malformed.json"):
        am.read(DATA / "13_malformed.json")
    with pytest.raises(ValueError, match="several labels"):
        am.read([{"id": 1, "who": "a", "u": ["x", "y"]}], am.labels(), annotator="who", units="u")
    with pytest.raises(ValueError, match="twice"):
        am.read([{"id": 1, "annotator": "a", "label": "x"}, {"id": 1, "annotator": "a", "label": "y"}], am.labels())


def test_peek_shows_paths():
    ls = io.peek(FMT / "label_studio_ner.json")
    assert "annotations.0.result.0.value.start = 0" in ls and "2 records" in ls
    xml = io.peek(FMT / "semeval16_ana.xml", record=".//sentence")
    assert "@id = 'r1:0'" in xml and "Opinions/Opinion" in xml
    assert "coder = 'ana'" in io.peek(FMT / "triplets_long.csv")


def test_reading_nothing_is_an_error(tmp_path):
    path = tmp_path / "ana.jsonl"
    path.write_text(json.dumps({"id": 1, "text": "No labels here."}) + "\n")
    with pytest.raises(ValueError, match="no annotations found"):
        am.read(path, am.spans(), preset="doccano")


def test_offsets_must_be_whole_numbers():
    rows = [{"annotator": "a", "id": 1, "entity": "pizza", "entity_start": 4.0, "entity_end": 9.0, "type": "FOOD"}]
    assert am.read(rows, am.spans())["a"][1][0]["entity"] == {"text": "pizza", "start": 4, "end": 9}
    rows[0]["entity_start"] = 4.7
    with pytest.raises(ValueError, match="whole number"):
        am.read(rows, am.spans())


def test_span_text_that_contradicts_its_offsets_warns():
    rows = [{"annotator": who, "id": 1, "text": "The pizza was great", "entity": word, "entity_start": 4,
             "entity_end": 9, "type": "FOOD"} for who, word in (("a", "Pizza "), ("b", "pasta"))]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        am.read(rows[:1], am.spans(), text="text")                      # case and spaces aside, the same text
    with pytest.warns(UserWarning, match="differs from the item text"):
        am.read(rows, am.spans(), text="text")


def test_an_item_annotated_twice_by_one_annotator_warns():
    span = {"type": "labels", "value": {"start": 4, "end": 9, "text": "pizza", "labels": ["FOOD"]}}
    wider = {"type": "labels", "value": {"start": 0, "end": 9, "text": "The pizza", "labels": ["FOOD"]}}
    task = {"id": 1, "data": {"text": "The pizza was great."},
            "annotations": [{"completed_by": 1, "result": [span]}, {"completed_by": 1, "result": [wider]}]}
    with pytest.warns(UserWarning, match="merged"):
        data = am.read([task], am.spans(), preset="label_studio")
    assert len(data["1"][1]) == 2


# ------------------------------------------------------------------------ formats and helpers
def test_parse_acat_strings():
    assert io.parse_acat("acsa", "food:positive:0;price:negative:1;service:neutral") == [
        ("food", "positive", False), ("price", "negative", True), ("service", "neutral", None)]
    assert io.parse_acat("atsa", "burgers[4,11]:positive;fries[32,37]:neutral") == [
        (("burgers", 4, 11), "positive"), (("fries", 32, 37), "neutral")]
    assert io.parse_acat("aste", "burgers[4,11]:top-notch[17,26]:positive") == [
        (("burgers", 4, 11), ("top-notch", 17, 26), "positive")]
    assert io.parse_acat("clause", "the pizza was great {food:positive} || but slow {service:negative:1}") == [
        ("food", "positive", None), ("service", "negative", True)]
    assert io.parse_acat("acsa", "") == [] and io.parse_acat("atsa", None) == []
    with pytest.raises(ValueError):
        io.parse_acat("aste", "pizza[4,9]:positive")
    with pytest.raises(ValueError):
        io.parse_acat("ner", "x")


@pytest.mark.parametrize("tags,expected", [
    (["B-PER", "I-PER", "O"], [(("a b", 0, 3), "PER")]),
    (["I-PER", "I-PER", "O"], [(("a b", 0, 3), "PER")]),                      # IOB1
    (["B-PER", "I-ORG", "O"], [(("a", 0, 1), "PER"), (("b", 2, 3), "ORG")]),  # type change starts a span
    (["S-LOC", "B-ORG", "E-ORG"], [(("a", 0, 1), "LOC"), (("b c", 2, 5), "ORG")]),
    (["U-LOC", "O", "O"], [(("a", 0, 1), "LOC")]),
])
def test_bio_variants(tags, expected):
    assert io.bio_to_spans(["a", "b", "c"], tags) == expected


def test_bio_token_offsets_and_length_check():
    assert io.bio_to_spans(["a", "b"], ["B-X", "I-X"], char_offsets=False) == [(("a b", 0, 2), "X")]
    with pytest.raises(ValueError):
        io.bio_to_spans(["a"], ["O", "O"])


def test_untyped_bio_tags():
    assert io.bio_to_spans(["the", "pizza", "crust", "was", "great"], ["O", "B", "I", "O", "O"]) == [
        (("pizza crust", 4, 15), None)]
    assert io.bio_to_spans(["pizza", "is", "good"], ["S", "O", "O"]) == [(("pizza", 0, 5), None)]


def test_read_records_formats(tmp_path):
    assert io.read_records(DATA / "22_json_lines_content.json") == [{"text": "a pizza"}, {"text": "b pizza"}]
    p = tmp_path / "one.json"
    p.write_text(json.dumps({"data": {"rows": [{"text": "x"}]}}))
    assert io.read_records(p, record="data.rows") == [{"text": "x"}]
    p.write_text(json.dumps({"a": 1}))
    assert io.read_records(p) == [{"a": 1}]
    t = tmp_path / "x.txt"
    t.write_text("text;label\nhi;pos\n")
    assert io.read_records(t) == [{"text": "hi", "label": "pos"}]   # delimiter sniffed
    assert io.read_labels(DATA / "15_labels.txt") == ["food", "service", "price", "ambience"]


# ------------------------------------------------------------------- the ACAT end-to-end files
def _one(path, scheme, **kw):
    return am.read({"A": path}, scheme, **kw)["A"]


def test_acat_acsa_csv():
    ann = _one(DATA / "01_acsa_basic.csv", am.acsa(), item="text", units="aspects", parse="acsa")
    assert len(ann) == 5 and ann["Friendly staff and a cozy terrace."] == []
    first = next(iter(ann.values()))
    assert first == [("food", "positive", False), ("price", "negative", True)]
    cats = io.read_labels(DATA / "15_labels.txt")
    other = {k: [(c, "negative" if c == "food" else p, i) for c, p, i in v] for k, v in ann.items()}
    m = am.Agreement({"A": ann, "B": other}, am.acsa(cats), bootstrap=0).pair("A", "B")
    assert m.detection_f1 == 1.0 and m.label_agreement_matched == pytest.approx(4 / 6)


def test_acat_json_files():
    quads = _one(DATA / "06_asqp_quads.json", am.asqp(), item="text", units="quads")
    changed = {k: [[q[0], q[1], "neutral", q[3]] for q in v] for k, v in quads.items()}
    m = am.Agreement({"A": quads, "B": changed}, am.asqp(), bootstrap=0).pair("A", "B")
    assert m.detection_f1 == 1.0 and m.element_f1["polarity"] == 0.0
    ate = _one(DATA / "05_ate_terms.json", am.ate(), item="text", units="aspects")
    assert am.Agreement({"A": ate, "B": ate}, am.ate(), bootstrap=0).span_modes == {"aspect": "text"}
    rels = _one(DATA / "08_re_relations.json", am.relations(), item="text", units="relations")
    assert am.Agreement({"A": rels, "B": rels}, am.relations(), bootstrap=0).pair("A", "B").head_type_agreement == 1.0
    for f, key, scheme in (("18_aope_pairs.json", "pairs", am.aope()), ("19_tasd_triplets.json", "tasd", am.tasd()),
                           ("20_acd_categories.json", "acd", am.acd()), ("21_ote_opinions.json", "opinions", am.ote())):
        ann = _one(DATA / f, scheme, item="text", units=key)
        assert am.Agreement({"A": ann, "B": ann}, scheme, bootstrap=0).f1() == 1.0, f
