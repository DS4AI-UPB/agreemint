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


def test_nan_cells_are_empty_like_blank_ones(tmp_path):
    path = tmp_path / "ratings.csv"
    path.write_text("id,ana,ion\n1,3,3\n2,4,4\n3,5,5\n4,2,2\n5,nan,nan\n6,NaN,4\n7, nan ,2\n")
    scheme = am.labels(level="interval")
    data = am.read(path, scheme, item="id", annotator_columns=["ana", "ion"])
    assert list(data["ana"]) == ["1", "2", "3", "4"] and "5" not in data["ion"]   # as pandas reads them
    m = am.Agreement(data, scheme, bootstrap=0).pair("ana", "ion")
    assert m.n_items == 4 and m.cohen_kappa == 1.0 and m.krippendorff_alpha == 1.0
    names = [{"annotator": "a", "id": 1, "entity": "Nan", "type": "PER"}]          # a name, not a missing value
    assert am.read(names, am.spans())["a"][1] == [{"entity": "Nan", "type": "PER"}]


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


def test_nested_units_resolve_field_names_as_long_rows_do():
    records = [{"id": 1, "annotator": "a", "units": [{"aspect": "pizza", "sentiment": "pos"}]},
               {"id": 1, "annotator": "b", "units": [{"aspect": "pizza", "polarity": "neg", "sentiment": "pos"}]}]
    data = io.read(records, am.atsa(), units="units")
    assert data.layout == "nested" and data.fields == {"aspect": "aspect", "polarity": ["sentiment", "polarity"]}
    assert data.notes == ["polarity: read from 'polarity'; the alias 'sentiment' is ignored"]       # b's unit
    ag = am.Agreement(data, am.atsa(), bootstrap=0)
    assert ag.pair("a", "b").label_agreement_matched == 0.0              # b's own polarity wins over its alias
    two = [{"id": 1, "annotator": "a", "units": [{"target": "pizza", "aspect_term": "pizza", "polarity": "pos"}]}]
    with pytest.raises(am.errors.ReadError, match="'aspect_term' and 'target'"):
        io.read(two, am.atsa(), units="units")


def test_records_that_leave_out_empty_fields_are_read_field_by_field():
    # JSON records name only the fields they fill in: each set of keys is looked up on its own, so a field missing
    # from the first record is still read from the others, under its own name or an alias.
    records = [{"id": 1, "annotator": "ana", "aspect": "food", "polarity": "pos"},
               {"id": 1, "annotator": "ion", "aspect": "food", "opinion": "great", "sentiment": "pos"},
               {"id": 2, "annotator": "ana", "aspect": "wine", "opinion": "cold", "polarity": "neg"}]
    data = io.read(records, am.aste())
    assert data["ion"][1] == [{"aspect": "food", "opinion": "great", "polarity": "pos"}]
    assert data["ana"][2] == [{"aspect": "wine", "opinion": "cold", "polarity": "neg"}]
    assert data.fields["polarity"] == ["polarity", "sentiment"]               # every name the field was read from
    assert "polarity <- 'polarity' or 'sentiment'" in str(data.summary)
    nested = [{"id": 1, "annotator": "ana", "units": [{"aspect": "food", "stance": "pos"},
                                                     {"aspect": "wine", "opinion": "cold", "stance": "neg"}]}]
    units = io.read(nested, am.aste(), units="units", fields={"polarity": "stance"})["ana"][1]
    assert units == [{"aspect": "food", "polarity": "pos"}, {"aspect": "wine", "opinion": "cold", "polarity": "neg"}]


def test_read_summary_says_what_was_read_and_how_units_are_compared(tmp_path):
    path = tmp_path / "long.csv"
    path.write_text("id,annotator,text,aspect,sentiment\n"
                    "1,ana,The pizza was great,pizza,pos\n1,ana,The pizza was great,crust,neg\n"
                    "1,ion,The pizza was great,the pizza,pos\n2,ana,Nice wine,wine,pos\n2,ion,Nice wine,,\n")
    data = io.read(str(path), am.atsa(), item="id", text="text")
    summary = data.summary
    assert summary.annotators == ["ana", "ion"] and summary.items == 2
    assert summary.units == {"mean": 1.0, "min": 0, "max": 2}                 # 2 + 1 units by ana, 1 + 0 by ion
    assert summary.layout == "long" and summary.fields == {"aspect": "aspect", "polarity": "sentiment"}
    assert "units per item: mean 1.00, min 0, max 2" in str(summary)
    ag = am.Agreement(data, am.atsa(), bootstrap=0)
    assert ag.texts == {"1": "The pizza was great", "2": "Nice wine"}
    # "pizza" and "wine" occur once in their text; "crust" not at all, and "the pizza" only with a capital
    assert ag.summary.comparison == {"match": "exact; lenient F1: containment", "offsets": "no",
                                     "norm": "whitespace+case", "anchored": (2, 4)}
    assert "compared: match exact; lenient F1: containment, offsets no, normalizer whitespace+case, 2 of 4 units " \
           "anchored in the item text" in str(ag.summary)
    assert ag.summary.to_dict()["comparison"]["anchored"] == {"units": 2, "of": 4}
    assert ag.report().to_dict()["read"]["layout"] == "long"
    spans = io.read(FMT / "triplets_long.csv", am.aste(), item="sentence_id", annotator="coder",
                    fields={"aspect": ["aspect", "aspect_from", "aspect_to"], "polarity": "sentiment"})
    assert spans.fields["aspect"] == ("aspect", "aspect_from", "aspect_to")     # a span as a list is one span


def test_cells_holding_json_or_compact_strings():
    rows = [{"who": "a", "id": 1, "ann": '[["pizza", "great", "positive"]]'},
            {"who": "b", "id": 1, "ann": '[["pizza", "great", "negative"]]'}]
    data = am.read(rows, am.aste(), annotator="who", units="ann")
    assert data["a"][1] == [["pizza", "great", "positive"]]
    rows = [{"who": "a", "id": 1, "ann": "pizza[4,9]:positive"}]
    read = am.read(rows, am.atsa(), annotator="who", units="ann", parse="atsa")
    assert read["a"][1] == [(("pizza", 4, 9), "positive")]
    with pytest.raises(ValueError, match="parse="):
        am.read([{"who": "a", "id": 1, "ann": "pizza great"}], am.aste(), annotator="who", units="ann")


def test_one_file_per_annotator_dict_list_glob():
    files = {"ana": FMT / "doccano_ana.jsonl", "ion": FMT / "doccano_ion.jsonl"}
    by_dict = am.read(files, am.spans(), preset="doccano")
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
    assert m.relation_agreement == 1.0 and m.direction_agreement == 0.0


def test_label_studio_bidirectional_relations_match_however_they_were_drawn():
    pizza = {"id": "a", "type": "labels", "value": {"start": 4, "end": 9, "text": "pizza", "labels": ["FOOD"]}}
    wine = {"id": "b", "type": "labels", "value": {"start": 18, "end": 22, "text": "wine", "labels": ["DRINK"]}}

    def annotation(who, source, target):
        relation = {"type": "relation", "from_id": source, "to_id": target, "direction": "bi", "labels": ["pairs"]}
        return {"completed_by": who, "result": [pizza, wine, relation]}
    task = {"id": 1, "data": {"text": "The pizza and the wine."},
            "annotations": [annotation("ana", "a", "b"), annotation("ion", "b", "a")]}
    data = am.read([task], am.relations(), preset="label_studio")
    assert data["ion"][1][0]["head"]["text"] == "pizza"                # both ways: the regions in text order
    m = am.Agreement(data, am.relations(), bootstrap=0).pair("ana", "ion")
    assert m.exact_f1 == m.label_agreement_matched == 1.0


def test_label_studio_per_region_choices_are_not_regions():
    maria = {"id": "r1", "type": "labels", "value": {"start": 0, "end": 5, "text": "Maria", "labels": ["PER"]}}
    acme = {"id": "r2", "type": "labels", "value": {"start": 15, "end": 19, "text": "Acme", "labels": ["ORG"]}}
    sure = {"id": "r1", "type": "choices", "value": {"start": 0, "end": 5, "text": "Maria", "choices": ["sure"]}}
    works = {"type": "relation", "from_id": "r1", "to_id": "r2", "direction": "right", "labels": ["works_for"]}
    whole = {"type": "choices", "value": {"choices": ["pos"]}}
    for result in ([maria, acme, sure, works, whole], [sure, whole, maria, acme, works]):   # after or before its region
        task = {"id": 1, "data": {"text": "Maria works at Acme."},
                "annotations": [{"completed_by": 1, "result": result}]}
        spans = am.read([task], am.spans(), preset="label_studio")["1"][1]
        assert [(u["entity"]["text"], u["type"]) for u in spans] == [("Maria", "PER"), ("Acme", "ORG")]
        relation, = am.read([task], am.relations(), preset="label_studio")["1"][1]
        assert (relation["head_type"], relation["relation"], relation["tail_type"]) == ("PER", "works_for", "ORG")
        assert am.read([task], am.labels(), preset="label_studio") == {"1": {1: "pos"}}   # the choice about the text


def test_label_studio_multilabel_reads_every_choice_about_the_text():
    sport, politics = ({"type": "choices", "value": {"choices": [c]}} for c in ("sport", "politics"))
    note = {"type": "textarea", "value": {"text": ["unsure"]}}
    on_region = {"id": "r1", "type": "choices", "value": {"start": 0, "end": 4, "text": "Rain", "choices": ["weather"]}}
    task = {"id": 1, "data": {"text": "Rain stops the match."}, "annotations": [
        {"completed_by": 1, "result": [note, sport]},                    # a comment before the choices
        {"completed_by": 2, "result": [sport, politics, on_region]},     # two choice controls, one choice on a region
        {"completed_by": 3, "result": []}]}                              # submitted with nothing chosen
    data = am.read([task], am.multilabel(["sport", "politics", "weather"]), preset="label_studio")
    assert data == {"1": {1: ["sport"]}, "2": {1: ["sport", "politics"]}, "3": {1: []}}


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


def test_prodigy_files_one_per_annotator_keep_their_names(tmp_path):
    record = {"text": "Maria Pop works at Contoso.", "answer": "accept",
              "spans": [{"start": 0, "end": 9, "label": "PER"}]}
    files = {name: tmp_path / f"{name}.jsonl" for name in ("ana", "ion")}
    for path in files.values():
        path.write_text(json.dumps({**record, "_annotator_id": "ner-default"}) + "\n")   # the same session id
    assert set(am.read(files, am.spans(), preset="prodigy")) == {"ana", "ion"}
    files["ion"].write_text(json.dumps(record) + "\n")                                 # no session id at all
    assert set(am.read(files, am.spans(), preset="prodigy")) == {"ana", "ion"}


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


def test_semeval2014_preset_reads_files_without_sentence_ids(tmp_path):
    path = tmp_path / "ana.xml"                                        # as in MAMS
    path.write_text("<sentences><sentence><text>The decor is bad but the food is good.</text><aspectTerms>"
                    "<aspectTerm from='4' polarity='negative' term='decor' to='9'/>"
                    "<aspectTerm from='25' polarity='positive' term='food' to='29'/></aspectTerms></sentence>"
                    "</sentences>")
    data = am.read(path, am.atsa(), preset="semeval2014")
    assert data["ana"]["The decor is bad but the food is good."][1] == {
        "aspect": {"text": "food", "start": 25, "end": 29}, "polarity": "positive"}


def test_sentence_tuple_files(tmp_path):
    aste = tmp_path / "aste.txt"
    aste.write_text("The food is great .####[([1], [3], 'POS')]\n"
                    "But the staff was so rude .####[([2], [4, 5], 'NEG')]\n")
    data = am.read({"ana": aste}, am.aste())
    assert data["ana"]["But the staff was so rude ."] == [(("staff", 8, 13), ("so rude", 18, 25), "negative")]
    asqp = tmp_path / "asqp.txt"
    asqp.write_text("the food is great####[['food', 'food quality', 'positive', 'great']]\n"
                    "nice place####[['NULL', 'restaurant general', 'positive', 'nice']]\n")
    quads = am.read({"ana": asqp}, am.asqp(), preset="asqp")["ana"]
    assert quads["nice place"] == [("NULL", "restaurant general", "positive", "nice")]
    assert am.Agreement({"A": quads, "B": quads}, am.asqp(), bootstrap=0).f1(kind="exact") == 1.0
    asqp.write_text("broken####[('food'\n")
    with pytest.raises(ValueError, match="line 1"):
        am.read({"ana": asqp}, am.asqp())


def test_sentence_tuple_lines_that_cannot_be_read(tmp_path):
    path = tmp_path / "aste.txt"
    for line, message in (("The food####[([7], [1], 'POS')]", "outside the 2 tokens"),
                          ("The food####[([-1], [1], 'POS')]", "outside the 2 tokens"),
                          ("The food####[([], [1], 'POS')]", "cannot be read")):
        path.write_text(line + "\n")
        with pytest.raises(am.errors.ReadError, match=f"line 1: .*{message}"):
            am.read({"ana": path}, am.aste())


def test_inception_tsv_files(tmp_path):
    lines = ["#FORMAT=WebAnno TSV 3.3",
             "#T_SP=de.tudarmstadt.ukp.dkpro.core.api.ner.type.NamedEntity|identifier|value",
             "#T_SP=webanno.custom.Aspect|polarity", "", "",
             "#Text=Maria Pop works at Contoso .",
             "1-1\t0-5\tMaria\t*[1]\tPER[1]\t_", "1-2\t6-9\tPop\t*[1]\tPER[1]\t_", "1-3\t10-15\tworks\t_\t_\t_",
             "1-4\t16-18\tat\t_\t_\t_", "1-5\t19-26\tContoso\t*\tORG\tpositive", "1-6\t27-28\t.\t_\t_\t_", "",
             "#Text=The pizza crust was great .",
             "2-1\t29-32\tThe\t_\t_\t_", "2-2\t33-38\tpizza\t*[3]|*\tPER[3]|ORG\tnegative[2]",
             "2-3\t39-44\tcrust\t*[3]\tPER[3]\tnegative[2]", "2-4\t45-48\twas\t_\t_\t_", "2-5\t49-54\tgreat\t_\t_\t_"]
    path = tmp_path / "ana.tsv"
    path.write_text("\n".join(lines) + "\n")
    entities = am.read({"ana": path}, am.spans())["ana"]
    assert entities["Maria Pop works at Contoso ."] == [(("Maria Pop", 0, 9), "PER"), (("Contoso", 19, 26), "ORG")]
    assert entities["The pizza crust was great ."] == [(("pizza crust", 33, 44), "PER"), (("pizza", 33, 38), "ORG")]
    aspects = am.read({"ana": path}, am.atsa(), layer="Aspect")["ana"]                # a custom layer
    assert aspects["The pizza crust was great ."] == [(("pizza crust", 33, 44), "negative")]
    with pytest.raises(ValueError, match="NamedEntity, Aspect"):
        am.read({"ana": path}, am.spans(), layer="Event")


def test_dimabsa_preset(tmp_path):
    path = tmp_path / "ana.jsonl"
    path.write_text(json.dumps({"ID": "r1", "Text": "The pizza was great",
                                "Quadruplet": [{"Aspect": "pizza", "Category": "FOOD#QUALITY", "Opinion": "great",
                                                "VA": "7.50#6.25"}]}) + "\n" +
                    json.dumps({"ID": "r2", "Text": "Nothing here", "Quadruplet": []}) + "\n")
    data = am.read(path, am.dimasqp(), preset="dimabsa")
    assert data["ana"]["r1"] == [{"Aspect": "pizza", "Category": "FOOD#QUALITY", "Opinion": "great", "VA": "7.50#6.25"}]
    assert data["ana"]["r2"] == []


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


def test_conll_columns_are_numbers():
    assert am.read(FMT / "ner_ana.conll", am.spans(), tags=(0, -1)) == am.read(FMT / "ner_ana.conll", am.spans())
    with pytest.raises(am.errors.ReadError, match="the columns of a CoNLL file are numbers"):
        am.read(FMT / "ner_ana.conll", am.spans(), tags=("tokens", "ner_tags"))


def test_brat_directories():
    src = {"ana": FMT / "brat_ana", "ion": FMT / "brat_ion"}
    ents = am.Agreement.read(src, am.spans(), bootstrap=0)
    assert ents.f1() == 1.0 and ents.items == ["doc1", "doc2"]
    assert ents._rows["ana"]["doc2"][1]["entity"].end == 20            # discontinuous: outer bounds
    rels = am.Agreement.read(src, am.relations(), bootstrap=0).pair("ana", "ion")
    assert rels.detection_f1 == 1.0 and rels.label_agreement_matched == 0.0


def test_relation_agreement_given_the_arguments_on_brat_files():
    # ana and ion link pizza-service with different types, pasta-chef in opposite directions, and only ana links
    # pizza-pasta
    ag = am.Agreement.read({"ana": FMT / "brat_relations_ana", "ion": FMT / "brat_relations_ion"}, am.relations(),
                           bootstrap=0)
    m = ag.pair("ana", "ion")
    assert m.argument_pair_f1 == pytest.approx(2 * 2 / (3 + 2))      # 2 pairs both linked, of 3 and 2
    assert m.relation_agreement == 0.5 and m.relation_pairs == 2     # served_by / located_in, made_by / made_by
    assert m.direction_agreement == 0.0 and m.direction_pairs == 1   # made_by, flipped
    assert m.pairs_only_one == 1 and m.exact_f1 == 0.0
    rep = ag.report()
    assert [k for k, _ in rep.measures()][:7] == ["exact_f1", "argument_pair_f1", "relation_agreement",
                                                 "relation_kappa", "relation_pairs", "direction_agreement",
                                                 "pairs_only_one"]
    html = ag.audit()
    listed = html[html.index("Argument pairs linked by one annotator"):html.index("Disagreements to adjudicate")]
    assert "ana vs ion: argument pairs linked by one annotator (1)" in listed
    assert "<td>near</td><td>ana</td>" in listed and "pasta" in listed


def _round_trip(data, scheme, tmp_path):
    """The data written by convert's writer and read back."""
    path = io.write(data, tmp_path / "converted.csv", scheme)
    return io.read(str(path), scheme)


def test_acos_tsv_files(tmp_path):
    files = {"ana": FMT / "acos_ana.tsv", "ion": FMT / "acos_ion.tsv"}
    data = io.read(files, am.acos())
    review, wait = "the pasta was great but the service was slow .", "ca n' t wait to come back ."
    assert data.layout == "acos tsv, one file per annotator" and data.texts[wait] == wait
    assert data["ana"][review] == [(("pasta", 4, 9), "food#quality", "positive", ("great", 14, 19)),
                                   (("the service", 24, 35), "service#general", "negative", ("slow", 40, 44))]
    assert data["ana"][wait] == [(None, "restaurant#general", "positive", None)]       # -1,-1 is NULL
    assert data["ion"][wait] == [(None, "restaurant#general", "positive", ("wait", 8, 12))]
    m = am.Agreement(data, am.acos(), bootstrap=0).pair("ana", "ion")
    assert m.detection_f1 == m.exact_f1 == pytest.approx(2 / 6)                  # only the pasta quadruple
    back = am.Agreement(_round_trip(data, am.acos(), tmp_path), am.acos(), bootstrap=0).pair("ana", "ion")
    assert back.exact_f1 == m.exact_f1 and back.detection_f1 == m.detection_f1
    (tmp_path / "bad.tsv").write_text("the pasta was great .\t1,2 FOOD#QUALITY 2 3,4\nthe wine .\t9,12 X 2 1,2\n")
    with pytest.raises(am.errors.ReadError, match="line 2: a token index is outside the 3 tokens"):
        io.read(str(tmp_path / "bad.tsv"), am.acos())


def test_uima_cas_xmi_files(tmp_path):
    pytest.importorskip("cassis")
    files = {"ana": FMT / "xmi" / "ana" / "review.xmi", "ion": FMT / "xmi" / "ion" / "review.xmi"}
    data = io.read(files, am.atsa())                 # the only span layer used, with its only feature
    first, second = "The pizza was great.", "The service was slow and the wine was cheap."
    assert data.layout == "uima xmi, one file per annotator"
    assert data["ana"] == {first: [(("pizza", 4, 9), "positive")],
                           second: [(("service", 25, 32), "negative"), (("wine", 50, 54), "positive")]}
    assert data["ion"][second] == [(("service", 25, 32), "neutral")]
    assert io.read(files, am.atsa(), layer="Aspect|polarity") == data                 # the layer, chosen explicitly
    assert io.read(files, am.ate(), layer="webanno.custom.Aspect")["ion"][first] == [("pizza", 4, 9)]
    with pytest.raises(am.errors.ReadError, match="layer="):
        io.read(files, am.atsa(), layer="Sentiment")
    m = am.Agreement(data, am.atsa(), bootstrap=0).pair("ana", "ion")
    assert m.detection_f1 == pytest.approx(4 / 5) and m.exact_f1 == pytest.approx(2 / 5)
    back = am.Agreement(_round_trip(data, am.atsa(), tmp_path), am.atsa(), bootstrap=0).pair("ana", "ion")
    assert back.exact_f1 == m.exact_f1
    lone = tmp_path / "lone"
    lone.mkdir()
    (lone / "review.xmi").write_bytes(files["ana"].read_bytes())
    with pytest.raises(am.errors.ReadError, match="TypeSystem.xml"):
        io.read(str(lone / "review.xmi"), am.atsa())


def test_uima_cas_xmi_span_belongs_to_the_sentence_it_starts_in(tmp_path):
    pytest.importorskip("cassis")
    (tmp_path / "TypeSystem.xml").write_bytes((FMT / "xmi" / "ana" / "TypeSystem.xml").read_bytes())
    text = "Good bread. The service was slow. The wine was cheap."
    xmi = (FMT / "xmi" / "ana" / "review.xmi").read_text()
    head, _, rest = xmi.partition('  <type:Sentence')
    body = ('  <type:Sentence xmi:id="2" sofa="1" begin="0" end="11"/>\n'
            '  <type:Sentence xmi:id="3" sofa="1" begin="12" end="33"/>\n'
            '  <type:Sentence xmi:id="7" sofa="1" begin="34" end="53"/>\n'
            '  <custom:Aspect xmi:id="4" sofa="1" begin="5" end="10" polarity="positive"/>\n'
            '  <custom:Aspect xmi:id="5" sofa="1" begin="28" end="42" polarity="negative"/>\n'
            f'  <cas:Sofa xmi:id="1" sofaNum="1" sofaID="_InitialView" sofaString="{text}"/>\n'
            '  <cas:View sofa="1" members="2 3 7 4 5"/>\n</xmi:XMI>\n')
    (tmp_path / "review.xmi").write_text(head + body)
    data = io.read(str(tmp_path / "review.xmi"), am.atsa())
    sentences = data["review"]
    assert sentences["The service was slow."] == [(("slow. The wine", 28, 42), "negative")]   # crosses into the next
    assert sentences["The wine was cheap."] == []


def test_brat_events_and_attributes(tmp_path):
    events = am.tuples(["trigger", "event", "argument", "role", "negation"], label="role",
                       spans=["trigger", "argument"], attributes=["event", "negation"], name="events")
    folders = {"ana": FMT / "brat_events_ana", "ion": FMT / "brat_events_ion"}
    data = io.read(folders, events)
    served, pizza, maria = ("served", 14, 20), ("pizza", 4, 9), ("Maria", 24, 29)
    assert data["ana"]["doc"] == [
        {"trigger": served, "event": "Serve", "negation": True, "argument": pizza, "role": "Theme"},
        {"trigger": served, "event": "Serve", "negation": True, "argument": maria, "role": "Agent"}]
    assert data["ion"]["doc"][1] == {"trigger": served, "event": "Serve", "argument": maria, "role": "Theme"}  # Theme2
    m = am.Agreement(data, events, bootstrap=0).pair("ana", "ion")
    assert m.detection_f1 == 1.0 and m.label_agreement_matched == 0.5            # Agent / Theme on Maria
    assert m.negation_agreement == 0.0 and m.event_agreement == 1.0
    assert m.value_set_f1 == {"trigger": 1.0, "argument": 1.0}          # a field named argument is a field like any
    certainty = am.tuples(["entity", "type", "certainty"], label="type", spans=["entity"], attributes=["certainty"])
    entities = io.read(folders, certainty)                      # attributes on entities; triggers are not entities
    assert entities["ana"]["doc"] == [{"entity": pizza, "type": "Food", "certainty": "High"},
                                      {"entity": maria, "type": "Person"}]
    assert am.Agreement(entities, certainty, bootstrap=0).pair("ana", "ion").certainty_agreement == 0.0
    back = am.Agreement(_round_trip(data, events, tmp_path), events, bootstrap=0).pair("ana", "ion")
    assert back.label_agreement_matched == 0.5 and back.negation_agreement == 0.0


def test_discontinuous_brat_entities_warn():
    with pytest.warns(UserWarning, match="discontinuous"):
        am.read({"ana": FMT / "brat_ana"}, am.spans())


def test_discontinuous_brat_entities_as_fragments(tmp_path):
    folder = tmp_path / "ana"
    folder.mkdir()
    (folder / "d1.ann").write_text("T1\tFood 4 9;18 23\tpizza pasta\nT2\tFood 30 35\tbread\n")
    first = am.read({"ana": folder}, am.spans(), discontinuous="first")["ana"]["d1"]
    split = am.read({"ana": folder}, am.spans(), discontinuous="split")["ana"]["d1"]
    assert first == [(("pizza", 4, 9), "Food"), (("bread", 30, 35), "Food")]
    assert split == [(("pizza", 4, 9), "Food"), (("pasta", 18, 23), "Food"), (("bread", 30, 35), "Food")]
    with pytest.raises(ValueError, match="T1 is discontinuous"):
        am.read({"ana": folder}, am.spans(), discontinuous="error")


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
        am.read(FMT / "triplets_long.csv", am.aste(), item="sentence_id", annotator="coder",
                fields={"target": "aspect"})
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


def test_duplicate_annotations_can_keep_the_first_or_the_last():
    span = {"type": "labels", "value": {"start": 4, "end": 9, "text": "pizza", "labels": ["FOOD"]}}
    wider = {"type": "labels", "value": {"start": 0, "end": 9, "text": "The pizza", "labels": ["FOOD"]}}
    task = {"id": 1, "data": {"text": "The pizza was great."},
            "annotations": [{"completed_by": 1, "result": [span]}, {"completed_by": 1, "result": [wider]}]}
    first = am.read([task], am.spans(), preset="label_studio", duplicates="first")["1"][1]
    last = am.read([task], am.spans(), preset="label_studio", duplicates="last")["1"][1]
    assert [u["entity"]["start"] for u in first] == [4] and [u["entity"]["start"] for u in last] == [0]
    with pytest.raises(ValueError, match="twice"):
        am.read([task], am.spans(), preset="label_studio", duplicates="error")


def test_reading_only_empty_annotations_warns():
    span = {"id": "a", "type": "labels", "value": {"start": 4, "end": 9, "text": "pizza", "labels": ["FOOD"]}}
    task = {"id": 1, "data": {"text": "The pizza was great."}, "annotations": [{"completed_by": 1, "result": [span]}]}
    with pytest.warns(UserWarning, match="no relations were found"):
        data = am.read([task], am.relations(), preset="label_studio")
    assert data == {"1": {1: []}}


def test_a_field_empty_in_every_unit_warns():
    rows = [{"sid": 1, "coder": "ana", "term": "pizza", "sentiment": "pos"},
            {"sid": 1, "coder": "ion", "term": "pizza", "sentiment": "neg"}]
    with pytest.warns(UserWarning, match="field 'polarity' is empty in every unit read"):
        data = am.read(rows, am.atsa(), item="sid", annotator="coder", fields={"aspect": "term", "polarity": "label"})
    assert data["ana"][1] == [{"aspect": "pizza", "polarity": None}]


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


def test_files_read_whole_need_no_layout(tmp_path):
    aste = tmp_path / "ana.txt"
    aste.write_text("The food is great .####[([1], [3], 'POS')]\n")
    inception = tmp_path / "ana.tsv"
    inception.write_text("#FORMAT=WebAnno TSV 3.3\n#T_SP=webanno.custom.Aspect|polarity\n\n\n#Text=Good food\n"
                         "1-1\t0-4\tGood\t_\t\n1-2\t5-9\tfood\tpositive\t\n")
    for path, fmt in ((FMT / "ner_ana.conll", "conll"), (FMT / "brat_ana", "brat"), (aste, "tuples"),
                      (inception, "webanno")):
        assert dict(io.guess_layout(path, am.atsa())) == {"format": fmt}
        assert dict(io.ask_layout(path, am.atsa(), ask=lambda prompt: pytest.fail(prompt))) == {"format": fmt}
        assert io.peek(path) == f"{path}: {fmt} file; read it with am.read(path, scheme)"


def test_guess_layout_keeps_the_item_text_apart_from_span_text():
    rows = [{"id": 1, "text": "Maria works at Contoso", "annotator": a, "start": s, "end": e, "label": t}
            for a, s, e, t in (("ana", 0, 5, "PER"), ("ana", 15, 22, "ORG"), ("ion", 0, 5, "PER"))]
    layout = io.guess_layout(rows, am.spans())
    assert layout["fields"] == {"entity": (None, "start", "end"), "type": "label"} and layout["text"] == "text"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = am.read(rows, am.spans(), layout=layout)
    assert data["ana"][1][1] == {"entity": {"text": "Contoso", "start": 15, "end": 22}, "type": "ORG"}
    rows = [{"id": 1, "sentence": "Maria works at Contoso", "coder": a, "text": w, "start": s, "end": e}
            for a, w, s, e in (("ana", "Maria", 0, 5), ("ana", "Contoso", 15, 22), ("ion", "Maria", 0, 5))]
    layout = io.guess_layout(rows, am.spans(typed=False))
    assert layout["fields"] == {"entity": ("text", "start", "end")} and layout["text"] == "sentence"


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


def test_guess_and_ask_layout():
    rows = [{"sid": 1, "coder": "ana", "term": "pizza", "from": 4, "to": 9, "sentiment": "pos", "note": ""},
            {"sid": 1, "coder": "ion", "term": "pizza", "from": 4, "to": 9, "sentiment": "neg", "note": ""}]
    layout = io.guess_layout(rows, am.atsa())
    assert layout == {"item": "sid", "annotator": "coder", "fields": {"aspect": ("term", "from", "to"),
                                                                      "polarity": "sentiment"}}
    assert "keys not used: note" in repr(layout)
    assert am.read(rows, am.atsa(), **layout)["ion"][1][0]["polarity"] == "neg"
    answers = iter(["", "", "term", "from", "to", "note"])                    # Enter keeps the guess
    asked = io.ask_layout(rows, am.atsa(), ask=lambda prompt: next(answers))
    assert asked["fields"] == {"aspect": ("term", "from", "to"), "polarity": "note"}
    nested = [{"ID": "r1", "Text": "x", "Quadruplet": [{"Aspect": "a", "Category": "c", "Opinion": "o", "VA": "1#1"}]}]
    assert io.guess_layout(nested, am.dimasqp())["units"] == "Quadruplet"


@pytest.mark.parametrize("offset", ["offset", "to"])                          # a start alone, or an end alone
def test_guessed_spans_need_both_offsets(offset):
    rows = [{"sid": 1, "coder": coder, "term": "pizza", offset: 4, "sentiment": sentiment}
            for coder, sentiment in (("ana", "pos"), ("ion", "neg"))]
    layout = io.guess_layout(rows, am.atsa())
    assert layout["fields"] == {"aspect": "term", "polarity": "sentiment"}       # the spans are read by their text
    assert f"keys not used: {offset}" in repr(layout)
    m = am.Agreement(am.read(rows, am.atsa(), layout=layout), am.atsa(), bootstrap=0).pair("ana", "ion")
    assert m.detection_f1 == 1.0 and m.label_agreement_matched == 0.0


def test_asked_layout_keeps_the_item_text():
    rows = [{"sid": 1, "coder": "ana", "sentence": "The pizza was great", "from": 4, "to": 9, "sentiment": "pos"}]
    asked = io.ask_layout(rows, am.atsa(), ask=lambda prompt: "")              # Enter keeps every guess
    assert asked["text"] == "sentence"
    assert am.read(rows, am.atsa(), **asked)["ana"][1][0]["aspect"] == {"text": "pizza", "start": 4, "end": 9}


def test_a_label_not_found_reads_no_annotations():
    with pytest.raises(am.errors.ReadError, match="no annotations found"):
        am.read([{"id": 1, "coder": "ana", "answer": "pos"}], am.labels(), fields={})


def test_item_ids_and_labels_must_be_one_value():
    with pytest.raises(am.errors.ReadError, match="the item id at 'id' is {'\\$oid': '65a1'}, not one value"):
        am.read([{"id": {"$oid": "65a1"}, "coder": "ana", "label": "pos"}], am.labels())
    assert am.read([{"id": {"$oid": "65a1"}, "coder": "ana", "label": "pos"}], am.labels(), item="id.$oid") == {
        "ana": {"65a1": "pos"}}
    with pytest.raises(am.errors.AnnotationError, match="expects one label per item"):
        am.read([{"id": 1, "coder": "ana", "units": [["pizza", "pos"]]}], am.labels(), units="units")


def test_layouts_are_saved_and_reused(tmp_path):
    rows = [{"sid": 1, "coder": "ana", "term": "pizza", "from": 4, "to": 9, "sentiment": "pos"}]
    path = io.save_layout(io.guess_layout(rows, am.atsa()), tmp_path / "layout.json")
    assert io.load_layout(path)["fields"]["aspect"] == ("term", "from", "to")
    assert am.read(rows, am.atsa(), layout=path) == am.read(rows, am.atsa(), layout=io.guess_layout(rows, am.atsa()))
    with pytest.raises(ValueError, match="functions"):
        io.save_layout({"item": len}, tmp_path / "bad.json")


@pytest.mark.parametrize("extension", ["csv", "tsv", "json", "jsonl"])
def test_written_files_read_back_to_the_same_agreement(tmp_path, extension):
    data = am.read(FMT / "triplets_long.csv", am.aste(), item="sentence_id", annotator="coder",
                   fields=TRIPLET_FIELDS, recode={"polarity": SENT})
    again = am.read(io.write(data, tmp_path / f"triplets.{extension}", am.aste()), am.aste())
    assert again["ana"]["s2"] == []                                       # finished, nothing marked
    before, after = (am.Agreement(d, am.aste(), bootstrap=0).report().mean for d in (data, again))
    assert before == after


def test_written_ratings_read_back(tmp_path):
    data = {"A": {"s1": [("pizza", "great", (7.5, 6.25))]}, "B": {"s1": [("pizza", "great", "7.00#6.25")]}}
    path = io.write(data, tmp_path / "dim.csv", am.dimaste())
    assert "7.5#6.25" in path.read_text()
    back = am.Agreement.read(str(path), am.dimaste(), bootstrap=0).pair("A", "B")
    assert back.va_rmse == am.Agreement(data, am.dimaste(), bootstrap=0).pair("A", "B").va_rmse == 0.5


def test_written_implicit_spans_read_back(tmp_path):
    data = {"A": {"s1": [None, ("pizza", 4, 9)]}, "B": {"s1": [None]}}           # None: an implicit aspect
    path = io.write(data, tmp_path / "terms.csv", am.ate())
    assert "s1,B,NULL,," in path.read_text()
    before, after = (am.Agreement(d, am.ate(), bootstrap=0).pair("A", "B") for d in (data, am.read(path, am.ate())))
    assert before.detection_f1 == after.detection_f1 == pytest.approx(2 / 3)
    with pytest.raises(am.errors.OptionError, match="cannot write excel files"):
        io.write(data, tmp_path / "terms.xlsx", am.ate())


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
    assert m.detection_f1 == 1.0 and m.label_agreement_matched == 0.0
    assert m.value_set_f1 == {"aspect": 1.0, "category": 1.0, "opinion": 1.0}
    ate = _one(DATA / "05_ate_terms.json", am.ate(), item="text", units="aspects")
    assert am.Agreement({"A": ate, "B": ate}, am.ate(), bootstrap=0).span_modes == {"aspect": "text"}
    rels = _one(DATA / "08_re_relations.json", am.relations(), item="text", units="relations")
    assert am.Agreement({"A": rels, "B": rels}, am.relations(), bootstrap=0).pair("A", "B").head_type_agreement == 1.0
    for f, key, scheme in (("18_aope_pairs.json", "pairs", am.aope()), ("19_tasd_triplets.json", "tasd", am.tasd()),
                           ("20_acd_categories.json", "acd", am.acd()), ("21_ote_opinions.json", "opinions", am.ote())):
        ann = _one(DATA / f, scheme, item="text", units=key)
        assert am.Agreement({"A": ann, "B": ann}, scheme, bootstrap=0).f1() == 1.0, f
