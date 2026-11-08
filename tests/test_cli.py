"""The command line: peek, report, audit and convert."""
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

import agreemint as am
from agreemint.cli import main

ROWS = [{"sid": i, "coder": coder, "term": "pizza", "from": 4, "to": 9, "sentiment": sentiment}
        for i, pair in enumerate([("pos", "pos"), ("neg", "pos"), ("pos", "pos"), ("neg", "neg")])
        for coder, sentiment in zip(("ana", "ion"), pair)]


@pytest.fixture
def odd(tmp_path):
    """A file whose keys are not agreemint's: sid, coder, term, from, to and sentiment."""
    path = tmp_path / "odd.json"
    path.write_text(json.dumps(ROWS))
    return path


@pytest.fixture
def ratings(tmp_path):
    """One file per annotator of ratings from 1 to 5."""
    (tmp_path / "ana.csv").write_text("item,label\n1,1\n2,2\n3,3\n4,4\n5,5\n6,2\n")
    (tmp_path / "ion.csv").write_text("item,label\n1,1\n2,3\n3,3\n4,5\n5,5\n6,2\n")
    return {"ana": tmp_path / "ana.csv", "ion": tmp_path / "ion.csv"}


def _named(files: dict) -> list:
    return [f"{name}={path}" for name, path in files.items()]


def test_peek(odd, capsys):
    assert main(["peek", str(odd)]) == 0
    assert "8 records" in capsys.readouterr().out


def test_report_in_every_format(ratings, capsys):
    scheme = am.labels(order=[1, 2, 3, 4, 5])
    score = f"{am.Agreement(am.read(ratings, scheme), scheme, bootstrap=0).pair('ana', 'ion').score:.3f}"
    common = _named(ratings) + ["--order", "1,2,3,4,5", "--bootstrap", "100"]
    assert main(["report", *common]) == 0
    assert "headline: weighted_kappa_quadratic" in capsys.readouterr().out
    main(["report", *common, "--as", "markdown"])
    assert f"| ana vs ion | 6 | {score} [" in capsys.readouterr().out
    main(["report", *common, "--as", "latex", "--label", "tab:x"])
    assert "\\label{tab:x}" in capsys.readouterr().out
    main(["report", *common, "--as", "json", "--bootstrap", "0"])
    measures = json.loads(capsys.readouterr().out)["measures"]
    assert list(measures)[0] == "weighted_kappa_quadratic"                     # the headline comes first
    assert measures["weighted_kappa_quadratic"]["pairs"]["ana vs ion"]["value"] == pytest.approx(float(score), abs=1e-3)
    main(["report", *common, "--as", "methods"])
    assert f"quadratic weighted kappa between ana and ion is {score}" in capsys.readouterr().out


def test_headline_is_changed_only_explicitly(odd, capsys):
    common = [str(odd), "--scheme", "atsa", "--item", "sid", "--annotator", "coder", "--field", "aspect=term,from,to",
              "--field", "polarity=sentiment", "--bootstrap", "0", "--as", "json"]
    assert main(["report", *common]) == 0
    assert json.loads(capsys.readouterr().out)["headline"] == "exact_f1"
    assert main(["report", *common, "--headline", "lenient_f1"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["headline"] == list(report["measures"])[0] == "lenient_f1"
    assert main(["report", *common, "--headline", "kappa"]) == 1
    assert "headline must be " in capsys.readouterr().err


def test_report_reads_with_the_options_of_read(odd, tmp_path, capsys):
    out = tmp_path / "table.md"
    assert main(["report", str(odd), "--scheme", "atsa", "--item", "sid", "--annotator", "coder", "--field",
                 "aspect=term,from,to", "--field", "polarity=sentiment", "--bootstrap", "0", "--as", "markdown",
                 "--metrics", "score,detection_f1", "--out", str(out)]) == 0
    assert "| ana vs ion | 4 | 0.750 | 1.000 |" in out.read_text()


def test_convert_guesses_saves_and_reuses_the_layout(odd, tmp_path, capsys):
    out, layout = tmp_path / "unified.csv", tmp_path / "layout.json"
    assert main(["convert", str(odd), "--scheme", "atsa", "--out", str(out), "--save-layout", str(layout)]) == 0
    assert "fields = {'aspect': ('term', 'from', 'to'), 'polarity': 'sentiment'}" in capsys.readouterr().err
    assert out.read_text().splitlines()[0] == "item,annotator,aspect,aspect_start,aspect_end,polarity"
    unified = am.Agreement.read(str(out), am.atsa(), bootstrap=0)
    reused = am.Agreement.read(str(odd), am.atsa(), bootstrap=0, layout=str(layout))
    assert unified.pair("ana", "ion").exact_f1 == reused.pair("ana", "ion").exact_f1 == 0.75


def test_convert_asks_for_each_field(odd, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("\n\n\n\n\n\n"))
    out = tmp_path / "asked.jsonl"
    assert main(["convert", str(odd), "--scheme", "atsa", "--ask", "--out", str(out)]) == 0
    assert "polarity [sentiment]:" in capsys.readouterr().out
    assert json.loads(out.read_text().splitlines()[0])["polarity"] == "pos"


def test_convert_files_read_whole(tmp_path, capsys):
    data = Path(__file__).parent / "data" / "formats"
    conll = {"ana": data / "ner_ana.conll", "ion": data / "ner_ion.conll"}
    out, layout = tmp_path / "ner.csv", tmp_path / "ner.json"
    assert main(["convert", *_named(conll), "--scheme", "spans", "--out", str(out), "--save-layout", str(layout)]) == 0
    assert "conll files are read without a layout" in capsys.readouterr().err
    assert json.loads(layout.read_text()) == {"format": "conll"}
    before = am.Agreement.read(conll, am.spans(), bootstrap=0).pair("ana", "ion")
    assert am.Agreement.read(str(out), am.spans(), bootstrap=0).pair("ana", "ion").exact_f1 == before.exact_f1
    aste = tmp_path / "aste.txt"
    aste.write_text("The food is great .####[([1], [3], 'POS')]\n")
    assert main(["convert", str(aste), "--scheme", "aste", "--out", str(tmp_path / "aste.csv")]) == 0
    assert "aste,food,4,8,great,12,17,positive" in (tmp_path / "aste.csv").read_text()


def test_audit_writes_the_page(ratings, tmp_path, capsys):
    page = tmp_path / "audit.html"
    assert main(["audit", *_named(ratings), "--bootstrap", "50", "--out", str(page), "--theme", "dark"]) == 0
    assert page.read_text(encoding="utf-8").startswith("<!doctype html>")
    assert f"wrote {page}" in capsys.readouterr().err


def test_errors_and_warnings_are_one_line(ratings, odd, tmp_path, capsys):
    assert main(["report", str(tmp_path / "missing.csv")]) == 1
    assert capsys.readouterr().err.startswith("agreemint: error: ")
    main(["report", str(odd), "--scheme", "atsa", "--item", "sid", "--annotator", "coder", "--field", "aspect=term",
          "--field", "polarity=label", "--bootstrap", "0"])
    assert "agreemint: warning: field 'polarity' is empty in every unit read" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["report", _named(ratings)[0], str(odd)])
    assert "give every file as name=path, or none of them" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["report", str(odd), "--scheme", "aste", "--categories", "a,b"])
    assert "--categories applies only to these schemes" in capsys.readouterr().err


def test_numeric_categories_are_read_like_the_labels(tmp_path, capsys):
    path = tmp_path / "digits.csv"
    path.write_text("id,a,b\n1,1,1\n2,2,1\n3,3,3\n4,1,1\n")
    assert main(["report", str(path), "--annotator-columns", "a,b", "--categories", "1,2,3,4", "--as", "json",
                 "--bootstrap", "0"]) == 0
    out = capsys.readouterr()
    ac1 = json.loads(out.out)["measures"]["gwet_ac1"]["pairs"]["a vs b"]["value"]
    assert "labels are numbers but the scale is nominal" in out.err                # a hint to declare the scale
    scheme = am.labels(categories=["1", "2", "3", "4"])
    data = am.read(str(path), scheme, item="id", annotator_columns=["a", "b"])
    with pytest.warns(UserWarning, match="declare it with am.labels"):
        assert ac1 == pytest.approx(am.Agreement(data, scheme, bootstrap=0).pair("a", "b").gwet_ac1)


def test_an_order_of_numbers_is_read_as_numbers(tmp_path, capsys):
    path = tmp_path / "halves.csv"
    path.write_text("id,a,b\n1,0.5,0.5\n2,1,1.5\n3,1.5,1.5\n4,2,2\n5,1,0.5\n6,2,1.5\n")
    assert main(["report", str(path), "--annotator-columns", "a,b", "--order", "0.5,1,1.5,2", "--as", "json",
                 "--bootstrap", "0"]) == 0
    out = capsys.readouterr()
    assert "not on the ordered scale" not in out.err
    scheme = am.labels(order=[0.5, 1, 1.5, 2])
    expected = am.Agreement(am.read(str(path), scheme, item="id", annotator_columns=["a", "b"]), scheme, bootstrap=0)
    assert (json.loads(out.out)["measures"]["weighted_kappa_quadratic"]["pairs"]["a vs b"]["value"]
            == pytest.approx(expected.score()))
    path.write_text("id,a,b\n1,1,1\n2,2,unsure\n3,unsure,unsure\n4,1,2\n")      # not all numbers: all text
    assert main(["report", str(path), "--annotator-columns", "a,b", "--order", "1,2,unsure", "--bootstrap", "0"]) == 0
    assert "not on the ordered scale" not in capsys.readouterr().err


def test_level_declares_an_interval_scale(tmp_path, capsys):
    path = tmp_path / "ratings.csv"
    path.write_text("id,a,b\n1,1.5,1.6\n2,4.0,3.9\n3,2.5,2.5\n4,3.0,3.2\n")
    assert main(["report", str(path), "--annotator-columns", "a,b", "--level", "interval", "--as", "json",
                 "--bootstrap", "0"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["headline"] == "krippendorff_alpha" and report["measures"]["krippendorff_alpha"]["mean"] > 0.95
    assert report["measures"]["mean_absolute_difference"]["mean"] == pytest.approx(0.1)


def test_output_is_utf8_whatever_the_code_page(tmp_path, monkeypatch):
    path = tmp_path / "names.csv"
    path.write_text("id,Truică,Ștefan\n1,poz,poz\n2,neg,poz\n3,neu,neu\n", encoding="utf-8")
    redirected = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")               # output redirected on Windows
    monkeypatch.setattr("sys.stdout", redirected)
    assert main(["report", str(path), "--annotator-columns", "Truică,Ștefan", "--bootstrap", "0"]) == 0
    redirected.flush()
    assert "Truică vs Ștefan: cohen_kappa" in redirected.buffer.getvalue().decode("utf-8")


def test_python_dash_m():
    done = subprocess.run([sys.executable, "-m", "agreemint", "--version"], capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.strip() == f"agreemint {am.__version__}"


# ------------------------------------------------------------------------------------- one field resolver
LONG = "item,annotator,aspect,{}\ns1,ana,pizza,{}\ns1,ion,pizza,{}\ns2,ana,wine,{}\ns2,ion,wine,{}\n"


def _long(tmp_path, header, values, name="long.csv"):
    path = tmp_path / name
    path.write_text(LONG.format(header, *values))
    return str(path)


def test_an_alias_column_fills_its_field_in_report_and_audit(tmp_path, capsys):
    path = _long(tmp_path, "sentiment", ["positive", "negative", "positive", "positive"])
    assert main(["report", path, "--scheme", "atsa", "--bootstrap", "0", "--as", "json"]) == 0
    out = capsys.readouterr()
    report = json.loads(out.out)
    assert report["measures"]["label_agreement_matched"]["mean"] == 0.5               # polarities were read
    assert report["read"]["fields"] == {"aspect": "aspect", "polarity": "sentiment"}  # the mapping, in the JSON
    assert "fields: aspect <- 'aspect', polarity <- 'sentiment'" in out.err           # and in the summary
    page = tmp_path / "audit.html"
    assert main(["audit", path, "--scheme", "atsa", "--bootstrap", "0", "--out", str(page)]) == 0
    assert "negative" in page.read_text(encoding="utf-8")                           # in the confusion matrix
    assert main(["report", path, "--scheme", "atsa", "--bootstrap", "0"]) == 0
    assert "fields: aspect <- 'aspect', polarity <- 'sentiment'" in capsys.readouterr().out   # the report header


def test_the_field_name_wins_over_an_alias_with_a_note(tmp_path, capsys):
    path = tmp_path / "both.csv"
    path.write_text("item,annotator,aspect,polarity,sentiment\ns1,ana,pizza,positive,x\ns1,ion,pizza,positive,y\n")
    assert main(["report", str(path), "--scheme", "atsa", "--bootstrap", "0", "--as", "json"]) == 0
    out = capsys.readouterr()
    report = json.loads(out.out)
    assert report["measures"]["label_agreement_matched"]["mean"] == 1.0               # polarity, not sentiment
    note = "polarity: read from 'polarity'; the alias 'sentiment' is ignored"
    assert note in out.err and report["read"]["notes"] == [note]
    data = am.read(str(path), am.atsa())
    assert data.notes == [note] and data["ana"]["s1"][0]["polarity"] == "positive"
    assert main(["convert", str(path), "--scheme", "atsa", "--out", str(tmp_path / "out.csv")]) == 0
    assert "positive" in (tmp_path / "out.csv").read_text() and note in capsys.readouterr().err


def test_two_aliases_without_the_field_name_are_an_error(tmp_path, capsys):
    path = tmp_path / "two.csv"
    path.write_text("item,annotator,target,aspect_term,polarity\ns1,ana,pizza,pizza,positive\n")
    assert main(["report", str(path), "--scheme", "atsa", "--bootstrap", "0"]) == 1
    err = capsys.readouterr().err
    assert "'aspect_term' and 'target'" in err and "--field aspect=<column>" in err
    with pytest.raises(am.errors.ReadError, match=r"fields=\{'aspect': '<column>'\}"):
        am.read(str(path), am.atsa())
    assert main(["convert", str(path), "--scheme", "atsa", "--out", str(tmp_path / "out.csv")]) == 1
    assert main(["report", str(path), "--scheme", "atsa", "--field", "aspect=target", "--bootstrap", "0"]) == 0


def test_a_partial_field_map_resolves_the_other_fields(tmp_path, capsys):
    path = _long(tmp_path, "stance", ["positive", "negative", "positive", "positive"])
    assert main(["report", path, "--scheme", "atsa", "--field", "polarity=stance", "--bootstrap", "0", "--as",
                 "json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["read"]["fields"] == {"aspect": "aspect", "polarity": "stance"}
    assert report["measures"]["label_agreement_matched"]["mean"] == 0.5
    data = am.read(path, am.atsa(), fields={"polarity": "stance"})                 # the same in Python
    assert data.fields == {"aspect": "aspect", "polarity": "stance"} and data.layout == "long"
    assert data["ion"]["s1"] == [{"aspect": "pizza", "polarity": "negative"}]


def test_combinations_on_the_command_line(tmp_path, capsys):
    path = tmp_path / "tasd.csv"
    path.write_text("item,annotator,aspect,category,polarity\ns1,ana,pasta,FOOD,pos\ns1,ion,pasta,DRINKS,pos\n")
    assert main(["report", str(path), "--scheme", "tasd", "--combinations", "category + polarity, aspect+polarity",
                 "--bootstrap", "0", "--as", "json"]) == 0
    measures = json.loads(capsys.readouterr().out)["measures"]
    assert measures["combination_f1.category+polarity"]["mean"] == 0.0
    assert measures["combination_f1.aspect+polarity"]["mean"] == 1.0
    assert measures["combination_f1.aspect+polarity"]["role"] == "diagnostic"
