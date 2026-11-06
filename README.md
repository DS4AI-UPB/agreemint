<div align="center">

<img src="https://raw.githubusercontent.com/DS4AI-UPB/agreemint/main/docs/img/logo.svg?sanitize=true" width="512" alt="agreemint">

### Inter-Annotator Agreement for Structured Annotation: Spans, Relations, Tuples and ABSA

Ana-Maria Luisa Mocanu, Ciprian-Octavian Truică, Elena-Simona Apostol

[![Tests](https://github.com/DS4AI-UPB/agreemint/actions/workflows/tests.yml/badge.svg)](https://github.com/DS4AI-UPB/agreemint/actions/workflows/tests.yml)
[![Python Version](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/DS4AI-UPB/agreemint/blob/main/LICENSE)

[Installation](#installation) • [Quick start](#quick-start) • [Reading any file](#reading-any-file) •
[Audit and figures](#audit-and-figures) • [What to use when](#what-to-use-when) • [Schemes](#schemes) •
[API](#api) • [Citation](#citation)

</div>

## Overview

Agreement coefficients assume one label per item. Most annotation in NLP is not like that: an annotator marks a
variable number of spans, pairs, triplets or quadruples in each sentence, and two annotators rarely mark the same
ones. Before any kappa can be computed, someone has to decide what counts as "the same annotation", and each
paper that releases an aspect-based sentiment dataset makes that decision again, in code it does not publish.
The resulting scores cannot be compared.

**agreemint** makes that decision explicit, and then computes everything from it:

1. **The unit.** A *scheme* splits each tuple into an **identity** (what makes two tuples the same unit: the
   aspect and opinion terms in ASTE, the entity span in NER, the unordered argument pair in relation extraction),
   a **label** compared on matched units (the sentiment, the entity type, the relation and its direction), and
   **attributes** checked on the side (an "implicit" flag, argument types). Presets cover classification,
   multi-label, spans, relations and the ABSA tasks (ACSA, ACD, ATSA, ATE, OTE, AOPE, ASTE, TASD, ASQP/ACOS).
2. **The coefficient.** Kappa needs true negatives. Closed sets (aspect categories, label sets) have them;
   open span tasks do not, so their headline is pairwise F1. On every structured task agreemint separates the two
   stages a single number mixes: **detection** (did they mark the same units?) and **labeling** (given a unit
   both marked, did they label it the same?), plus F1 per field, exact-tuple F1 and lenient (overlapping-span)
   F1.
3. **The audit.** Bootstrap intervals, Krippendorff's alpha and Fleiss' kappa across all annotators,
   agreement with a reference over time, the items to adjudicate, and an HTML report that says in words
   where the disagreement comes from.

## Installation

```bash
pip install git+https://github.com/DS4AI-UPB/agreemint
pip install "agreemint[plot] @ git+https://github.com/DS4AI-UPB/agreemint"   # with PDF/PNG figures
pip install "agreemint[all] @ git+https://github.com/DS4AI-UPB/agreemint"    # figures, Excel, Parquet, pandas
```

or, to work on the code:

```bash
git clone https://github.com/DS4AI-UPB/agreemint
cd agreemint
python -m pip install -e ".[dev]"
pytest -q
```

agreemint needs Python 3.11 or later and depends only on NumPy. Figures need matplotlib; Excel and Parquet files
and `Report.to_frame()` need pandas (with openpyxl or pyarrow).

## Quick start

Give agreemint everyone's annotations once, as `{annotator: {item: annotation}}`, then ask for any coefficient:

```python
import agreemint as am

ag = am.Agreement({
    "ana": {"d1": "pos", "d2": "neg", "d3": "neu", "d4": "pos"},
    "ion": {"d1": "pos", "d2": "pos", "d3": "neu", "d4": "pos"},
})
ag.cohen()      # 0.556  Cohen's kappa (Light's kappa, the mean over pairs, with more annotators)
ag.alpha()      # 0.588  Krippendorff's alpha
ag.gwet_ac1()   # 0.660  Gwet's AC1
ag.observed()   # 0.75   raw agreement
```

**Structured annotation** works the same way once you name the scheme. Here, aspect sentiment triplets with
character offsets:

```python
a = [(("burgers", 4, 11), ("top-notch", 17, 26), "positive"), (("fries", 32, 37), ("ok", 43, 45), "neutral")]
b = [(("burgers", 4, 11), ("top-notch", 17, 26), "positive"), (("fries", 32, 37), ("ok", 43, 45), "negative"),
     (("cost", 60, 64), ("arm", 75, 78), "negative")]

ag = am.Agreement({"A": {"s1": a}, "B": {"s1": b}}, am.aste())
m = ag.pair("A", "B")
m.detection_f1             # 0.80  2 shared triplets out of 2 + 3
m.label_agreement_matched  # 0.50  and gave one of the two the same sentiment
m.exact_f1                 # 0.40  whole triplets that match
m.element_f1               # {'aspect': 0.8, 'opinion': 0.8, 'polarity': 0.5}
m.score                    # 0.40  the headline: exact tuple F1 on this open set of triplets
m.cohen_kappa              # 0.25  kappa over the union of triplets ("not marked" = None)
```

On 120 simulated reviews annotated by four people, one careful, one who includes determiners in his spans ("the
pizza"), and one who drifts on sentiment as she goes, [`examples/quickstart.py`](https://github.com/DS4AI-UPB/agreemint/blob/main/examples/quickstart.py) prints:

```text
exact-tuple F1 (headline):       0.573
detection F1:                    0.729
lenient F1:                      0.749
Cohen's kappa over the union:    0.275
Krippendorff's alpha:            0.361
element F1:                      {'aspect': 0.729, 'opinion': 0.948, 'polarity': 0.813}

lead vs ana: score 0.873 [0.830, 0.909] on 120 items
lead vs ion: score 0.459 [0.395, 0.523] on 120 items
lead vs eva: score 0.678 [0.613, 0.740] on 105 items
```

A low score alone would not say why. Opinions agree (F1 0.95) while aspects do not (0.73), and lenient F1 is far
above exact F1: the annotators find the same aspects but draw their boundaries differently.

<p align="center"><img src="https://raw.githubusercontent.com/DS4AI-UPB/agreemint/main/docs/img/demo.gif" width="800" alt="A Python session computing agreement with agreemint, then the audit page it writes"></p>

## Reading any file

`am.read` turns a file into the `{annotator: {item: annotation}}` above. You name where each value lives: a
column, a key, a dotted path into nested JSON, or an XML attribute. A span is a tuple of paths
`(text, start, end)`.

```python
data = am.read("triplets.csv", am.aste(),
               item="sentence_id", annotator="coder",                  # columns
               fields={"aspect": ("aspect", "aspect_from", "aspect_to"),
                       "opinion": ("opinion", "opinion_from", "opinion_to"),
                       "polarity": "sentiment"},
               recode={"polarity": {"pos": "positive", "neg": "negative", "neu": "neutral"}})
ag = am.Agreement(data, am.aste())                  # or in one step: am.Agreement.read("triplets.csv", am.aste(), ...)
```

The arguments you give pick the layout:

| Your data looks like | Give |
|---|---|
| one row per unit (long) | `item=`, `annotator=`, `fields=`; a row with empty fields = item done, nothing to mark |
| one record per item with a list of units | `units="opinions"`, `fields=` paths inside each unit (no `fields`: tuples taken as they are) |
| one block per annotator inside each record | `group="annotations"`, `annotator=` and `units=` inside the block |
| one column per annotator (wide) | `annotator_columns=["ana", "ion"]`; cells are labels, JSON lists, or strings read with `sep=`/`parse=` |
| one file per annotator | `{"ana": "ana.json", "ion": "ion.json"}`, a list of paths, or a glob `"coders/*.csv"` |

Formats come from the extension: **CSV, TSV, JSON, JSON Lines, XML, Excel, Parquet, CoNLL/BIO** (token-per-line
tags) and **brat** (a folder of `.ann` files), or a pandas DataFrame. Presets fill in the paths for common tools,
and anything you pass overrides them:

```python
am.read("export.json", am.spans(), preset="label_studio")       # tasks -> annotations -> result
am.read({"ana": "ana.jsonl", "ion": "ion.jsonl"}, am.spans(), preset="doccano")
am.read("ner.jsonl", am.spans(), preset="prodigy")                # rejected answers dropped
am.read({"ana": "a.xml", "ion": "b.xml"}, am.tasd(), preset="semeval2016")   # also semeval2014
am.read({"ana": "ana.conll", "ion": "ion.conll"}, am.spans())    # BIO/IOB1/BIOES/BILOU
am.read({"ana": "brat/ana", "ion": "brat/ion"}, am.relations())  # entities and relations
```

Not sure what the paths are? `print(am.peek("export.json"))` lists every path in the first record with an
example value, such as `annotations.0.result.0.value.start = 0`. More options: `where=` keeps only some records,
`text=` fills in span text when a file gives only offsets, `record=` points at the records inside a document,
`sheet=` picks an Excel sheet, `tags=("tokens", "ner_tags")` reads BIO tags stored in JSON, and `missing="skip"`
treats empty annotations as "not done". If something is not where you said, the error lists what the record has.

## Audit and figures

```python
ag.audit("audit.html", reference="lead", block_size=20, threshold=0.6)
```

writes one self-contained HTML page (no network, light and dark mode) that opens with findings in plain
language, then the pairwise heatmap, F1 per field, the label confusion matrix, agreement with the reference
over time, and the disagreements to adjudicate. Every chart has a table next to it and a tooltip on each mark.

<p align="center"><img src="https://raw.githubusercontent.com/DS4AI-UPB/agreemint/main/docs/img/audit.png" width="720" alt="The top of an audit page: headline numbers and findings"></p>

For papers, `figures` writes every diagram that applies into a folder, as **PDF by default** (vector, text kept
as text) or PNG/SVG:

```python
ag.figures("figures")                                         # figures/pairwise_score.pdf, elements.pdf, ...
ag.figures("figures", format="png", dpi=300)                  # or format=["pdf", "png"] for both
ag.figures("figures", reference="lead", block_size=20, threshold=0.6)   # adds blocks_lead.pdf
```

You can also draw one figure at a time with `agreemint.plot` (`pairwise`, `elements`, `confusion`, `blocks`);
each returns matplotlib axes and takes `save="fig.pdf"`.

**Colours.** Pass your own as hex or RGB, and the defaults are used for anything you leave out. `colors` sets the
series colours (one per annotator in the line chart; the first fills the bars) and `ramp` the heatmap scale (one
colour, or a list from low to high):

```python
ag.figures("figures", colors=["#264653", (231, 111, 81), "rgb(42,157,143)"], ramp=(38, 70, 83))
ag.audit("audit.html", colors=["#264653", "#e76f51"], ramp=["#ffffff", "#264653"])
am.set_colors(colors=["#264653", "#e76f51"], ramp="#264653")   # for the whole session; am.reset_colors() undoes it
```

By default, series start with the mint and lavender of the logo (then orange, blue, red, navy, yellow, magenta)
and heatmaps use a single mint gradient. The series colours are checked for colour-vision deficiencies
(simulated protanopia and deuteranopia), with separate steps for dark mode; if you choose your own, make
neighbouring colours differ in lightness as well as hue.

<p align="center">
<img src="https://raw.githubusercontent.com/DS4AI-UPB/agreemint/main/docs/img/elements.png" width="420" alt="F1 per field">
<img src="https://raw.githubusercontent.com/DS4AI-UPB/agreemint/main/docs/img/blocks.png" width="420" alt="Agreement with the reference over blocks of 20 items">
</p>

## What to use when

| Question | Use | Why |
|---|---|---|
| One label per item | `am.labels()`; `cohen`, `alpha`, `fleiss`, `gwet_ac1` | The classic case |
| Ordered labels (Likert, ratings) | `am.labels(order=[...])`; `weighted_kappa`, `alpha` | Near misses count as partial agreement |
| More than three polarities | any labels work; for an ordered scale `am.aste(polarities=[...])` | Adds weighted kappa and ordinal alpha on matched units |
| Valence-arousal scores (DimABSA) | `am.dimasr()`, `am.dimaste()`, `am.dimasqp()`; `rating_alpha` | RMSE, interval alpha, correlation and continuous F1 on matched units |
| One label dominates | `gwet_ac1` next to kappa; list the scale with `categories=[...]` | Kappa collapses when one category dominates (the "kappa paradox"); AC1 then counts every category of the scale |
| Several labels per item | `am.multilabel(labels)` | Gives kappa true negatives over the label set |
| Spans without labels (ATE, OTE, highlighting) | `am.ate()`, `am.spans(typed=False)`; `f1` | No true negatives: kappa is undefined, pairwise F1 is not |
| Spans with labels (NER, ATSA) | `am.spans()`, `am.atsa()`; `f1()` **and** `label_kappa()` | Separates finding spans from typing them |
| Tuples (ASTE, TASD, ASQP/ACOS, AOPE) | the preset; `element_f1`, `f1(kind="exact")` | Shows which field annotators disagree on |
| Boundaries differ | `f1(kind="lenient")` vs `f1(kind="exact")` | Overlapping spans count in the lenient score |
| Relations | `am.relations()` | Unordered pairs; direction and argument types checked separately |
| More than two annotators | `alpha()`; `fleiss()` | Alpha allows missing items; Fleiss needs items everyone did |
| Against a gold standard or lead | `against(ref, block_size=, threshold=)` | Pass/fail, intervals, learning and drift |
| Uncertainty over all annotators | `alpha_interval()`, `fleiss_interval()` | Item bootstrap intervals for alpha and Fleiss' kappa |
| What to adjudicate | `disagreements(a, b)` | Units only one marked, and labels that differ |

## Schemes

| Preset | Fields (positional order) | Unit identity | Label | Headline |
|---|---|---|---|---|
| `labels(order=None)` | label | the item | label | kappa |
| `multilabel(labels=None)` | label | label | presence | kappa (with labels) or F1 |
| `spans(typed=True)` | entity, type | entity span | type | exact F1 |
| `relations()` | head, head_type, relation, tail, tail_type | unordered {head, tail} | relation + direction | exact F1 |
| `acsa(categories=None)` | category, polarity, implicit | category | polarity | kappa (with categories) or exact F1 |
| `acd(categories=None)` | category | category | presence | kappa (with categories) or F1 |
| `atsa()` | aspect, polarity | aspect span | polarity | exact F1 |
| `ate()`, `ote()` | aspect / opinion | span | presence | F1 |
| `aope()` | aspect, opinion | both spans | presence | F1 |
| `aste()` | aspect, opinion, polarity | aspect + opinion | polarity | exact F1 |
| `tasd()` | aspect, category, polarity | aspect + category | polarity | exact F1 |
| `asqp()` / `acos()` | aspect, category, polarity, opinion | aspect + category + opinion | polarity | exact F1 |
| `dimasr()` | aspect, va | aspect span | (valence-arousal rating) | F1 |
| `dimaste()` | aspect, opinion, va | aspect + opinion | (valence-arousal rating) | F1 |
| `dimasqp()` | aspect, category, opinion, va | aspect + category + opinion | (valence-arousal rating) | F1 |

Polarities are ordinary labels, so any set works (`"conflict"`, `"mixed"`, five classes, ...). Presets with a
polarity take `polarities=[...]` to make it an ordered scale:

```python
five = ["very negative", "negative", "neutral", "positive", "very positive"]
ag = am.Agreement(data, am.aste(polarities=five))
ag.pair("A", "B")       # adds label_weighted_kappa_*_matched and label_alpha_matched
```

The DimABSA presets (SemEval-2026 Task 3) read valence-arousal scores written as `"7.50#6.25"` (or as numbers, a
pair or a dict) and the `Aspect`/`Category`/`Opinion`/`VA` keys of the DimABSA files. Ratings of matched units
are compared with `va_rmse` (the RMSE of DimABSA), `valence_*` and `arousal_*` RMSE, interval alpha and
correlation, and `continuous_f1`, which equals DimABSA's cF1 when one annotator is taken as gold.
`ag.rating_alpha()` gives interval alpha over all annotators. Any scheme can have a rating:
`am.tuples(fields, rating="intensity", rating_dims=("intensity",), rating_range=(1, 5))`.

A tuple can be positional (in the order above), a dict keyed by field name (common aliases such as `sentiment`,
`target` and `head_category` are understood), or, for one-field schemes, the bare value. A span is text
(`"pizza"`), offsets (`(4, 9)`), both (`("pizza", 4, 9)`) or a dict (`{"term": "pizza", "from": 4, "to": 9}`);
`"NULL"` or an empty string marks an implicit span. Spans are compared by offsets when every span has them,
otherwise by case-insensitive text; with text, repeated mentions of the same words in one item become one unit,
and agreemint warns when that happens.

Any other task is a scheme of your own:

```python
# event extraction: (trigger span, event type, argument span, role)
events = am.tuples(["trigger", "event", "argument", "role"], label="role", spans=["trigger", "argument"],
                   attributes=["event"], name="events")
am.Agreement(data, events).report()
```

## API

| Task | Functions |
|---|---|
| Data | `Agreement(data, scheme)`, `Agreement.read(source, scheme, ...)`, `Agreement.from_long(records, scheme)`; `.annotators`, `.items` |
| Files | `am.read(source, scheme, item=, annotator=, units=, fields=, group=, annotator_columns=, preset=, ...)`, `am.peek(source)` |
| One number | `.score`, `.cohen` (`.kappa`), `.weighted_kappa`, `.scott_pi`, `.gwet_ac1`, `.observed`, `.f1(kind=)`, `.macro_f1`, `.label_kappa`, `.element_f1`, `.alpha(level=)`, `.fleiss`, `.rating_alpha(dim=)` |
| Intervals | `Agreement(..., bootstrap=1000, seed=, confidence=0.95)`; `.alpha_interval()`, `.fleiss_interval()` |
| Every metric | `.pair(a, b)`, `.pairs()`, `.report()` (`str`, `.to_dict()`, `.to_frame()`) |
| Reference annotator | `.against(reference, block_size=, threshold=)` |
| Disagreement | `.disagreements(a, b)`, `.confusion(a, b, matched=)` |
| Reports and figures | `.audit(path, reference=, block_size=, threshold=, colors=, ramp=)`; `.figures(outdir, format="pdf", colors=, ramp=)`; `agreemint.plot`: `pairwise`, `confusion`, `elements`, `blocks` |
| Colours | `am.set_colors(colors=, ramp=)`, `am.reset_colors()`; `agreemint.colors.to_hex` |
| Schemes | `labels`, `multilabel`, `spans`, `relations`, `tuples`, `acsa`, `acd`, `atsa`, `ate`, `ote`, `aope`, `aste`, `tasd`, `asqp`/`acos`, `dimasr`, `dimaste`, `dimasqp`; `Scheme(...)`, `.with_(...)` |
| Coefficients on plain labels | `cohen_kappa`, `scott_pi`, `bennett_s`, `gwet_ac1`, `fleiss_kappa`, `krippendorff_alpha`, `observed_agreement`, `f1`, `macro_f1` |
| File helpers | `agreemint.io`: `read_records`, `read_labels`, `parse_compact`, `bio_to_spans`, `PRESETS` |
| Errors | `am.AgreemintError`; specific classes and messages in `agreemint.errors` |

Called without annotators, the one-number methods average over every pair; with `a` and `b`, they compare those
two. Every method compares two annotators on the items both finished.

Every function and class has a docstring, so `help(am.Agreement.pair)` (or `am.read?` in Jupyter) explains its
arguments and results. An HTML API reference is built from the docstrings with Sphinx:

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
```

## Conventions

* **Undefined coefficients.** When a single category is used throughout, kappa and alpha are undefined and
  agreemint returns `nan`. `Agreement(..., degenerate="one")` returns 1.0 when the agreement is perfect instead,
  as many annotation tools do.
* **Headline.** Kappa is the headline where it has true negatives: one label per item, or a closed set of
  units (`acsa(categories)`, `acd(categories)`, `multilabel(labels)`). On open sets the headline is exact tuple
  F1, the pairwise F1 that annotation papers report for NER and ABSA, which equals detection F1 times label
  agreement on matched units; for presence tasks it is detection F1.
* **Kappa on open span tasks** runs over the units either annotator marked, with "not marked" as a label, as
  is common in the literature, and is still reported (with an interval, `cohen_kappa_ci`). It never contains
  "both said none", so every missed unit lowers it, and it can fall below 0 even when every label agrees; read
  it together with detection F1 and label agreement on matched units.
* **Alpha and Fleiss' kappa over all annotators** on an open set use "not marked" as a value. Annotators who
  did not mark a unit that someone else marked agree on it, and there are more such pairs the more annotators
  there are, so these coefficients rise with the number of annotators; compare them only between rounds with
  the same number of annotators. With a closed set, "not marked" is a genuine true negative.
* **Several labels on one unit** (two sentiments for one category) are kept as a combined label
  (`negative|positive`), so no annotation silently replaces another.
* **Lenient F1** uses a maximum matching between labeled tuples whose spans overlap and whose labels agree, so
  the result does not depend on the order of the tuples, and it has the denominator of exact F1, so it is never
  below it. Without offsets, two spans overlap when one lies inside the other or the end of one is the start of
  the other ("the pizza" and "pizza", not "the pizza" and "the service"). `Agreement(..., min_overlap=0.5)`
  requires an intersection over union of at least 0.5 instead of any overlap.
* **Trends over blocks** against a reference are reported on the audit page only when the bootstrap interval
  of the change from the first to the last block excludes zero (`against(...)["name"].block_change_ci`). Blocks
  follow the order of each annotator's items in the data, and a last block shorter than half a block joins the
  one before it.
* **Means over pairs** weigh every pair equally and leave out pairs on which a measure is undefined; the text
  report says how many.
* **Intervals** are percentile bootstrap intervals over items (1000 resamples, fixed seed), so the same data
  always give the same interval. Resamples in which a statistic is undefined are left out, and their number is
  reported (`score_ci_undefined`); `confidence=` changes the level. Annotators are taken as fixed, and with a
  few dozen items and high agreement the intervals are somewhat too narrow.
* **XML** files are parsed with `defusedxml` when it is installed (`pip install "agreemint[xml]"`), and with
  the standard library's parser otherwise.
* **Errors** raised by agreemint subclass `am.AgreemintError` as well as the matching built-in exception
  (`ValueError`, `KeyError`, `TypeError`, `ImportError`), so `except ValueError` keeps working. Their messages
  live in `agreemint.errors`.

## Validation

The test suite checks agreemint against published examples (Krippendorff's 2011 reliability data at all four
levels of measurement; Fleiss' 1971 table) and against scikit-learn, statsmodels and the `krippendorff` package
on random data, on a sample of real crowd span annotation (TOXICSPANS, CC0; see `tests/data/toxic_spans`), and
the docstring examples. The ACSA, ATSA and ASTE metrics, bootstrap intervals included, reproduce those of the ACAT
annotation tool that agreemint was extracted from, and continuous F1 reproduces the cF1 of the official DimABSA
evaluation script.

## Contributing

Bug reports, questions and pull requests are welcome: see [CONTRIBUTING.md](https://github.com/DS4AI-UPB/agreemint/blob/main/CONTRIBUTING.md) and the
[code of conduct](https://github.com/DS4AI-UPB/agreemint/blob/main/CODE_OF_CONDUCT.md). Changes between versions are listed in
[CHANGELOG.md](https://github.com/DS4AI-UPB/agreemint/blob/main/CHANGELOG.md).

## Citation

If you use agreemint, please cite it (GitHub's *Cite this repository* button gives the citation from
[`CITATION.cff`](https://github.com/DS4AI-UPB/agreemint/blob/main/CITATION.cff)):

```bibtex
@software{mocanu2026agreemint,
  author  = {Mocanu, Ana-Maria Luisa and
             Truic{\u{a}}, Ciprian-Octavian and
             Apostol, Elena-Simona},
  title   = {agreemint: Inter-Annotator Agreement for Structured Annotation},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/DS4AI-UPB/agreemint}
}
```

## License

agreemint is released under the [MIT License](https://github.com/DS4AI-UPB/agreemint/blob/main/LICENSE).
