<div align="center">

<img src="docs/img/logo.svg" width="512" alt="agreemint">

### Inter-Annotator Agreement for Structured Annotation: Spans, Relations, Tuples and ABSA

Ana-Maria Luisa Mocanu, Ciprian-Octavian Truică, Elena-Simona Apostol

[![CI](https://github.com/DS4AI-UPB/agreemint/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DS4AI-UPB/agreemint/actions/workflows/ci.yml)
[![Python Version](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/DS4AI-UPB/agreemint/blob/main/LICENSE)

**[Paper website](https://ds4ai-upb.github.io/agreemint/)** • **[Usage website](USAGE_PAGE_URL)**

[Installation](#installation) • [Quick start](#quick-start) • [Reading any file](#reading-any-file) •
[Audit and figures](#audit-and-figures) • [Tables and the command line](#tables-and-the-command-line) •
[What to use when](#what-to-use-when) • [Schemes](#schemes) • [API](#api) • [Citation](#citation)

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
2. **The coefficient.** Each scheme declares **one headline** measure, the convention of its task (exact-tuple
   F1 for ASTE, TASD, ASQP and ACOS; kappa where there are true negatives; Krippendorff's alpha for a declared
   interval scale), and a short fixed list of **diagnostics**. On every structured task agreemint separates the
   two stages a single number mixes: **detection** (did they mark the same units?) and **labeling** (given a unit
   both marked, did they label it the same?), with agreement on each field among the units that agree on all the
   others, lenient (overlapping-span) F1 and, for relations, the relation type and direction given the arguments.
   Every number carries a **signature** of the settings it was computed with, so two numbers are comparable only
   when their signatures agree.
3. **The audit.** Bootstrap intervals, Krippendorff's alpha and Fleiss' kappa across all annotators,
   agreement per label, agreement with a reference over time, the items to adjudicate, an HTML report that
   says in words where the disagreement comes from, and the tables and methods paragraph of a paper.

## Installation

```bash
pip install git+https://github.com/DS4AI-UPB/agreemint
pip install "agreemint[plot] @ git+https://github.com/DS4AI-UPB/agreemint"   # with PDF/PNG figures
pip install "agreemint[all] @ git+https://github.com/DS4AI-UPB/agreemint"    # figures, Excel, Parquet, pandas, XMI
```

or, to work on the code:

```bash
git clone https://github.com/DS4AI-UPB/agreemint
cd agreemint
python -m pip install -e ".[dev]"
pytest -q
```

agreemint needs Python 3.11 or later and depends only on NumPy. Figures need matplotlib; Excel and Parquet files
and `Report.to_frame()` need pandas (with openpyxl or pyarrow); UIMA CAS XMI files need dkpro-cassis
(`agreemint[uima]`).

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

Ratings on a scale say so, and the headline follows the declared scale, never the look of the labels:

```python
r = am.Agreement({"ana": {"d1": 1.5, "d2": 4.0, "d3": 2.5, "d4": 3.0},
                  "ion": {"d1": 1.6, "d2": 3.9, "d3": 2.5, "d4": 3.2}}, am.labels(level="interval"))
r.score()       # 0.991  Krippendorff's alpha with the interval distance (a - b)^2, the headline
r.pair("ana", "ion").mean_absolute_difference   # 0.1   the raw size of the differences, in scale units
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
m.label_agreement_matched  # 0.50  and gave one of the two the same sentiment (m.matched_pairs: 2)
m.exact_f1                 # 0.40  whole triplets that match
m.score                    # 0.40  the headline: exact tuple F1 on this open set of triplets
m.conditional_agreement    # {'aspect': 1.0, 'opinion': 1.0, 'polarity': 0.5}: each field on the units
                           #   that agree on all the others
m.value_set_f1             # {'aspect': 0.8, 'opinion': 0.8}: the sets of values of each identity field
m.cohen_kappa              # 0.25  kappa over the union of triplets ("not marked" = None)
print(ag.report())         # the headline first, then the diagnostics, each number with its signature
```

The signature says how a number was computed, in a fixed order:
`preset=aste|measure=exact_f1|match=exact|offsets=yes|norm=none|ci=percentile|agreemint=0.1.0`. The headline is
the task's convention and changes only when you say so, before looking at the results:
`am.aste(headline="lenient_f1")` in Python, `--headline lenient_f1` on the command line. The convention then stays
in the report as the first diagnostic.

On 120 simulated reviews annotated by four people, one careful, one who includes determiners in his spans ("the
pizza"), and one who drifts on sentiment as she goes, [`examples/quickstart.py`](https://github.com/DS4AI-UPB/agreemint/blob/main/examples/quickstart.py) prints:

```text
exact-tuple F1 (headline):       0.573
detection F1:                    0.729
lenient F1:                      0.749
Cohen's kappa over the union:    0.275
Krippendorff's alpha:            0.361
value-set F1:                    {'aspect': 0.729, 'opinion': 0.948}
conditional agreement:           {'aspect': 0.77, 'opinion': 1.0, 'polarity': 0.791}

lead vs ana: exact_f1 0.873 [0.830, 0.909] on 120 items
lead vs ion: exact_f1 0.459 [0.395, 0.523] on 120 items
lead vs eva: exact_f1 0.678 [0.613, 0.740] on 105 items
```

A low score alone would not say why. Among the units that agree on everything else, opinions always agree (1.00)
while aspects agree least (0.77), and lenient F1 is far above exact F1: the annotators find the same aspects but
draw their boundaries differently. The second half of the example shows the options of version 0.1.0 at work: with
spans compared by text and leading articles removed, `lead` and `ion` agree on 0.861 of their triplets instead of
0.459.

<p align="center"><img src="docs/img/demo.gif" width="800" alt="A Python session computing agreement with agreemint, then the audit page it writes"></p>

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

**Field names.** Every layout and command finds a field the same way: in the column (or key) with the field's own
name, or else in one of its other names (`sentiment` for `polarity`, `target` or `aspect_term` for `aspect`, ...).
When both are present the field's own name wins and the summary notes the ignored alias; two aliases without the
field's own name are an error that asks which one to use. Records that leave out the fields they do not fill in,
as JSON often does, are looked up record by record, and the summary lists every name a field was read from. `fields=` (`--field` on the command line) maps the fields
you name and leaves the others to be found, so one field under an unusual name is a one-liner:

```python
data = am.read("pilot.csv", am.aste(), fields={"polarity": "stance"})   # the aspect and opinion are found
data.summary            # annotators, items, units per item, layout, field mapping and how units are compared
```

```bash
agreemint report pilot.csv --scheme aste --field polarity=stance
```

`read` returns the data with how they were read (`data.layout`, `data.fields`, `data.notes`, `data.texts`), and
the command line prints that summary before the results. The same mapping is in the report header and its JSON.

The arguments you give pick the layout:

| Your data looks like | Give |
|---|---|
| one row per unit (long) | `item=`, `annotator=`, `fields=`; a row with empty fields = item done, nothing to mark |
| one record per item with a list of units | `units="opinions"`, `fields=` paths inside each unit (no `fields`: tuples taken as they are) |
| one block per annotator inside each record | `group="annotations"`, `annotator=` and `units=` inside the block |
| one column per annotator (wide) | `annotator_columns=["ana", "ion"]`; cells are labels, JSON lists, or strings read with `sep=`/`parse=` |
| one file per annotator | `{"ana": "ana.json", "ion": "ion.json"}`, a list of paths, or a glob `"coders/*.csv"` |

Formats come from the extension: **CSV, TSV, JSON, JSON Lines, XML, Excel, Parquet, CoNLL/BIO** (token-per-line
tags), **brat** (a folder of `.ann` files: entities, relations, or events with their role arguments, and the
attributes of any of them), **UIMA CAS XMI** (as INCEpTION exports it, with `TypeSystem.xml` next to it; `pip
install "agreemint[uima]"`), or a pandas DataFrame. **INCEpTION and WebAnno** exports (TSV 3), the `.txt` files of
the **ASTE, TASD, ASQP and ACOS** datasets (`sentence####tuples` on each line) and the original **ACOS TSV** files
(token positions, `-1,-1` for an implicit aspect or opinion, read as NULL) are recognized from their content.
Presets fill in the paths for common tools and datasets, and anything you pass overrides them:

```python
am.read("export.json", am.spans(), preset="label_studio")       # tasks -> annotations -> result
am.read("export.json", am.relations(), preset="label_studio")   # relations between the labeled spans
am.read({"ana": "ana.jsonl", "ion": "ion.jsonl"}, am.spans(), preset="doccano")   # also entities and relations
am.read("ner.jsonl", am.spans(), preset="prodigy")                # rejected answers dropped
am.read({"ana": "a.xml", "ion": "b.xml"}, am.tasd(), preset="semeval2016")   # also semeval2014, which reads MAMS
am.read({"ana": "ana.conll", "ion": "ion.conll"}, am.spans())    # BIO/IOB1/BIOES/BILOU, typed or not ("B", "I")
am.read({"ana": "brat/ana", "ion": "brat/ion"}, am.relations())  # entities and relations
am.read({"ana": "ana.tsv", "ion": "ion.tsv"}, am.spans())        # INCEpTION; layer="Layer|feature" picks a layer
am.read({"ana": "ana.txt", "ion": "ion.txt"}, am.aste())         # ASTE-Data-V2: sentence####[([1], [3], 'POS')]
am.read({"ana": "ana.txt", "ion": "ion.txt"}, am.asqp(), preset="asqp")         # also acos
am.read({"ana": "rest16_ana.tsv", "ion": "rest16_ion.tsv"}, am.acos())  # ACOS TSV: 1,2 FOOD#QUALITY 2 3,4
am.read({"ana": "ana/doc.xmi", "ion": "ion/doc.xmi"}, am.atsa(), layer="Aspect|polarity")   # UIMA CAS XMI
am.read({"ana": "brat/ana", "ion": "brat/ion"}, events)          # events: (trigger, event, argument, role)
am.read({"ana": "ana.jsonl", "ion": "ion.jsonl"}, am.dimasqp(), preset="dimabsa")   # SemEval-2026 Task 3
```

Not sure what the paths are? `print(am.peek("export.json"))` lists every path in the first record with an
example value, such as `annotations.0.result.0.value.start = 0`. More options: `where=` keeps only some records,
`text=` names the item text, which fills in span text when a file gives only offsets, anchors text spans for
lenient matching and aligns tokens to characters (`tags=` with `text=`: annotators who tokenised the text
differently get the same character offsets), `record=` points at the records inside a document,
`sheet=` picks an Excel sheet, `tags=("tokens", "ner_tags")` reads BIO tags stored in JSON, `missing="skip"`
treats empty annotations as "not done", `duplicates=` says what to do with an item an annotator annotated twice,
and `discontinuous=` how to read a discontinuous brat entity. If something is not where you said, the error lists
what the record has, and a field that is empty in every unit read gets a warning.

**Files no preset covers.** `am.io.guess_layout` (and `agreemint convert`) resolves the field names as `read` does,
then guesses the fields still missing from the names researchers use for them (`label` for the polarity, `term`
for the aspect, `from` and `to` for its offsets, ...); `am.io.ask_layout` asks for each field in turn, starting
from those guesses. `report` and `audit` never guess a layout. Save the answer to reuse it, or write the data in agreemint's own format, one row per unit, which `read`
takes without options:

```python
layout = am.io.guess_layout("odd.json", am.atsa())   # printing it also shows the fields it did not find
am.io.save_layout(layout, "odd.layout.json")
data = am.read("odd.json", am.atsa(), layout="odd.layout.json")
am.io.write(data, "odd.csv", am.atsa())               # item, annotator, aspect, aspect_start, aspect_end, polarity
```

## Audit and figures

```python
ag.audit("audit.html", reference="lead", block_size=20, threshold=0.6)
```

writes one self-contained HTML page (no network; white by default, `theme="dark"` for a dark page). It opens with
the read summary, the headline and its signature, and findings in plain language, then the pairwise heatmap and a
table with the headline first and the diagnostics after it (their signatures below), agreement on each field
(conditional agreement, with the matched pairs behind it, and value-set F1), the label confusion matrix,
agreement per label, agreement with the reference over time, the argument pairs only one annotator linked (for
relations) and the disagreements to adjudicate. The finding on the weakest field ranks fields by conditional
agreement. Every chart has a table next to it, a tooltip on each mark, and buttons that download it as a PNG or
SVG image.

<p align="center"><img src="docs/img/audit.png" width="720" alt="The top of an audit page: headline numbers and findings"></p>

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
<img src="docs/img/elements.png" width="420" alt="Agreement on each field and by stage">
<img src="docs/img/blocks.png" width="420" alt="Agreement with the reference over blocks of 20 items">
</p>

## Tables and the command line

The report gives the tables of a paper and its methods paragraph:

```python
rep = ag.report()
print(rep.to_latex(label="tab:agreement"))   # booktabs: one row per pair, the mean over pairs, intervals in brackets
print(rep.to_markdown())
rep.to_dict()                                # JSON-ready: every measure with its role, signature, mean and pairs
rep.to_frame()                               # pandas: one row per number, with its signature
print(rep.methods())
```

Every format puts the headline first, then the diagnostics: the scalar measures as columns, then a table per
field (value-set F1, conditional agreement and its pairs) and a table per label (specific agreement and, where it
applies, kappa, as `per_label()` gives them; not for labels on an interval or ratio scale, which are points on the
scale rather than categories), then the coefficients over all annotators. JSON and `to_frame()` carry
a signature with every number; text, Markdown and LaTeX print the headline's signature and footnote the others.
`methods()` writes the paragraph from the run: the unit and the label, how spans were compared, why the headline
measure was chosen, how the intervals were computed, the mean score with its interval and the headline's signature
("Agreement was computed with agreemint 0.1.0 on 120 items annotated by 4 annotators, ...").

Everything is also available without writing Python:

```bash
agreemint peek export.json                                        # the paths in the first record
agreemint report ana=ana.conll ion=ion.conll --scheme spans        # one file per annotator
agreemint report export.json --preset label_studio --scheme atsa --as latex --out table.tex
agreemint report ratings.csv --order 1,2,3,4,5 --as methods
agreemint report scores.csv --annotator-columns ana,ion --level interval          # alpha on an interval scale
agreemint report pilot.csv --scheme aste --field polarity=stance --headline lenient_f1 \
    --combinations aspect+polarity,opinion+polarity --as json
agreemint audit export.json --preset label_studio --scheme atsa --out audit.html
agreemint convert odd.xlsx --scheme atsa --ask --save-layout odd.json --out odd.csv
agreemint report odd.xlsx --scheme atsa --layout odd.json
```

The options are the arguments of `am.read`, the scheme and `Agreement` (`--item`, `--field aspect=term,from,to`,
`--level`, `--headline`, `--combinations`, `--lenient`, `--min-shared`, `--bootstrap`, `--ci-method bca`, ...);
`agreemint report --help` lists them, and `python -m agreemint` works the same way. Each command prints the read
summary first, on the error stream. Without options that say where the values are, `convert` guesses the layout
and shows it; with `--ask` it asks for each field.

## What to use when

| Question | Use | Why |
|---|---|---|
| One label per item | `am.labels()`; `cohen`, `alpha`, `fleiss`, `gwet_ac1` | The classic case |
| Ordered labels (Likert, ratings) | `am.labels(order=[...])`; `weighted_kappa`, `alpha` | Near misses count as partial agreement; quadratic weighted kappa is the headline |
| Ratings on an interval or ratio scale | `am.labels(level="interval")` or `"ratio"`; `alpha` | Krippendorff's alpha with the scale's distance is the headline, the mean absolute difference the raw diagnostic; numbers alone stay nominal, with a hint |
| More than three polarities | any labels work; for an ordered scale `am.aste(polarities=[...])` | Adds weighted kappa and ordinal alpha on matched units |
| Valence-arousal scores (DimABSA) | `am.dimasr()`, `am.dimaste()`, `am.dimasqp()`; `rating_alpha` | RMSE, interval alpha, correlation and continuous F1 on matched units |
| One label dominates | `gwet_ac1` next to kappa; list the scale with `categories=[...]` | Kappa collapses when one category dominates (the "kappa paradox"); AC1 then counts every category of the scale |
| Several labels per item | `am.multilabel(labels)` | Gives kappa true negatives over the label set |
| Spans without labels (ATE, OTE, highlighting) | `am.ate()`, `am.spans(typed=False)`; `f1` | No true negatives: kappa is undefined, pairwise F1 is not |
| Spans with labels (NER, ATSA) | `am.spans()`, `am.atsa()`; `f1()` **and** `label_kappa()` | Separates finding spans from typing them |
| Tuples (ASTE, TASD, ASQP/ACOS, AOPE) | the preset; `conditional_agreement`, `value_set_f1`, `f1(kind="exact")` | Shows which field annotators disagree on once the others agree |
| F1 for some fields only (category + polarity, ...) | `am.tasd(combinations=[("category", "polarity")])`; `combination_f1` | Tuple F1 with that group of fields as the identity, as ABSA papers report it |
| Category as an attribute (TASD, ASQP) | `am.tasd().with_(attributes=("category",))` | Matches units on the target alone and reports category agreement on them (see [Schemes](#schemes)) |
| Which labels annotators disagree on | `per_label()` | Specific agreement on each label, with an interval, and the label's kappa against the others where kappa applies |
| Whole annotations with partial credit | `distance_alpha(distance="lenient")` | Krippendorff's alpha with one minus F1 between annotations as the distance |
| Boundaries differ | `f1(kind="lenient")` vs `f1(kind="exact")` | Overlapping spans count in the lenient score |
| Spans that differ by articles or punctuation | `normalizers=("whitespace", "case", "articles", "punctuation")`; alternatives in a span dict | Equivalent spans match exactly; a unit may list several acceptable spans |
| Spans given as text, with the item text | `Agreement(..., texts=)` or `read(..., text=)` | Lenient matching anchors each span found once in the text and uses its offsets |
| Relations | `am.relations()`; `argument_pair_f1`, `relation_agreement`, `direction_agreement` | The argument pairs both linked, then the type and the direction given the arguments; the pairs only one linked are listed |
| A headline chosen in advance | `headline=` on the scheme, `--headline` | Changed only explicitly, and named in the signature of every number |
| More than two annotators | `alpha()`; `fleiss()` | Alpha allows missing items; Fleiss needs items everyone did |
| Against a gold standard or lead | `against(ref, block_size=, threshold=)` | Pass/fail, intervals, learning and drift |
| Uncertainty over all annotators | `mean_interval()`, `alpha_interval()`, `fleiss_interval()` | Item bootstrap intervals for the mean over pairs, alpha and Fleiss' kappa; `mean_interval(annotators="sampled")` also resamples annotators |
| What to adjudicate | `disagreements(a, b)` | Units only one marked, and labels that differ |
| A file no preset reads | `am.io.guess_layout`, `am.io.ask_layout`; `agreemint convert` | Finds or asks where each field is, and saves the answer |
| Tables and methods text | `report().to_latex()`, `.to_markdown()`, `.methods()` | Written from the run, so they match the numbers |

## Schemes

| Preset | Fields (positional order) | Unit identity | Label | Headline |
|---|---|---|---|---|
| `labels(order=None, level=)` | label | the item | label | kappa (quadratic weighted kappa with `order`, interval or ratio alpha with `level`) |
| `multilabel(labels=None)` | label | label | presence | kappa (with labels) or F1 |
| `spans(typed=True)` | entity, type | entity span | type | exact F1 |
| `relations(inverses=)` | head, head_type, relation, tail, tail_type | unordered {head, tail} | relation + direction | exact F1 |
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
`target` and `head_category` are understood, as in every layout), or, for one-field schemes, the bare value. A span
is text (`"pizza"`), offsets (`(4, 9)`), both (`("pizza", 4, 9)`) or a dict (`{"term": "pizza", "from": 4, "to":
9}`); `"NULL"` or an empty string marks an implicit span, and `{"text": "service", "alternatives": ["the
service"]}` lists other acceptable spans: two units match if any span of one matches any span of the other. Spans
are compared by offsets when every span has them, otherwise by text, normalized by the scheme's `normalizers`
(whitespace collapsed and case folded by default; add `"articles"`, with a word list in `articles=`,
`"punctuation"` or any function); with text, repeated mentions of the same words in one item become one unit, and
agreemint warns when that happens.

**Relations** are oriented before any measure: a symmetric type (`undirected_labels=`, or every type with
`directed=False`) has its arguments in a canonical order, and `inverses={"has_part": "part_of"}` turns (X,
has_part, Y) into (Y, part_of, X). A directed type keeps the order written, so head and tail value-set F1 compare
the heads and tails the annotators wrote; without directed types the two arguments are one field, `argument`.
Units are the unordered argument pairs, so the report gives argument-pair F1, then the relation type agreement on
the pairs both annotators linked (`relation_agreement`, `relation_kappa`, `relation_pairs`), the direction
agreement on those with the same directed type, and the number of pairs only one annotator linked
(`pairs_only_one`), which the audit lists.

### Category inside the unit (TASD, ASQP)

By default, the aspect category is part of a unit's identity, as in TASD and ASQP evaluation, where a tuple counts
only if every element matches ([Zhang et al. 2021](https://arxiv.org/pdf/2110.00796)). Two annotators who agree on
the target and its sentiment but not on its category then share no unit. Moving the category to the attributes
gives the other view: the matched-units core matches units on the identity that remains (the aspect alone), and
reports the category on the matched pairs as it reports the polarity, with its agreement, kappa
(`category_kappa`, or alpha for a category with a declared scale) and the number of pairs:

```pycon
>>> a = {"s1": [("pasta", "FOOD#QUALITY", "positive")]}
>>> b = {"s1": [("pasta", "FOOD#STYLE_OPTIONS", "positive")]}
>>> am.Agreement({"A": a, "B": b}, am.tasd()).pair("A", "B").detection_f1    # identity: aspect + category
0.0
>>> view = am.tasd().with_(attributes=("category",))
>>> view.identity
('aspect',)
>>> m = am.Agreement({"A": a, "B": b}, view).pair("A", "B")
>>> m.matched_pairs, m.category_agreement, m.category_pairs                    # one matched unit, category 0/1
(1, 0.0, 1)
```

The attribute view has two limits. Once the category is an attribute, several units with a NULL target in one
TASD sentence share one identity, so they become one unit and which of their categories would pair with which is
arbitrary. And one target can carry several categories, which are then joined into one value
(`FOOD#PRICES|FOOD#QUALITY`) and agree only when both annotators gave the same set.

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
| Files | `am.read(source, scheme, item=, annotator=, units=, fields=, group=, annotator_columns=, text=, preset=, layout=, ...)` (returns the data with `.summary`, `.fields`, `.layout`, `.texts`), `am.peek(source)`; `.summary`, `.anchoring()` of an `Agreement` |
| One number | `.score`, `.cohen` (`.kappa`), `.weighted_kappa`, `.scott_pi`, `.gwet_ac1`, `.observed`, `.f1(kind=)`, `.macro_f1`, `.label_kappa`, `.value_set_f1`, `.conditional_agreement`, `.combination_f1`, `.alpha(level=)`, `.fleiss`, `.rating_alpha(dim=)`, `.distance_alpha(distance=)` |
| Options | `Agreement(..., lenient="containment", texts=, min_overlap=, min_shared=0.5, degenerate=)` |
| Intervals | `Agreement(..., bootstrap=1000, seed=, confidence=0.95, intervals="headline", ci_method="percentile")`; `.mean_interval(metric=, annotators=)`, `.alpha_interval()`, `.fleiss_interval()` |
| Every metric | `.pair(a, b)`, `.pairs()`, `.report()` (`str`, `.to_dict()`, `.to_frame()`, `.table()`, `.field_table()`, `.label_table()`, `.to_markdown()`, `.to_latex()`, `.methods()`, `.signature(measure)`) |
| Reference annotator | `.against(reference, block_size=, threshold=)` |
| Disagreement | `.disagreements(a, b)`, `.confusion(a, b, matched=)`, `.per_label(a, b)` |
| Reports and figures | `.audit(path, reference=, block_size=, threshold=, colors=, ramp=, theme="light")`; `.figures(outdir, format="pdf", colors=, ramp=)`; `agreemint.plot`: `pairwise`, `confusion`, `elements`, `blocks` |
| Colours | `am.set_colors(colors=, ramp=)`, `am.reset_colors()`; `agreemint.colors.to_hex` |
| Schemes | `labels`, `multilabel`, `spans`, `relations`, `tuples`, `acsa`, `acd`, `atsa`, `ate`, `ote`, `aope`, `aste`, `tasd`, `asqp`/`acos`, `dimasr`, `dimaste`, `dimasqp`; `Scheme(...)` with `headline=`, `combinations=`, `normalizers=`, `articles=`, `inverses=`; `.with_(...)`, `.headline`, `.diagnostics` |
| Coefficients on plain labels | `cohen_kappa`, `scott_pi`, `bennett_s`, `gwet_ac1`, `fleiss_kappa`, `krippendorff_alpha`, `observed_agreement`, `f1`, `macro_f1` |
| File helpers | `agreemint.io`: `read_records`, `read_labels`, `parse_compact`, `bio_to_spans`, `guess_layout`, `ask_layout`, `save_layout`, `load_layout`, `write`, `PRESETS`; `agreemint.text`: `anchor`, `align_tokens`, `token_span` |
| Command line | `agreemint peek`, `report`, `audit`, `convert` (also `python -m agreemint`) |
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
* **Headline.** Each scheme declares one headline, best fixed before anyone looks at the numbers, and a short fixed list
  of diagnostics (`Scheme.headline`, `Scheme.diagnostics`): flexibility in what gets reported inflates false
  positives ([Simmons et al. 2011](https://papers.ssrn.com/abstract=1850704)). Kappa is the headline where it has
  true negatives: one label per item, or a closed set of units (`acsa(categories)`, `acd(categories)`,
  `multilabel(labels)`). For one label per item on an ordered scale (`labels(order=[...])`) it is quadratic weighted
  kappa, which counts near misses as partial agreement; unweighted kappa is still reported. An ordered scale needs
  its order unless its labels are numbers. On a declared interval or ratio scale it is Krippendorff's alpha with
  the scale's distance (below). On open sets the headline is exact tuple F1, the pairwise F1 that annotation papers
  report for NER and ABSA (and the only score TASD and ASQP evaluation counts), which equals detection F1 times
  label agreement on matched units when each unit has one label; for presence tasks it is detection F1. Only
  `headline=` (`--headline`) changes it, and the convention then comes first among the diagnostics.
* **Signatures.** Every reported number carries a signature with the preset, the size of its universe, a hash of
  the scheme when it departs from the preset, the measure, whether it was computed on the union of units, the
  matching rule, whether spans had offsets (and were anchored), the normalizer, the orientation of relations, the
  scale and metric, the interval method and the version, in that order, the keys that do not apply left out:
  `am.acsa()` and `am.acsa(categories)`, or `am.tasd()` and `am.tasd().with_(attributes=("category",))`, never
  share a signature, and kappa over the union of units says so (`units=union`). Scores became
  comparable across machine translation papers once sacreBLEU printed such a string
  ([Post 2018](https://arxiv.org/pdf/1804.08771)); relation extraction papers that compared scores computed under
  different settings overstated their gains ([Taillé et al. 2020](https://arxiv.org/abs/2009.10684v3)), and papers
  copy scores from earlier work without checking that they are comparable
  ([Marie et al. 2021](https://arxiv.org/pdf/2106.15195)). A recent guide to agreement metrics asks for the same
  transparency, intervals included ([James 2026](https://aclanthology.org/2026.lrec-1.347/)).
* **Fields on matched units.** The label and the attributes of a unit are compared on the units both annotators
  marked (agreement, kappa or alpha, and the number of pairs), not as sets of values: as sets, two annotators who
  gave two triplets opposite polarities would agree completely. This follows Krippendorff's coefficient for the
  values given to units ([uAlpha](https://mathet.users.greyc.fr/agreement/uAlphaSoftware.pdf)), SemEval-2016's
  polarity accuracy on gold aspects ([Pontiki et al. 2016](https://preview.aclanthology.org/fix_video/S16-1002.pdf))
  and ABSA studies that report the layers separately ([DiaASQ](https://arxiv.org/pdf/2211.05705);
  [Shoes-ACOSI](https://aclanthology.org/2024.findings-emnlp.907.pdf);
  [arXiv 2508.08125](https://arxiv.org/pdf/2508.08125)). Value-set F1 is kept for identity fields. Conditional
  agreement on a field is its agreement among the units matched on all the other fields, that is tuple F1 divided
  by the tuple F1 that leaves the field out; the weakest field is the one with the lowest value. Combinations
  (`combinations=`) give tuple F1 for any group of fields, as in the tables of
  [OATS](https://arxiv.org/abs/2309.13297), [ROAST](https://arxiv.org/abs/2405.20274) and
  [MEMD-ABSA](https://arxiv.org/abs/2306.16956).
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
* **Agreement per label** is specific agreement: twice the units both annotators gave a label over the units
  each gave it, which is exact-tuple F1 restricted to that label. Where kappa has true negatives, the kappa of
  the label against all the others is added. Relation labels are grouped by relation, whatever the direction.
* **Distance alpha** is Krippendorff's alpha with one minus F1 between two whole annotations as the distance
  (Braylan, Alonso and Lease 2022), so annotations that share most of their units count as close. The
  disagreement expected by chance comes from annotations of different items, from at most 20,000 pairs drawn
  with a fixed seed.
* **Lenient F1** uses a maximum matching between labeled tuples whose spans overlap and whose labels agree, so
  the result does not depend on the order of the tuples, and it has the denominator of exact F1, so it is never
  below it. Lenient matching schemes are defined on positions
  ([nervaluate](https://www.github.com/MantisAI/nervaluate), after SemEval-2013 Task 9.1;
  [Tsai et al. 2006](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1402329/)), so without offsets agreemint is
  conservative: one span must contain the other as whole words ("the pizza" and "pizza", not "the pizza" and "the
  service"), since an overlap of words may be no overlap in the text and relaxed matching alone accepts non-matches
  ([REGen 2025](https://arxiv.org/html/2502.16838v2)). `lenient="overlap"` also accepts the end of one being the
  start of the other. When the item text is known (`texts=`, or `text=` when reading), each span is looked up in
  it, exactly and case-sensitively: if both spans occur exactly once, their offsets there decide; otherwise
  containment does (`anchoring()` counts the units anchored). LLM spans often contain, or sit inside, the
  annotated ones ([Han et al. 2023](https://arxiv.org/pdf/2305.14450); see also
  [arXiv 2404.11539](https://arxiv.org/pdf/2404.11539)), and one gold span is often not enough
  ([ZOOM IN-N-OUT](https://arxiv.org/abs/2410.09807)): normalizers and alternative spans cover those cases.
  `Agreement(..., min_overlap=0.5)` requires an intersection over union of at least 0.5 instead of any overlap.
* **Scales.** For one label per item on a declared interval or ratio scale, the headline is Krippendorff's alpha
  with the interval distance (a - b)² or the ratio distance ((a - b) / (a + b))², which handles any number of
  annotators and missing ratings ([James 2026](https://aclanthology.org/2026.lrec-1.347/)); quadratic weighted
  kappa approximates the intraclass correlation ([Fleiss and Cohen 1973](https://scilit.net/publications/c21f912b658b08948e919ca41fc8772f)),
  so interval alpha is its consistent counterpart. The mean absolute difference between annotators, in scale units,
  is the raw diagnostic, and unweighted kappa stays as a diagnostic only. Ratio values must be strictly positive.
  Numeric labels without a declared scale stay nominal, with a hint to declare one.
* **Direction.** The official SemEval-2010 Task 8 score counts the direction
  ([dos Santos et al. 2015](https://arxiv.org/pdf/1504.06580)), the SemEval-2018 Task 7 scorer ignores it and
  normalizes the order of arguments ([eval.pl](https://www.github.com/Georgetown-IR-Lab/semeval2018-task7/blob/master/eval.pl)),
  and direction makes (b, a, r) a different triple from (a, b, r)
  ([Bassignana and Plank 2022](https://aclanthology.org/2022.acl-srw.7)). agreemint treats it as a setting of the
  scheme and reports it apart: exact-tuple F1 counts a flipped directed relation as a different triple, and
  direction agreement says how often the pairs both linked with the same type have the same direction. Relation
  types are compared on the pairs both annotators linked, as
  [Prodigy advises](https://support.prodi.gy/t/calculating-inter-annotator-agreement-iaa-for-relationships/7389),
  and the pairs only one linked are counted: re-annotating DocRED found many missing relations
  ([Huang et al. 2022](https://arxiv.org/abs/2204.07980); [Re-DocRED](https://aclanthology.org/2022.emnlp-main.580/)).
* **Trends over blocks** against a reference are reported on the audit page only when the bootstrap interval
  of the change from the first to the last block excludes zero (`against(...)["name"].block_change_ci`). Blocks
  follow the order of each annotator's items in the data, and a last block shorter than half a block joins the
  one before it.
* **Means over pairs** weigh every pair equally and leave out pairs on which a measure is undefined; the text
  report says how many.
* **Intervals** are percentile bootstrap intervals over items (1000 resamples, fixed seed), so the same data
  always give the same interval; `ci_method="bca"` gives bias-corrected and accelerated (BCa) intervals, which
  correct for a skewed bootstrap distribution, such as near perfect agreement gives. The headline measures get
  intervals, and `intervals="all"` adds one to every measure the bootstrap can recompute. Resamples in which a
  statistic is undefined are left out, and their number is reported (`score_ci_undefined`); `confidence=`
  changes the level. Annotators are taken as fixed, and with a few dozen items and high agreement the intervals
  are somewhat too narrow; `mean_interval(annotators="sampled")` also resamples the annotators, for a mean
  meant to hold for other annotators like them.
* **Reading.** An item that an annotator annotated twice is merged, with a warning (`duplicates="first"`,
  `"last"` or `"error"` instead), and a discontinuous brat entity is read as one span from its first start to
  its last end, with a warning (`discontinuous="first"`, `"split"` or `"error"` instead). agreemint also warns
  when every annotation read is empty, when a field is empty in every unit, when annotators write the same
  item id differently (`1` and `"1"`, `"S1"` and `"s1"`), and when two annotators share fewer than half of the
  items of whichever annotated fewer (`min_shared=` sets the share, `--min-shared` on the command line).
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

Every pull request and every push to `main` runs these tests in [CI](https://github.com/DS4AI-UPB/agreemint/actions/workflows/ci.yml),
on Linux and Windows for Python 3.11 to 3.14 and with the oldest dependency versions allowed, together with
linting, a build and install check of the package, and the documentation build.

## Contributing

Bug reports, questions and pull requests are welcome: see [CONTRIBUTING.md](https://github.com/DS4AI-UPB/agreemint/blob/main/CONTRIBUTING.md) and the
[code of conduct](https://github.com/DS4AI-UPB/agreemint/blob/main/CODE_OF_CONDUCT.md).

## Citation

If you use agreemint, please cite it (GitHub's *Cite this repository* button gives the citation from
[`CITATION.cff`](https://github.com/DS4AI-UPB/agreemint/blob/main/CITATION.cff)):

```bibtex
@software{mocanu2026agreemint,
  author  = {Mocanu, Ana-Maria Luisa and
             Truic{\u{a}}, Ciprian-Octavian and
             Apostol, Elena-Simona},
  title   = {agreemint: Inter-Annotator Agreement for Structured Annotation in Python},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/DS4AI-UPB/agreemint}
}
```

## License

agreemint is released under the [MIT License](https://github.com/DS4AI-UPB/agreemint/blob/main/LICENSE).
