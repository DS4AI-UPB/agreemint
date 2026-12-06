<p align="center"><img src="https://raw.githubusercontent.com/DS4AI-UPB/agreemint/main/docs/img/logo.svg" width="512" alt="agreemint"></p>

# agreemint

**Inter-annotator agreement for structured annotation in Python**

[![PyPI](https://img.shields.io/pypi/v/agreemint)](https://pypi.org/project/agreemint/)
[![Python versions](https://img.shields.io/pypi/pyversions/agreemint)](https://pypi.org/project/agreemint/)
[![License: MIT](https://img.shields.io/pypi/l/agreemint)](https://github.com/DS4AI-UPB/agreemint/blob/main/LICENSE)

Agreement coefficients assume one label per item. Most annotation in NLP is not like that: annotators mark a
variable number of spans, pairs, triplets or quadruples in each sentence, and rarely the same ones. Before any
kappa can be computed, someone has to decide what counts as "the same annotation". **agreemint** makes that
decision explicit, computes every measure from it, and tags each number with the settings it was computed with.

## Features

- **Any kind of annotation**: one label per item, multi-label, ratings on an ordinal, interval or ratio scale,
  spans (NER), relations, and the ABSA tasks (ACSA, ACD, ATSA, ATE, OTE, AOPE, ASTE, TASD, ASQP/ACOS, DimABSA),
  or a scheme of your own.
- **Detection and labeling kept apart**: did annotators mark the same units, and did they label the units both
  marked the same way? Exact and lenient (overlapping-span) F1, and agreement on each field of a tuple.
- **The classic coefficients**: Cohen's and weighted kappa, Scott's pi, Gwet's AC1, Fleiss' kappa and
  Krippendorff's alpha, with bootstrap intervals (percentile or BCa).
- **Signatures**: every number carries the settings behind it, so two numbers are comparable only when their
  signatures agree.
- **Reads your files**: CSV, TSV, JSON, JSON Lines, XML, Excel, Parquet, CoNLL/BIO, brat and UIMA CAS XMI, with
  presets for Label Studio, doccano, Prodigy, INCEpTION, SemEval and the ASTE, TASD, ASQP and ACOS datasets.
- **Output for papers**: a self-contained HTML audit page, PDF/PNG figures, LaTeX and Markdown tables, and a
  methods paragraph written from the run.
- **Command line**: `agreemint report`, `audit`, `peek` and `convert`.

## Installation

```bash
pip install agreemint
```

agreemint needs Python 3.11 or later and depends only on NumPy. Optional extras:

| Extra | Adds |
|---|---|
| `agreemint[plot]` | PDF/PNG figures (matplotlib) |
| `agreemint[pandas]` | `Report.to_frame()` (pandas) |
| `agreemint[excel]`, `agreemint[parquet]` | Excel and Parquet files |
| `agreemint[xml]` | XML parsed with defusedxml |
| `agreemint[uima]` | UIMA CAS XMI files (dkpro-cassis) |
| `agreemint[all]` | all of the above |

```bash
pip install "agreemint[all]"
```

## Quick start

Give agreemint everyone's annotations as `{annotator: {item: annotation}}`, then ask for any coefficient:

```python
import agreemint as am

ag = am.Agreement({
    "ana": {"d1": "pos", "d2": "neg", "d3": "neu", "d4": "pos"},
    "ion": {"d1": "pos", "d2": "pos", "d3": "neu", "d4": "pos"},
})
ag.cohen()      # 0.556  Cohen's kappa
ag.alpha()      # 0.588  Krippendorff's alpha
ag.gwet_ac1()   # 0.660  Gwet's AC1
```

Structured annotation works the same way once you name the scheme. Here, aspect sentiment triplets with
character offsets:

```python
a = [(("burgers", 4, 11), ("top-notch", 17, 26), "positive"), (("fries", 32, 37), ("ok", 43, 45), "neutral")]
b = [(("burgers", 4, 11), ("top-notch", 17, 26), "positive"), (("fries", 32, 37), ("ok", 43, 45), "negative"),
     (("cost", 60, 64), ("arm", 75, 78), "negative")]

ag = am.Agreement({"A": {"s1": a}, "B": {"s1": b}}, am.aste())
m = ag.pair("A", "B")
m.detection_f1             # 0.80  did they mark the same triplets?
m.label_agreement_matched  # 0.50  the same sentiment on the triplets both marked?
m.exact_f1                 # 0.40  the headline: whole triplets that match
print(ag.report())         # the headline, the diagnostics and the signature of each number
```

The signature of the headline says how it was computed:
`preset=aste|measure=exact_f1|match=exact|offsets=yes|norm=none|ci=percentile|agreemint=0.1.0`.

<p align="center"><img src="https://raw.githubusercontent.com/DS4AI-UPB/agreemint/main/docs/img/demo.gif" width="800" alt="A Python session computing agreement with agreemint, then the audit page it writes"></p>

Read annotation files directly, then write an audit page, figures and tables:

```python
ag = am.Agreement.read("export.json", am.atsa(), preset="label_studio")
ag.audit("audit.html")              # self-contained HTML report
ag.figures("figures")               # PDF figures (needs agreemint[plot])
rep = ag.report()
print(rep.to_latex())               # booktabs table
print(rep.methods())                # methods paragraph
```

Or without writing Python:

```bash
agreemint report ana=ana.conll ion=ion.conll --scheme spans
agreemint audit export.json --preset label_studio --scheme atsa --out audit.html
```

The audit page opens with the headline, its signature and findings in plain language:

<p align="center"><img src="https://raw.githubusercontent.com/DS4AI-UPB/agreemint/main/docs/img/audit.png" width="720" alt="The top of an audit page: headline numbers and findings"></p>

`figures` writes every diagram that applies, as PDF by default:

<p align="center">
<img src="https://raw.githubusercontent.com/DS4AI-UPB/agreemint/main/docs/img/elements.png" width="420" alt="Agreement on each field and by stage">
<img src="https://raw.githubusercontent.com/DS4AI-UPB/agreemint/main/docs/img/blocks.png" width="420" alt="Agreement with the reference over blocks of 20 items">
</p>

## Documentation

- [Full guide](https://github.com/DS4AI-UPB/agreemint#readme): reading any file, schemes, what to use when,
  conventions and the API
- [Paper website](https://ds4ai-upb.github.io/agreemint/)
- Every function has a docstring: `help(am.Agreement.pair)`
- [Changelog](https://github.com/DS4AI-UPB/agreemint/blob/main/CHANGELOG.md)
- [Issues](https://github.com/DS4AI-UPB/agreemint/issues)

## Validation

agreemint is tested against published examples (Krippendorff's 2011 reliability data at all four levels of
measurement, Fleiss' 1971 table) and against scikit-learn, statsmodels and the `krippendorff` package on random
data and on real crowd span annotation. Its ABSA metrics reproduce those of the ACAT annotation tool, and its
continuous F1 the official DimABSA evaluation script. The tests run on Linux and Windows for Python 3.11 to 3.14.

## Citation

If you use agreemint, please cite it:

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

MIT
