# Toxic spans sample (real crowd annotation)

`toxic_spans_sample.csv` holds the span annotations of three crowd raters for 200 comments of the
TOXICSPANS dataset (Pavlopoulos et al. 2021, 2022). Raters highlighted the toxic spans of each comment
and gave each span a type (Insult, Threat, Identity based Attack, Profane/Obscene, Other Toxicity).

## Source and license

* Repository: <https://github.com/ipavlopoulos/toxic_spans>, files `data/annotations.csv` and
  `data/spans.csv`, commit `beaf170538df8275c3447b2e26070f2f82e55272` (2023-03-29).
* License: CC0 1.0 Universal (public domain dedication), as stated in the repository's `LICENSE`.
  The comments come from the Civil Comments dataset, also released under CC0.
* Please cite: Pavlopoulos J, Laugier L, Xenos A, Sorensen J, Androutsopoulos I (2022). "From the
  Detection of Toxic Spans in Online Discussions to the Analysis of Toxic-to-Civil Transfer."
  In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics*.

## Selection and layout

* The 200 comments with the lowest `comment_id` among those annotated by exactly three raters (comments
  with more raters were quiz questions).
* `rater` numbers the three raters of each comment (`r1`, `r2`, `r3`) in the order of their annotation
  ids; `worker` is the crowd worker behind them. Raters are exchangeable: the same `r1` is a different
  worker on different comments, as is usual when crowd data are analysed with Fleiss' kappa or
  Krippendorff's alpha.
* One row per span, with character offsets `start` and `end` and the span `type`. A rater who marked no
  span has one row with empty `type`, `start` and `end` (finished, nothing marked).
* `not_toxic` and `all_toxic` are the tick boxes of the annotation interface, copied as they are; they
  are not used by the tests.
* The comment text is not included. It can be joined from `data/comments.csv` of the source repository
  by `comment_id`.

## Reading

```python
import agreemint as am
ag = am.Agreement.read("toxic_spans_sample.csv", am.spans(), item="comment_id", annotator="rater",
                       fields={"entity": (None, "start", "end"), "type": "type"})
```
