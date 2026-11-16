"""
agreemint quick start: four simulated annotators label aspect sentiment triplets (ASTE) in 120
restaurant reviews. "lead" is the reference; "ana" is careful; "ion" includes determiners in his
spans ("the pizza"); "eva" starts well but drifts on sentiment labels as she goes.

    python examples/quickstart.py [outdir]   # prints the report; writes audit.html, figures/*.pdf, pilot.csv

The second half shows the options of version 0.1.0: a headline fixed in advance (headline=), F1 for
combinations of fields (combinations=), span normalizers, reading a column under another name (fields=,
--field on the command line), a declared interval scale and relation agreement given the arguments.
"""
import random
import sys
from pathlib import Path

import agreemint as am
from agreemint.cli import main as command_line

ASPECTS = ["pizza", "service", "wine", "staff", "terrace", "pasta", "dessert", "prices", "music", "bread"]
OPINIONS = {"positive": ["great", "excellent", "friendly", "lovely"],
            "negative": ["slow", "cold", "overpriced", "rude"],
            "neutral": ["okay", "average"]}


def make_corpus(n=120, seed=1):
    rng = random.Random(seed)
    items = {}
    for k in range(n):
        text, triplets = "", []
        for j, aspect in enumerate(rng.sample(ASPECTS, rng.choice([1, 2, 2, 3]))):
            pol = rng.choice(["positive", "positive", "negative", "neutral"])
            op = rng.choice(OPINIONS[pol])
            clause = f"the {aspect} was {op}"
            if j:
                text += ", and "
            start = len(text)
            text += clause
            a0 = start + 4
            o0 = a0 + len(aspect) + 5
            triplets.append(((aspect, a0, a0 + len(aspect)), (op, o0, o0 + len(op)), pol))
        items[f"r{k:03d}"] = (text[0].upper() + text[1:] + ".", triplets)
    return items


def annotate(corpus, *, skip=0.0, miss=0.0, flip=0.0, drift=0.0, determiner=0.0, seed=0):
    rng = random.Random(seed)
    out = {}
    for n, (item, (text, gold)) in enumerate(corpus.items()):
        if rng.random() < skip:
            continue
        p_flip = flip + drift * n / len(corpus)
        mine = []
        for (a, a0, a1), (o, o0, o1), pol in gold:
            if rng.random() < miss:
                continue
            if rng.random() < determiner:
                a, a0 = "the " + a, a0 - 4
            if rng.random() < p_flip:
                pol = rng.choice([p for p in OPINIONS if p != pol])
            mine.append(((a, a0, a1), (o, o0, o1), pol))
        out[item] = mine
    return out


def main(outdir="."):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    corpus = make_corpus()
    data = {
        "lead": annotate(corpus, miss=0.02, flip=0.02, seed=1),
        "ana": annotate(corpus, miss=0.05, flip=0.05, seed=2),
        "ion": annotate(corpus, miss=0.05, flip=0.05, determiner=0.45, seed=3),
        "eva": annotate(corpus, miss=0.05, flip=0.03, drift=0.55, skip=0.1, seed=4),
    }
    ag = am.Agreement(data, am.aste())

    print(ag)
    print(f"exact-tuple F1 (headline):       {ag.score():.3f}")
    print(f"detection F1:                    {ag.f1():.3f}")
    print(f"lenient F1:                      {ag.f1(kind='lenient'):.3f}")
    print(f"Cohen's kappa over the union:    {ag.cohen():.3f}")
    print(f"Krippendorff's alpha:            {ag.alpha():.3f}")
    print(f"value-set F1:                    { {k: round(v, 3) for k, v in ag.value_set_f1().items()} }")
    conditional = {k: round(m.conditional_agreement, 3) for k, m in ag.conditional_agreement().items()}
    print(f"conditional agreement:           {conditional}")
    print()
    print(ag.report())
    new_options(data, out)

    ag.audit(out / "audit.html", reference="lead", block_size=20, threshold=0.6, title="ASTE pilot round")
    try:
        paths = ag.figures(out / "figures", reference="lead", block_size=20, threshold=0.6)
        ag.figures(out / "figures", format="png", reference="lead", block_size=20, threshold=0.6,
                   colors=["#264653", "#e76f51", "#2a9d8f"], ramp=(38, 70, 83))
        print(f"\nwrote {len(paths)} PDF figures (and PNG copies) to {out / 'figures'}")
    except ImportError:
        print('(figures skipped: pip install "agreemint[plot]")')


def relations_of(annotation):
    """The triplets as relations from the aspect to the opinion, typed by their sentiment."""
    return [(aspect, "aspect", polarity, opinion, "opinion") for aspect, opinion, polarity in annotation]


def ratings(corpus, *, noise, seed):
    """An overall rating from 1 to 5 for each review: the share of positive triplets, with some noise."""
    rng = random.Random(seed)
    out = {}
    for item, (_, gold) in corpus.items():
        share = sum(p == "positive" for *_, p in gold) / len(gold)
        out[item] = round(min(5.0, max(1.0, 1 + 4 * share + rng.gauss(0, noise))), 1)
    return out


def new_options(data, out):
    print("\n--- new in agreemint 0.1.0 ---")
    lenient = am.Agreement(data, am.aste(headline="lenient_f1"), bootstrap=0)      # fixed before looking
    print(f"headline fixed in advance:       {lenient.scheme.headline} {lenient.score():.3f}")
    groups = [("aspect", "polarity"), ("opinion", "polarity")]
    pairs = am.Agreement(data, am.aste(combinations=groups), bootstrap=0)
    print(f"F1 of combinations of fields:    { {k: round(v, 3) for k, v in pairs.combination_f1().items()} }")
    by_text = am.aste(span_key="text")
    articles = by_text.with_(normalizers=("whitespace", "case", "articles"))     # "the pizza" is "pizza"
    plain, normalized = (am.Agreement(data, s, bootstrap=0).f1("lead", "ion", kind="exact")
                         for s in (by_text, articles))
    print(f"lead vs ion, spans by text:      exact F1 {plain:.3f}, {normalized:.3f} without leading articles")
    path = am.io.write(data, Path(out) / "pilot.csv", am.aste())
    path.write_text(path.read_text().replace(",polarity\n", ",stance\n", 1))    # the polarity under another name
    read = am.Agreement.read(str(path), am.aste(), fields={"polarity": "stance"}, bootstrap=0)
    print(f"read with fields=:               polarity <- {read.summary.fields['polarity']!r}, "
          f"exact F1 {read.score():.3f}")
    command_line(["report", str(path), "--scheme", "aste", "--field", "polarity=stance", "--bootstrap", "0",
                  "--as", "markdown", "--out", str(Path(out) / "pilot.md")])          # the same, on the command line
    corpus = make_corpus()
    scale = am.Agreement({name: ratings(corpus, noise=noise, seed=seed) for name, noise, seed in
                          (("lead", 0.2, 1), ("ana", 0.3, 2), ("ion", 0.5, 3))}, am.labels(level="interval"))
    m = scale.mean_interval(bootstrap=200)
    difference = scale.report(bootstrap=0).mean["mean_absolute_difference"]
    print(f"interval scale (1-5 ratings):    {m.score_metric} {m.score:.3f} [{m.score_ci[0]:.3f}, "
          f"{m.score_ci[1]:.3f}], mean absolute difference {difference:.2f}")
    relations = am.Agreement({name: {i: relations_of(a) for i, a in items.items()} for name, items in data.items()},
                             am.relations(), bootstrap=0)
    r = relations.pair("lead", "ion")
    print(f"relations, lead vs ion:          argument-pair F1 {r.argument_pair_f1:.3f}, relation agreement "
          f"{r.relation_agreement:.3f} on {r.relation_pairs} pairs, {r.pairs_only_one} linked by one only")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
