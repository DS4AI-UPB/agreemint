"""
agreemint quick start: four simulated annotators label aspect sentiment triplets (ASTE) in 120
restaurant reviews. "lead" is the reference; "ana" is careful; "ion" includes determiners in his
spans ("the pizza"); "eva" starts well but drifts on sentiment labels as she goes.

    python examples/quickstart.py [outdir]   # prints the report; writes audit.html and figures/*.pdf
"""
import random
import sys
from pathlib import Path

import agreemint as am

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
    print(f"element F1:                      { {k: round(v, 3) for k, v in ag.element_f1().items()} }")
    print()
    print(ag.report())

    ag.audit(out / "audit.html", reference="lead", block_size=20, threshold=0.6, title="ASTE pilot round")
    try:
        paths = ag.figures(out / "figures", reference="lead", block_size=20, threshold=0.6)
        ag.figures(out / "figures", format="png", reference="lead", block_size=20, threshold=0.6,
                   colors=["#264653", "#e76f51", "#2a9d8f"], ramp=(38, 70, 83))
        print(f"\nwrote {len(paths)} PDF figures (and PNG copies) to {out / 'figures'}")
    except ImportError:
        print('(figures skipped: pip install "agreemint[plot]")')


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
