"""
The command line: ``agreemint peek``, ``report``, ``audit`` and ``convert``.

The options are the arguments of `agreemint.read` and `Agreement`; ``agreemint <command> --help`` lists them.
Annotations are given as ``name=path`` for one file per annotator, or as paths, a glob pattern or a brat folder.

Examples
--------
::

    agreemint peek export.json
    agreemint report ana=ana.conll ion=ion.conll --scheme spans --as latex
    agreemint audit export.json --preset label_studio --scheme atsa --out audit.html
    agreemint convert ratings.xlsx --scheme atsa --ask --save-layout ratings.json --out ratings.csv
"""
from __future__ import annotations

import argparse
import codecs
import json
import math
import os
import sys
import warnings
from pathlib import Path

from .agreement import DEFAULT_BOOTSTRAP, Agreement
from .audit.page import THEMES
from .bootstrap import CI_METHODS, DEFAULT_CONFIDENCE
from .coefficients import DEGENERATE, LEVELS
from .compare import DEFAULT_SEED, INTERVALS
from .errors import AgreemintError
from .io import ask_layout, guess_layout, load_layout, peek, read, save_layout, write
from .io.collect import DUPLICATE_MODES, MISSING_MODES
from .io.formats import COMPACT_TASKS, DISCONTINUOUS_MODES
from .io.presets import PRESETS as FILE_PRESETS
from .schemes import PRESETS as SCHEMES
from .schemes import labels
from .spans import LENIENT_RULES
from .version import __version__

__all__ = ["main"]

#: What ``agreemint report --as`` writes.
REPORT_FORMATS = ("text", "markdown", "latex", "json", "methods")
#: Schemes with a closed set of labels or categories, given by ``--categories``.
CLOSED_SCHEMES = ("labels", "multilabel", "acsa", "acd")
#: Options that say where the values are; ``convert`` guesses them when none is given.
WHERE_OPTIONS = ("item", "annotator", "units", "fields", "group", "annotator_columns", "tags", "parse", "preset")
USAGE = "%(prog)s file [file ...] [options]"


def _key(text: str):
    return int(text) if text.lstrip("-").isdigit() else text


def _texts(text: str | None) -> list | None:
    return None if text is None else [name.strip() for name in text.split(",") if name.strip()]


def _names(text: str | None) -> list | None:
    return None if text is None else [_key(name) for name in _texts(text)]


def _scale(text: str) -> tuple:
    """The values of --order: numbers when all of them are (``0.5,1,1.5``), as the labels are then read; else text."""
    values = _texts(text)
    try:
        numbers = [float(v) for v in values]
    except ValueError:
        return tuple(values)
    return tuple(int(x) if x.is_integer() else x for x in numbers)


def _field(text: str) -> tuple:
    name, _, path = text.partition("=")
    parts = path.split(",")
    if not name or not path or len(parts) not in (1, 3):
        raise argparse.ArgumentTypeError(f"expected FIELD=PATH or FIELD=TEXT,START,END, got {text!r}")
    return name, tuple(p or None for p in parts) if len(parts) == 3 else path


def _source(args):
    named = [p.partition("=") for p in args.sources if "=" in p and not os.path.exists(p)]
    if not named:
        return args.sources[0] if len(args.sources) == 1 else args.sources
    if len(named) < len(args.sources):
        args.parser.error("give every file as name=path, or none of them")
    return {name: path for name, _, path in named}


def _scheme(args):
    # Category names stay text, as the labels read from files are; the scheme reads them as numbers on a numeric
    # scale.
    categories = _texts(args.categories)
    if categories and args.scheme not in CLOSED_SCHEMES:
        args.parser.error(f"--categories applies only to these schemes: {', '.join(CLOSED_SCHEMES)}")
    if args.scheme == "labels":
        scheme = labels(categories=categories)
    else:
        scheme = SCHEMES[args.scheme](categories) if categories else SCHEMES[args.scheme]()
    if args.order:
        scheme = scheme.with_(level=args.level if args.level != "nominal" else "ordinal", order=_scale(args.order))
    elif args.level != "nominal":
        scheme = scheme.with_(level=args.level)
    if getattr(args, "combinations", None):
        groups = [[f.strip() for f in group.split("+")] for group in _texts(args.combinations)]
        scheme = scheme.with_(combinations=groups)
    if getattr(args, "headline", None):
        scheme = scheme.with_(headline=args.headline)
    return scheme


def _layout(args) -> dict:
    given = {"item": args.item, "annotator": args.annotator, "units": args.units, "group": args.group,
             "fields": dict(args.field) if args.field else None,
             "annotator_columns": _names(args.annotator_columns),
             "tags": tuple(_names(args.tags)) if args.tags else None, "text": args.text, "record": args.record,
             "sheet": args.sheet, "format": args.format, "preset": args.preset, "parse": args.parse,
             "sep": args.sep, "layer": args.layer}
    saved = load_layout(args.layout) if args.layout else {}
    return {**saved, **{k: v for k, v in given.items() if v is not None}}


def _read(args, source, scheme, layout: dict) -> dict:
    return read(source, scheme, missing=args.missing, duplicates=args.duplicates,
                discontinuous=args.discontinuous, **layout)


def _agreement(args) -> Agreement:
    source, scheme = _source(args), _scheme(args)
    ag = Agreement(_read(args, source, scheme, _layout(args)), scheme, degenerate=args.degenerate,
                   bootstrap=args.bootstrap, seed=args.seed, confidence=args.confidence,
                   min_overlap=args.min_overlap, intervals=args.intervals, ci_method=args.ci_method,
                   lenient=args.lenient, min_shared=args.min_shared)
    print(ag.summary, file=sys.stderr)
    return ag


def _emit(text: str, out) -> None:
    if out is None:
        print(text)
        return
    Path(out).write_text(text + "\n", encoding="utf-8")
    print(f"wrote {out}", file=sys.stderr)


def _json_ready(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    return value.item() if hasattr(value, "item") else value


def _peek(args) -> int:
    print(peek(args.source, args.n, format=args.format, record=args.record, sheet=args.sheet))
    return 0


def _report(args) -> int:
    report = _agreement(args).report()
    metrics = _names(args.metrics)
    if args.as_ == "markdown":
        text = report.to_markdown(metrics, digits=args.digits)
    elif args.as_ == "latex":
        text = report.to_latex(metrics, digits=args.digits, caption=args.caption, label=args.label)
    elif args.as_ == "json":
        text = json.dumps(_json_ready(report.to_dict()), indent=2, ensure_ascii=False)
    elif args.as_ == "methods":
        text = report.methods()
    else:
        text = str(report)
    _emit(text, args.out)
    return 0


def _audit(args) -> int:
    path = _agreement(args).audit(args.out, reference=args.reference, block_size=args.block_size,
                                  threshold=args.threshold, title=args.title, theme=args.theme)
    print(f"wrote {path}", file=sys.stderr)
    return 0


def _convert(args) -> int:
    source, scheme, layout = _source(args), _scheme(args), _layout(args)
    where = {"format": args.format, "record": args.record, "sheet": args.sheet}
    if args.ask:
        layout = {**ask_layout(source, scheme, **where), **layout}
    elif not any(k in layout for k in WHERE_OPTIONS):
        guessed = guess_layout(source, scheme, **where)
        print(repr(guessed), file=sys.stderr)
        layout = {**guessed, **layout}
    data = _read(args, source, scheme, layout)
    print(data.summary, file=sys.stderr)
    path = write(data, args.out, scheme)
    if args.save_layout:
        save_layout(layout, args.save_layout)
        print(f"wrote {args.save_layout}", file=sys.stderr)
    print(f"wrote {path}", file=sys.stderr)
    return 0


def _file_options(parser) -> None:
    parser.add_argument("--format", help="file format, when the extension does not say it (also webanno, tuples)")
    parser.add_argument("--record", metavar="PATH", help="path of the records inside a JSON or XML file")
    parser.add_argument("--sheet", type=_key, help="Excel sheet, by name or number")


def _reading_options(parser) -> None:
    parser.add_argument("sources", nargs="+", metavar="file",
                        help="annotation files: name=path for one file per annotator, or paths, a glob pattern "
                             "or a brat folder")
    group = parser.add_argument_group("scheme")
    group.add_argument("--scheme", default="labels", choices=sorted(SCHEMES), metavar="NAME",
                       help=f"annotation scheme (default labels): {', '.join(sorted(SCHEMES))}")
    group.add_argument("--order", metavar="A,B,C", help="labels of an ordered scale, from lowest to highest")
    group.add_argument("--level", choices=LEVELS, default="nominal",
                       help="scale of the labels: nominal (default), ordinal, interval or ratio; interval and ratio "
                            "labels are numbers, and make Krippendorff's alpha the headline")
    group.add_argument("--categories", metavar="A,B,C",
                       help=f"every possible label or category ({', '.join(CLOSED_SCHEMES)})")
    group = parser.add_argument_group("where the values are", "As in agreemint.read: paths are column names, "
                                                              "dotted paths into JSON or XML attributes (@name).")
    group.add_argument("--item", metavar="PATH", help="item id (guessed from common names)")
    group.add_argument("--annotator", metavar="PATH", help="annotator name (guessed from common names)")
    group.add_argument("--units", metavar="PATH", help="list of units inside a record")
    group.add_argument("--field", action="append", type=_field, metavar="FIELD=PATH",
                       help="where a field of the scheme is; a span may be FIELD=TEXT,START,END (repeat it)")
    group.add_argument("--group", metavar="PATH", help="per-annotator blocks inside each record")
    group.add_argument("--annotator-columns", metavar="A,B", help="one column per annotator (wide format)")
    group.add_argument("--text", metavar="PATH", help="item text, to fill in span text from offsets")
    group.add_argument("--tags", metavar="TOKENS,TAGS", help="tokens and BIO tags (paths or CoNLL columns)")
    group.add_argument("--preset", choices=sorted(FILE_PRESETS), metavar="NAME",
                       help=f"a known tool or dataset format: {', '.join(sorted(FILE_PRESETS))}")
    group.add_argument("--parse", choices=("json",) + COMPACT_TASKS, help="how to read a cell holding a whole "
                                                                          "annotation as text")
    group.add_argument("--sep", help="separator of several labels in one cell")
    group.add_argument("--layer", help="span layer of an INCEpTION or WebAnno file, as Layer or Layer|feature")
    group.add_argument("--layout", metavar="FILE", help="a layout saved by convert --save-layout")
    _file_options(group)
    group.add_argument("--missing", choices=MISSING_MODES, default="empty",
                       help="an empty annotation is finished (empty, the default) or not done (skip)")
    group.add_argument("--duplicates", choices=DUPLICATE_MODES, default="merge",
                       help="an item annotated twice by one annotator (default merge)")
    group.add_argument("--discontinuous", choices=DISCONTINUOUS_MODES, default="join",
                       help="a discontinuous brat entity (default join)")


def _measure_options(parser) -> None:
    group = parser.add_argument_group("measures")
    group.add_argument("--combinations", metavar="A+B,C+D",
                       help="report tuple F1 with each group of fields as the identity, such as "
                            "category+polarity,aspect+opinion")
    group.add_argument("--headline", metavar="MEASURE",
                       help="the headline measure, instead of the convention of the scheme (exact_f1, lenient_f1, "
                            "cohen_kappa, krippendorff_alpha, ...); fix it before looking at the results")
    group.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP, metavar="N",
                       help=f"bootstrap resamples for the intervals, 0 for none (default {DEFAULT_BOOTSTRAP})")
    group.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"bootstrap seed (default {DEFAULT_SEED})")
    group.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE,
                       help=f"confidence level of the intervals (default {DEFAULT_CONFIDENCE})")
    group.add_argument("--ci-method", choices=CI_METHODS, default="percentile",
                       help="bootstrap interval (default percentile)")
    group.add_argument("--intervals", choices=INTERVALS, default="headline",
                       help="intervals for the headline measures or for all (default headline)")
    group.add_argument("--degenerate", choices=DEGENERATE, default="nan",
                       help="kappa and alpha with a single category throughout (default nan)")
    group.add_argument("--min-overlap", type=float, default=0.0, metavar="IOU",
                       help="intersection over union that lenient F1 needs (default any overlap)")
    group.add_argument("--min-shared", type=float, default=0.5, metavar="SHARE",
                       help="warn when two annotators share fewer than this share of the items of whichever annotated "
                            "fewer (default 0.5; 0 for no warning)")
    group.add_argument("--lenient", choices=LENIENT_RULES, default="containment",
                       help="lenient F1 for spans without offsets: one contains the other (containment, the default) "
                            "or also overlaps it at an end (overlap); spans found once in the item text use offsets")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agreemint",
                                     description="Inter-annotator agreement for structured annotation.")
    parser.add_argument("--version", action="version", version=f"agreemint {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    sub = commands.add_parser("peek", help="list every path in the first records of a file",
                              description="List every path in the first records of a file, with an example value.")
    sub.add_argument("source", help="the file")
    sub.add_argument("-n", type=int, default=1, help="records to show (default 1)")
    _file_options(sub)
    sub.set_defaults(run=_peek, parser=sub)

    sub = commands.add_parser("report", usage=USAGE, help="agreement for every pair of annotators and the means",
                              description="Agreement for every pair of annotators and the means over pairs.")
    _reading_options(sub)
    _measure_options(sub)
    group = sub.add_argument_group("output")
    group.add_argument("--as", dest="as_", choices=REPORT_FORMATS, default="text",
                       help="text (default), a Markdown or LaTeX table, JSON, or a methods paragraph")
    group.add_argument("--metrics", metavar="A,B", help="the measures in the table (default: the score and the "
                                                        "measures that explain it)")
    group.add_argument("--digits", type=int, default=3, help="decimals in the table (default 3)")
    group.add_argument("--caption", help="caption of the LaTeX table")
    group.add_argument("--label", help="label of the LaTeX table")
    group.add_argument("--out", metavar="FILE", help="write to a file instead of the screen")
    sub.set_defaults(run=_report, parser=sub)

    sub = commands.add_parser("audit", usage=USAGE, help="write the HTML audit page",
                              description="Write a self-contained HTML audit page.")
    _reading_options(sub)
    _measure_options(sub)
    group = sub.add_argument_group("page")
    group.add_argument("--out", metavar="FILE", default="audit.html", help="the page (default audit.html)")
    group.add_argument("--reference", metavar="NAME", help="annotator compared with the others over blocks")
    group.add_argument("--block-size", type=int, metavar="N", help="items per block")
    group.add_argument("--threshold", type=float, help="agreement below which a block is flagged")
    group.add_argument("--title", help="page title")
    group.add_argument("--theme", choices=THEMES, default="light", help="light (default) or dark")
    sub.set_defaults(run=_audit, parser=sub)

    sub = commands.add_parser("convert", usage=USAGE,
                              help="write any file as one row per unit, the format read takes as is",
                              description="Write annotations as one row per unit (CSV, TSV, JSON or JSON Lines), "
                                          "which agreemint reads without options. Without options that say where "
                                          "the values are, the layout is guessed from the first record and shown.")
    _reading_options(sub)
    group = sub.add_argument_group("conversion")
    group.add_argument("--out", metavar="FILE", required=True, help="the file to write")
    group.add_argument("--ask", action="store_true", help="ask where each field is, starting from the guesses")
    group.add_argument("--save-layout", metavar="FILE", help="save the layout for --layout")
    sub.set_defaults(run=_convert, parser=sub)
    return parser


def _show_warning(message, category, filename, lineno, file=None, line=None) -> None:
    print(f"agreemint: warning: {message}", file=sys.stderr)


def _utf8_output() -> None:
    # Output redirected to a file or a pipe on Windows uses the ANSI code page, which cannot write every name or label
    # (ă, ș, CJK, emoji): write UTF-8 instead, as the files that --out writes are.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and codecs.lookup(stream.encoding or "ascii").name != "utf-8":
            stream.reconfigure(encoding="utf-8", errors=stream.errors)


def main(argv: list[str] | None = None) -> int:
    """Run the command line with ``argv`` (by default the arguments of the process) and return the exit code."""
    _utf8_output()
    args = _parser().parse_args(argv)
    with warnings.catch_warnings():
        warnings.showwarning = _show_warning
        try:
            return args.run(args)
        except (AgreemintError, OSError) as e:
            print(f"agreemint: error: {e}", file=sys.stderr)
            return 1
