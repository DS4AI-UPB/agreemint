from __future__ import annotations

PREVIEW = 60


class AgreemintError(Exception):
    pass


class OptionError(AgreemintError, ValueError):
    pass


class CoefficientError(AgreemintError, ValueError):
    pass


class SchemeError(AgreemintError, ValueError):
    pass


class SpanError(AgreemintError, ValueError):
    pass


class AnnotationError(AgreemintError, ValueError):
    pass


class ReadError(AgreemintError, ValueError):
    pass


class ColorError(AgreemintError, ValueError):
    pass


class InputTypeError(AgreemintError, TypeError):
    pass


class UnknownAnnotatorError(AgreemintError, KeyError):
    pass


class NoMatchingFilesError(AgreemintError, FileNotFoundError):
    pass


class MissingDependencyError(AgreemintError, ImportError):
    pass


def _choices(choices) -> str:
    quoted = [repr(c) for c in choices]
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " or " + quoted[-1]


def _reprs(values) -> list[str]:
    return sorted(map(repr, values))


def invalid_choice(name, value, choices) -> OptionError:
    return OptionError(f"{name} must be {_choices(choices)}, not {value!r}")


def unknown_name(what, value, known) -> OptionError:
    return OptionError(f"unknown {what} {value!r}; choose from {_choices(sorted(known))}")


def missing_dependency(feature, install) -> MissingDependencyError:
    return MissingDependencyError(f"{feature} needs extra packages: pip install {install}")


def length_mismatch(n_a, n_b) -> CoefficientError:
    return CoefficientError(f"the two label sequences differ in length ({n_a} vs {n_b})")


def labels_not_listed(values) -> CoefficientError:
    return CoefficientError(f"labels not in `labels`: {_reprs(values)}")


def unequal_raters() -> CoefficientError:
    return CoefficientError("Fleiss' kappa needs the same number (>= 2) of ratings on every item")


def values_not_in_order(values) -> CoefficientError:
    return CoefficientError(f"values missing from `order`: {_reprs(values)}")


def non_numeric_alpha(level) -> CoefficientError:
    return CoefficientError(f"{level} alpha needs numeric values")


def span_without_offsets(text) -> SpanError:
    return SpanError(f"span {text!r} has no offsets (span_key='offsets')")


def span_without_text(start, end) -> SpanError:
    return SpanError(f"span {(start, end)} has no text (span_key='text')")


def unreadable_span(value) -> SpanError:
    return SpanError(f"cannot read a span from {value!r}: use text, (start, end), (text, start, end) "
                     f"or a dict with text/start/end")


def half_open_span(raw) -> SpanError:
    return SpanError(f"span {raw!r} has a start without an end (or the reverse)")


def reversed_span(raw) -> SpanError:
    return SpanError(f"span {raw!r} ends before it starts")


def mixed_span_modes(field) -> SpanError:
    return SpanError(f"field {field!r}: some spans have only offsets and others only text, so they cannot be "
                     f"compared. Give every span its text, or every span its offsets.")


def fields_not_in_scheme(what, names, fields) -> SchemeError:
    return SchemeError(f"{what} {names} are not in the scheme's fields {fields}")


def label_in_identity() -> SchemeError:
    return SchemeError("the label cannot be part of the identity")


def level_needs_single_label() -> SchemeError:
    return SchemeError("ordinal/interval/ratio levels are only supported for single-label schemes")


def bad_single_label_scheme() -> SchemeError:
    return SchemeError("a single-label scheme has exactly one field, which is its label")


def bad_symmetric_groups() -> SchemeError:
    return SchemeError("symmetric groups must have equal length and start with a span field")


def universe_mismatch(entry, identity) -> SchemeError:
    return SchemeError(f"universe entry {entry!r} does not match identity {identity}")


def bad_scheme_type() -> InputTypeError:
    return InputTypeError("scheme must be a Scheme, a preset name, or None (single labels)")


def single_label_expected(annotation) -> AnnotationError:
    return AnnotationError(f"single-label scheme expects one label per item, got {annotation!r}; "
                           f"use am.multilabel() for several labels")


def too_many_elements(element, fields) -> AnnotationError:
    return AnnotationError(f"{element!r} has more elements than the fields {fields}")


def no_scheme_fields(element, fields) -> AnnotationError:
    return AnnotationError(f"{element!r} has none of the fields {fields}")


def bare_value(scheme, fields, element) -> AnnotationError:
    return AnnotationError(f"scheme {scheme!r} has fields {fields}; got the bare value {element!r}. "
                           f"An item's annotation is a list of tuples, e.g. [{tuple(fields)}]")


def annotations_not_mapping(annotator) -> InputTypeError:
    return InputTypeError(f"annotations of {annotator!r} must map item ids to annotations")


def in_annotation(annotator, item, error) -> AnnotationError:
    return AnnotationError(f"annotator {annotator!r}, item {item!r}: {error}")


def duplicate_item(annotator, item) -> AnnotationError:
    return AnnotationError(f"annotator {annotator!r} has item {item!r} twice")


def unknown_annotator(name) -> UnknownAnnotatorError:
    return UnknownAnnotatorError(f"unknown annotator: {name!r}")


def one_annotator_given() -> OptionError:
    return OptionError("give both annotators or neither")


def too_few_annotators() -> OptionError:
    return OptionError("agreement needs at least two annotators")


def metric_not_applicable(key, scheme) -> OptionError:
    return OptionError(f"{key!r} does not apply to scheme {scheme!r}")


def elements_need_structure() -> OptionError:
    return OptionError("the scheme has a single label per item; use pairwise() or confusion()")


def unreadable_color(color, named: bool = False) -> ColorError:
    forms = "hex ('#0e9f75'), RGB ((14, 159, 117)) or 'rgb(14, 159, 117)'" if named \
        else "hex ('#0e9f75') or an RGB tuple ((14, 159, 117))"
    return ColorError(f"cannot read the colour {color!r}: use {forms}")


def channel_too_high(scale, channels) -> ColorError:
    return ColorError(f"RGB channel above {scale}: {channels}")


def negative_channel(color) -> ColorError:
    return ColorError(f"negative channel in colour {color!r}")


def empty_colors() -> ColorError:
    return ColorError("colors is empty")


def short_ramp() -> ColorError:
    return ColorError("a heatmap ramp needs at least two colours (or give a single colour)")


def offset_not_number(field, value) -> ReadError:
    return ReadError(f"{field}: offset {value!r} is not a number")


def invalid_xml(path, error) -> ReadError:
    return ReadError(f"{path}: not valid XML ({error})")


def invalid_json(path, line, error, whole=None) -> ReadError:
    where = f"{whole.msg} at line {whole.lineno}, column {whole.colno}; " if whole else ""
    return ReadError(f"{path}: not valid JSON ({where}line {line}: {error.msg})")


def invalid_json_cell(text) -> ReadError:
    return ReadError(f"not valid JSON: {text[:PREVIEW]!r}")


def not_a_record_list(path, record) -> ReadError:
    hint = "" if record else "; use record= to point at it"
    return ReadError(f"{path}: expected a list of records{hint}")


def no_record_reader(path, fmt) -> ReadError:
    return ReadError(f"{path}: no record reader for format {fmt!r}")


def path_not_found(what, path, keys) -> ReadError:
    return ReadError(f"{what} {path!r} not found; the record has: {keys or 'no keys'}")


def unknown_item_field(location, keys) -> ReadError:
    return ReadError(f"cannot tell which field identifies the item{location}; pass item=. The records have: {keys}")


def record_without_item(path, location) -> ReadError:
    return ReadError(f"a record has no item id at {path!r}{location}")


def columns_not_found(columns, location, keys) -> ReadError:
    return ReadError(f"columns {columns} not found{location}; the records have: {keys}")


def unknown_annotator_field() -> ReadError:
    return ReadError("cannot tell who annotated; pass annotator= (a column) or {annotator: source}")


def record_without_annotator(path) -> ReadError:
    return ReadError(f"a record has no annotator at {path!r}")


def tags_not_found(tags, location) -> ReadError:
    return ReadError(f"tags=({tags[0]!r}, {tags[1]!r}) not found in a record{location}")


def several_labels(values) -> ReadError:
    return ReadError(f"single-label scheme but an item has several labels: {values}")


def item_labelled_twice(annotator, item, first, second) -> ReadError:
    return ReadError(f"annotator {annotator!r} labels item {item!r} twice ({first!r} and {second!r})")


def unreadable_cell(text, scheme) -> ReadError:
    return ReadError(f"cannot read {text[:PREVIEW]!r} as a list of {scheme} tuples; pass parse= "
                     f"(a function, 'json' or a compact-format task) or use one row per unit")


def tokens_tags_mismatch(n_tokens, n_tags) -> ReadError:
    return ReadError(f"{n_tokens} tokens but {n_tags} tags")


def duplicate_sentence_id(sentence_id) -> ReadError:
    return ReadError(f"sentence id {sentence_id!r} appears twice in the file")


def unreadable_compact_entry(task, entry) -> ReadError:
    return ReadError(f"{task}: cannot read {entry!r}")


def no_ann_files(directory) -> ReadError:
    return ReadError(f"{directory}: no .ann files")


def bad_brat_line(line) -> ReadError:
    return ReadError(f"brat entity without offsets: {line!r}")


def no_matching_files(pattern) -> NoMatchingFilesError:
    return NoMatchingFilesError(f"no files match {pattern!r}")


def bad_source_type() -> InputTypeError:
    return InputTypeError("source must be a path, a glob, a list of paths, {annotator: path}, a DataFrame "
                          "or a list of dicts")


def no_annotations() -> ReadError:
    return ReadError("no annotations found; check item=, annotator= and units= (am.io.peek shows the paths)")
