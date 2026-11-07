"""
Every error agreemint raises, with its message.

All errors subclass `AgreemintError` and the matching built-in exception, so they can be caught
either way. The functions below build (but do not raise) an error with a message that names what
went wrong and, where possible, how to fix it; their docstrings show the message, with the parts
that depend on the data in angle brackets.
"""
from __future__ import annotations

PREVIEW = 60


class AgreemintError(Exception):
    """Base class of every error agreemint raises."""
    pass


class OptionError(AgreemintError, ValueError):
    """An argument has a value that is not allowed (also a `ValueError`)."""
    pass


class CoefficientError(AgreemintError, ValueError):
    """A coefficient cannot be computed from the data given (also a `ValueError`)."""
    pass


class SchemeError(AgreemintError, ValueError):
    """A scheme is inconsistent, for example a label that is also an identity field."""
    pass


class SpanError(AgreemintError, ValueError):
    """A span cannot be read or compared (also a `ValueError`)."""
    pass


class AnnotationError(AgreemintError, ValueError):
    """An annotation does not fit the scheme; the message names annotator and item."""
    pass


class ReadError(AgreemintError, ValueError):
    """A file cannot be read as asked; the message lists the paths a record does contain."""
    pass


class ColorError(AgreemintError, ValueError):
    """A color cannot be read (also a `ValueError`)."""
    pass


class InputTypeError(AgreemintError, TypeError):
    """An input has the wrong type (also a `TypeError`)."""
    pass


class UnknownAnnotatorError(AgreemintError, KeyError):
    """An annotator name is not in the data (also a `KeyError`)."""
    pass


class NoMatchingFilesError(AgreemintError, FileNotFoundError):
    """A glob pattern matches no file (also a `FileNotFoundError`)."""
    pass


class MissingDependencyError(AgreemintError, ImportError):
    """An optional dependency is not installed (also an `ImportError`)."""
    pass


def _choices(choices) -> str:
    quoted = [repr(c) for c in choices]
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " or " + quoted[-1]


def _reprs(values) -> list[str]:
    return sorted(map(repr, values))


def invalid_choice(name, value, choices) -> OptionError:
    """OptionError: "<name> must be <choices>, not <value>"."""
    return OptionError(f"{name} must be {_choices(choices)}, not {value!r}")


def out_of_range(name, value, interval) -> OptionError:
    """OptionError: "<name> must be in <interval>, not <value>"."""
    return OptionError(f"{name} must be in {interval}, not {value!r}")


def unknown_name(what, value, known) -> OptionError:
    """OptionError: "unknown <what> <value>; choose from <known>"."""
    return OptionError(f"unknown {what} {value!r}; choose from {_choices(sorted(known))}")


def missing_dependency(feature, install) -> MissingDependencyError:
    """MissingDependencyError: "<feature> needs extra packages: pip install <install>"."""
    return MissingDependencyError(f"{feature} needs extra packages: pip install {install}")


def length_mismatch(n_a, n_b) -> CoefficientError:
    """CoefficientError: "the two label sequences differ in length (<n_a> vs <n_b>)"."""
    return CoefficientError(f"the two label sequences differ in length ({n_a} vs {n_b})")


def labels_not_listed(values) -> CoefficientError:
    """CoefficientError: "labels not in `labels`: <values>"."""
    return CoefficientError(f"labels not in `labels`: {_reprs(values)}")


def unequal_raters() -> CoefficientError:
    """CoefficientError: "Fleiss' kappa needs the same number (>= 2) of ratings on every item"."""
    return CoefficientError("Fleiss' kappa needs the same number (>= 2) of ratings on every item")


def values_not_in_order(values) -> CoefficientError:
    """CoefficientError: "values missing from `order`: <values>"."""
    return CoefficientError(f"values missing from `order`: {_reprs(values)}")


def non_numeric_alpha(level) -> CoefficientError:
    """CoefficientError: "<level> alpha needs numeric values"."""
    return CoefficientError(f"{level} alpha needs numeric values")


def span_without_offsets(text) -> SpanError:
    """SpanError: "span <text> has no offsets (span_key='offsets')"."""
    return SpanError(f"span {text!r} has no offsets (span_key='offsets')")


def span_without_text(start, end) -> SpanError:
    """SpanError: "span <(start, end)> has no text (span_key='text')"."""
    return SpanError(f"span {(start, end)} has no text (span_key='text')")


def unreadable_span(value) -> SpanError:
    """
    SpanError: "cannot read a span from <value>: use text, (start, end), (text, start, end) or a dict with
    text/start/end".
    """
    return SpanError(f"cannot read a span from {value!r}: use text, (start, end), (text, start, end) "
                     f"or a dict with text/start/end")


def half_open_span(raw) -> SpanError:
    """SpanError: "span <raw> has a start without an end (or the reverse)"."""
    return SpanError(f"span {raw!r} has a start without an end (or the reverse)")


def reversed_span(raw) -> SpanError:
    """SpanError: "span <raw> ends before it starts"."""
    return SpanError(f"span {raw!r} ends before it starts")


def mixed_span_modes(field) -> SpanError:
    """
    SpanError: "field <field>: some spans have only offsets and others only text, so they cannot be compared. Give
    every span its text, or every span its offsets.".
    """
    return SpanError(f"field {field!r}: some spans have only offsets and others only text, so they cannot be "
                     f"compared. Give every span its text, or every span its offsets.")


def fields_not_in_scheme(what, names, fields) -> SchemeError:
    """SchemeError: "<what> <names> are not in the scheme's fields <fields>"."""
    return SchemeError(f"{what} {names} are not in the scheme's fields {fields}")


def label_in_identity() -> SchemeError:
    """SchemeError: "the label cannot be part of the identity"."""
    return SchemeError("the label cannot be part of the identity")


def attribute_in_identity(names) -> SchemeError:
    """SchemeError: "fields <names> cannot be both identity fields and attributes"."""
    return SchemeError(f"fields {names} cannot be both identity fields and attributes")


def level_needs_single_label() -> SchemeError:
    """SchemeError: "ordinal/interval/ratio levels need a label field"."""
    return SchemeError("ordinal/interval/ratio levels need a label field")


def categories_need_label() -> SchemeError:
    """SchemeError: "categories need a label field; a presence scheme has no labels to list"."""
    return SchemeError("categories need a label field; a presence scheme has no labels to list")


def bad_rating_field(field) -> SchemeError:
    """SchemeError: "rating field <field> must be a field of the scheme that is not an identity, label, span or
    attribute field"."""
    return SchemeError(f"rating field {field!r} must be a field of the scheme that is not an identity, label, "
                       f"span or attribute field")


def bad_rating_range(value) -> SchemeError:
    """SchemeError: "rating_range must be (low, high) with low < high, not <value>"."""
    return SchemeError(f"rating_range must be (low, high) with low < high, not {value!r}")


def unreadable_rating(value, dims) -> AnnotationError:
    """AnnotationError: "cannot read a rating with dimensions <dims> from <value>; give numbers, a sequence, a
    dict, or a string such as '7.50#6.25'"."""
    return AnnotationError(f"cannot read a rating with dimensions {tuple(dims)} from {value!r}; give numbers, "
                           f"a sequence, a dict, or a string such as '7.50#6.25'")


def bad_single_label_scheme() -> SchemeError:
    """SchemeError: "a single-label scheme has exactly one field, which is its label"."""
    return SchemeError("a single-label scheme has exactly one field, which is its label")


def bad_symmetric_groups() -> SchemeError:
    """SchemeError: "symmetric groups must have equal length and start with a span field"."""
    return SchemeError("symmetric groups must have equal length and start with a span field")


def universe_mismatch(entry, identity) -> SchemeError:
    """SchemeError: "universe entry <entry> does not match identity <identity>"."""
    return SchemeError(f"universe entry {entry!r} does not match identity {identity}")


def bad_scheme_type() -> InputTypeError:
    """InputTypeError: "scheme must be a Scheme, a preset name, or None (single labels)"."""
    return InputTypeError("scheme must be a Scheme, a preset name, or None (single labels)")


def single_label_expected(annotation) -> AnnotationError:
    """
    AnnotationError: "single-label scheme expects one label per item, got <annotation>; use am.multilabel() for
    several labels".
    """
    return AnnotationError(f"single-label scheme expects one label per item, got {annotation!r}; "
                           f"use am.multilabel() for several labels")


def too_many_elements(element, fields) -> AnnotationError:
    """AnnotationError: "<element> has more elements than the fields <fields>"."""
    return AnnotationError(f"{element!r} has more elements than the fields {fields}")


def no_scheme_fields(element, fields) -> AnnotationError:
    """AnnotationError: "<element> has none of the fields <fields>"."""
    return AnnotationError(f"{element!r} has none of the fields {fields}")


def bare_value(scheme, fields, element) -> AnnotationError:
    """
    AnnotationError: "scheme <scheme> has fields <fields>; got the bare value <element>. An item's annotation is a
    list of tuples, e.g. [<fields>]".
    """
    return AnnotationError(f"scheme {scheme!r} has fields {fields}; got the bare value {element!r}. "
                           f"An item's annotation is a list of tuples, e.g. [{tuple(fields)}]")


def annotations_not_mapping(annotator) -> InputTypeError:
    """InputTypeError: "annotations of <annotator> must map item ids to annotations"."""
    return InputTypeError(f"annotations of {annotator!r} must map item ids to annotations")


def in_annotation(annotator, item, error) -> AnnotationError:
    """AnnotationError: "annotator <annotator>, item <item>: <error>"."""
    return AnnotationError(f"annotator {annotator!r}, item {item!r}: {error}")


def duplicate_item(annotator, item) -> AnnotationError:
    """AnnotationError: "annotator <annotator> has item <item> twice"."""
    return AnnotationError(f"annotator {annotator!r} has item {item!r} twice")


def reserved_annotator_name(a, b) -> OptionError:
    """
    OptionError: "annotator names <a> and <b> clash with the keys of disagreements() ('item', 'only_<name>',
    'label_differs'); rename the annotator".
    """
    return OptionError(f"annotator names {a!r} and {b!r} clash with the keys of disagreements() ('item', "
                       f"'only_<name>', 'label_differs'); rename the annotator")


def unknown_annotator(name) -> UnknownAnnotatorError:
    """UnknownAnnotatorError: "unknown annotator: <name>"."""
    return UnknownAnnotatorError(f"unknown annotator: {name!r}")


def one_annotator_given() -> OptionError:
    """OptionError: "give both annotators or neither"."""
    return OptionError("give both annotators or neither")


def too_few_annotators() -> OptionError:
    """OptionError: "agreement needs at least two annotators"."""
    return OptionError("agreement needs at least two annotators")


def metric_not_applicable(key, scheme) -> OptionError:
    """OptionError: "<key> does not apply to scheme <scheme>"."""
    return OptionError(f"{key!r} does not apply to scheme {scheme!r}")


def elements_need_structure() -> OptionError:
    """OptionError: "the scheme has a single label per item; use pairwise() or confusion()"."""
    return OptionError("the scheme has a single label per item; use pairwise() or confusion()")


def unreadable_color(color, named: bool = False) -> ColorError:
    """ColorError: "cannot read the colour <color>: use <forms>"."""
    forms = "hex ('#0e9f75'), RGB ((14, 159, 117)) or 'rgb(14, 159, 117)'" if named \
        else "hex ('#0e9f75') or an RGB tuple ((14, 159, 117))"
    return ColorError(f"cannot read the colour {color!r}: use {forms}")


def channel_too_high(scale, channels) -> ColorError:
    """ColorError: "RGB channel above <scale>: <channels>"."""
    return ColorError(f"RGB channel above {scale}: {channels}")


def negative_channel(color) -> ColorError:
    """ColorError: "negative channel in colour <color>"."""
    return ColorError(f"negative channel in colour {color!r}")


def empty_colors() -> ColorError:
    """ColorError: "colors is empty"."""
    return ColorError("colors is empty")


def short_ramp() -> ColorError:
    """ColorError: "a heatmap ramp needs at least two colours (or give a single colour)"."""
    return ColorError("a heatmap ramp needs at least two colours (or give a single colour)")


def offset_not_number(field, value) -> ReadError:
    """ReadError: "<field>: offset <value> is not a number"."""
    return ReadError(f"{field}: offset {value!r} is not a number")


def offset_not_whole(field, value) -> ReadError:
    """ReadError: "<field>: offset <value> is not a whole number of characters"."""
    return ReadError(f"{field}: offset {value!r} is not a whole number of characters")


def invalid_xml(path, error) -> ReadError:
    """ReadError: "<path>: not valid XML (<error>)"."""
    return ReadError(f"{path}: not valid XML ({error})")


def invalid_json(path, line, error, whole=None) -> ReadError:
    """ReadError: "<path>: not valid JSON (<where>line <line>: <error.msg>)"."""
    where = f"{whole.msg} at line {whole.lineno}, column {whole.colno}; " if whole else ""
    return ReadError(f"{path}: not valid JSON ({where}line {line}: {error.msg})")


def invalid_json_cell(text) -> ReadError:
    """ReadError: "not valid JSON: <text[:PREVIEW]>"."""
    return ReadError(f"not valid JSON: {text[:PREVIEW]!r}")


def not_a_record_list(path, record) -> ReadError:
    """ReadError: "<path>: expected a list of records<hint>"."""
    hint = "" if record else "; use record= to point at it"
    return ReadError(f"{path}: expected a list of records{hint}")


def no_record_reader(path, fmt) -> ReadError:
    """ReadError: "<path>: no record reader for format <fmt>"."""
    return ReadError(f"{path}: no record reader for format {fmt!r}")


def path_not_found(what, path, keys) -> ReadError:
    """ReadError: "<what> <path> not found; the record has: <keys or 'no keys'>"."""
    return ReadError(f"{what} {path!r} not found; the record has: {keys or 'no keys'}")


def unknown_item_field(location, keys) -> ReadError:
    """ReadError: "cannot tell which field identifies the item<location>; pass item=. The records have: <keys>"."""
    return ReadError(f"cannot tell which field identifies the item{location}; pass item=. The records have: {keys}")


def record_without_item(path, location) -> ReadError:
    """ReadError: "a record has no item id at <path><location>"."""
    return ReadError(f"a record has no item id at {path!r}{location}")


def columns_not_found(columns, location, keys) -> ReadError:
    """ReadError: "columns <columns> not found<location>; the records have: <keys>"."""
    return ReadError(f"columns {columns} not found{location}; the records have: {keys}")


def unknown_annotator_field() -> ReadError:
    """ReadError: "cannot tell who annotated; pass annotator= (a column) or {annotator: source}"."""
    return ReadError("cannot tell who annotated; pass annotator= (a column) or {annotator: source}")


def record_without_annotator(path) -> ReadError:
    """ReadError: "a record has no annotator at <path>"."""
    return ReadError(f"a record has no annotator at {path!r}")


def tags_not_found(tags, location) -> ReadError:
    """ReadError: "tags=(<tags[0]>, <tags[1]>) not found in a record<location>"."""
    return ReadError(f"tags=({tags[0]!r}, {tags[1]!r}) not found in a record{location}")


def several_labels(values) -> ReadError:
    """ReadError: "single-label scheme but an item has several labels: <values>"."""
    return ReadError(f"single-label scheme but an item has several labels: {values}")


def item_labelled_twice(annotator, item, first, second) -> ReadError:
    """ReadError: "annotator <annotator> labels item <item> twice (<first> and <second>)"."""
    return ReadError(f"annotator {annotator!r} labels item {item!r} twice ({first!r} and {second!r})")


def unreadable_cell(text, scheme) -> ReadError:
    """
    ReadError: "cannot read <text[:PREVIEW]> as a list of <scheme> tuples; pass parse= (a function, 'json' or a
    compact-format task) or use one row per unit".
    """
    return ReadError(f"cannot read {text[:PREVIEW]!r} as a list of {scheme} tuples; pass parse= "
                     f"(a function, 'json' or a compact-format task) or use one row per unit")


def tokens_tags_mismatch(n_tokens, n_tags) -> ReadError:
    """ReadError: "<n_tokens> tokens but <n_tags> tags"."""
    return ReadError(f"{n_tokens} tokens but {n_tags} tags")


def duplicate_sentence_id(sentence_id) -> ReadError:
    """ReadError: "sentence id <sentence_id> appears twice in the file"."""
    return ReadError(f"sentence id {sentence_id!r} appears twice in the file")


def unreadable_compact_entry(task, entry) -> ReadError:
    """ReadError: "<task>: cannot read <entry>"."""
    return ReadError(f"{task}: cannot read {entry!r}")


def no_ann_files(directory) -> ReadError:
    """ReadError: "<directory>: no .ann files"."""
    return ReadError(f"{directory}: no .ann files")


def bad_brat_line(line) -> ReadError:
    """ReadError: "brat entity without offsets: <line>"."""
    return ReadError(f"brat entity without offsets: {line!r}")


def no_matching_files(pattern) -> NoMatchingFilesError:
    """NoMatchingFilesError: "no files match <pattern>"."""
    return NoMatchingFilesError(f"no files match {pattern!r}")


def bad_source_type() -> InputTypeError:
    """
    InputTypeError: "source must be a path, a glob, a list of paths, {annotator: path}, a DataFrame or a list of
    dicts".
    """
    return InputTypeError("source must be a path, a glob, a list of paths, {annotator: path}, a DataFrame "
                          "or a list of dicts")


def no_annotations() -> ReadError:
    """ReadError: "no annotations found; check item=, annotator= and units= (am.io.peek shows the paths)"."""
    return ReadError("no annotations found; check item=, annotator= and units= (am.io.peek shows the paths)")
