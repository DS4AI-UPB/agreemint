API reference
=============

Agreement
---------

.. autoclass:: agreemint.Agreement
   :members:

.. autoclass:: agreemint.Metrics

.. autoclass:: agreemint.Report
   :members: scheme, headline, measures, field_measures, fields, signature, to_dict, to_frame, table, field_table,
             label_table, to_markdown, to_latex, methods

Signatures and the read summary
-------------------------------

.. automodule:: agreemint.signature
   :no-members:

.. autofunction:: agreemint.signature.signature

.. autoclass:: agreemint.summary.ReadSummary

.. autoclass:: agreemint.io.Annotations

Matched units
-------------

.. automodule:: agreemint.matching
   :no-members:

Schemes
-------

.. automodule:: agreemint.schemes
   :no-members:

.. autoclass:: agreemint.schemes.Scheme
   :members: with_, presence, closed, default_headline, headline_choices, diagnostics, span_identity,
             value_set_fields, conditional_fields, normalizer_names, normalize_text, resolve_keys, is_directed

.. autofunction:: agreemint.schemes.labels

.. autofunction:: agreemint.schemes.multilabel

.. autofunction:: agreemint.schemes.spans

.. autofunction:: agreemint.schemes.relations

.. autofunction:: agreemint.schemes.tuples

.. autofunction:: agreemint.schemes.acsa

.. autofunction:: agreemint.schemes.acd

.. autofunction:: agreemint.schemes.atsa

.. autofunction:: agreemint.schemes.ate

.. autofunction:: agreemint.schemes.ote

.. autofunction:: agreemint.schemes.aope

.. autofunction:: agreemint.schemes.aste

.. autofunction:: agreemint.schemes.tasd

.. autofunction:: agreemint.schemes.asqp

.. autofunction:: agreemint.schemes.dimasr

.. autofunction:: agreemint.schemes.dimaste

.. autofunction:: agreemint.schemes.dimasqp

.. autoclass:: agreemint.spans.Span
   :members: has_offsets, variants, key, overlaps

Finding spans in the item text
------------------------------

.. automodule:: agreemint.text
   :no-members:

.. autofunction:: agreemint.text.anchor

.. autofunction:: agreemint.text.occurrences

.. autofunction:: agreemint.text.align_tokens

.. autofunction:: agreemint.text.token_span

Reading files
-------------

.. autofunction:: agreemint.read

.. autofunction:: agreemint.peek

.. autofunction:: agreemint.io.bio_to_spans

.. autofunction:: agreemint.io.formats.read_acos_tsv

.. autofunction:: agreemint.io.formats.read_xmi

.. autofunction:: agreemint.io.formats.read_brat

.. autofunction:: agreemint.io.parse_compact

.. automodule:: agreemint.io.presets
   :no-members:

.. automodule:: agreemint.io.layout
   :no-members:

.. autofunction:: agreemint.io.guess_layout

.. autofunction:: agreemint.io.ask_layout

.. autofunction:: agreemint.io.save_layout

.. autofunction:: agreemint.io.load_layout

.. autofunction:: agreemint.io.write

Coefficients
------------

.. automodule:: agreemint.coefficients
   :no-members:

.. autofunction:: agreemint.coefficients.cohen_kappa

.. autofunction:: agreemint.coefficients.scott_pi

.. autofunction:: agreemint.coefficients.bennett_s

.. autofunction:: agreemint.coefficients.gwet_ac1

.. autofunction:: agreemint.coefficients.fleiss_kappa

.. autofunction:: agreemint.coefficients.krippendorff_alpha

.. autofunction:: agreemint.coefficients.observed_agreement

.. autofunction:: agreemint.coefficients.f1

.. autofunction:: agreemint.coefficients.macro_f1

.. autofunction:: agreemint.coefficients.confusion_matrix

Bootstrap intervals
-------------------

.. automodule:: agreemint.bootstrap
   :no-members:

.. autofunction:: agreemint.bootstrap.interval

.. autofunction:: agreemint.bootstrap.kappa_samples

.. autofunction:: agreemint.bootstrap.f1_samples

.. autofunction:: agreemint.bootstrap.item_samples

.. autofunction:: agreemint.bootstrap.pair_mean_samples

Figures and colors
------------------

.. automodule:: agreemint.plot
   :no-members:

.. autofunction:: agreemint.plot.pairwise

.. autofunction:: agreemint.plot.confusion

.. autofunction:: agreemint.plot.elements

.. autofunction:: agreemint.plot.blocks

.. autofunction:: agreemint.plot.figures

.. automodule:: agreemint.colors
   :no-members:

.. autofunction:: agreemint.colors.set_colors

.. autofunction:: agreemint.colors.reset_colors

.. autofunction:: agreemint.colors.palette

.. autofunction:: agreemint.colors.ramp

.. autofunction:: agreemint.colors.to_hex

Command line
------------

.. automodule:: agreemint.cli
   :no-members:

Errors
------

.. automodule:: agreemint.errors
   :no-members:

.. autoexception:: agreemint.errors.AgreemintError

.. autoexception:: agreemint.errors.OptionError

.. autoexception:: agreemint.errors.CoefficientError

.. autoexception:: agreemint.errors.SchemeError

.. autoexception:: agreemint.errors.SpanError

.. autoexception:: agreemint.errors.AnnotationError

.. autoexception:: agreemint.errors.ReadError

.. autoexception:: agreemint.errors.ColorError

.. autoexception:: agreemint.errors.InputTypeError

.. autoexception:: agreemint.errors.UnknownAnnotatorError

.. autoexception:: agreemint.errors.NoMatchingFilesError

.. autoexception:: agreemint.errors.MissingDependencyError
