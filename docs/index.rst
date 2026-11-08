agreemint |release|
===================

**agreemint** computes inter-annotator agreement for structured annotation: spans, relations and
tuples such as aspect sentiment triplets, as well as single and multiple labels per item. Each scheme
reports one headline measure, its task's convention unless you declare another, then a short list of
diagnostics, and every number carries a signature of the settings it was computed with.

Every function and class documented here can also be read from Python with ``help()``, for example
``help(agreemint.Agreement.pair)``.

.. code-block:: python

   import agreemint as am
   ag = am.Agreement(data, am.aste())   # data = {annotator: {item: [tuples]}}
   print(ag.report())                   # the headline first, then the diagnostics, with signatures

.. toctree::
   :maxdepth: 2

   api
