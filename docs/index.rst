agreemint |release|
===================

**agreemint** computes inter-annotator agreement for structured annotation: spans, relations and
tuples such as aspect sentiment triplets, as well as single and multiple labels per item.

Every function and class documented here can also be read from Python with ``help()``, for example
``help(agreemint.Agreement.pair)``.

.. code-block:: python

   import agreemint as am
   ag = am.Agreement(data, am.aste())   # data = {annotator: {item: [tuples]}}
   print(ag.report())

.. toctree::
   :maxdepth: 2

   api
