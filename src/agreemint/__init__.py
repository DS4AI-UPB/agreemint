"""
agreemint: inter-annotator agreement for structured annotation.

The main entry point is `Agreement`, built from ``{annotator: {item: annotation}}`` and a scheme such
as `aste` or `spans`. Files are read with `read` (or `Agreement.read`), and `peek` shows the structure
of an unknown file. The coefficients are also available as plain functions (`cohen_kappa`,
`krippendorff_alpha`, ...). Use ``help()`` on any of them for details.

Examples
--------
>>> import agreemint as am
>>> a = [(("burgers", 4, 11), ("top-notch", 17, 26), "positive")]
>>> b = [(("burgers", 4, 11), ("top-notch", 17, 26), "negative")]
>>> ag = am.Agreement({"A": {"s1": a}, "B": {"s1": b}}, am.aste())
>>> ag.f1(), ag.pair("A", "B").label_agreement_matched
(1.0, 0.0)
"""
from . import coefficients, colors, errors, io, schemes, text
from .agreement import Agreement
from .coefficients import (bennett_s, cohen_kappa, f1, fleiss_kappa, gwet_ac1, krippendorff_alpha, macro_f1,
                           observed_agreement, scott_pi)
from .colors import reset_colors, set_colors
from .errors import AgreemintError
from .io import peek, read
from .metrics import Metrics, Report
from .schemes import (PRESETS, Scheme, Span, acd, acos, acsa, aope, asqp, aste, atsa, ate, dimasqp, dimasr,
                      dimaste, labels, multilabel, ote, relations, spans, tasd, tuples)
from .version import __version__

__all__ = [
    "Agreement", "Metrics", "Report", "Scheme", "Span", "PRESETS",
    "labels", "multilabel", "spans", "relations", "tuples",
    "acsa", "acd", "atsa", "ate", "ote", "aope", "aste", "tasd", "asqp", "acos",
    "dimasr", "dimaste", "dimasqp",
    "cohen_kappa", "scott_pi", "bennett_s", "gwet_ac1", "fleiss_kappa", "krippendorff_alpha",
    "observed_agreement", "f1", "macro_f1",
    "read", "peek", "set_colors", "reset_colors", "coefficients", "colors", "schemes", "io", "text",
    "errors", "AgreemintError", "__version__",
]
