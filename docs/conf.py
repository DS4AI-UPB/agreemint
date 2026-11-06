"""Sphinx configuration of the agreemint API reference (build: sphinx-build -b html docs docs/_build/html)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import agreemint  # noqa: E402

project = "agreemint"
author = "Ana-Maria Luisa Mocanu, Ciprian-Octavian Truică, Elena-Simona Apostol"
copyright = "2026, " + author
release = agreemint.__version__
version = release

extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode"]
napoleon_numpy_docstring = True
napoleon_google_docstring = False
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {"members": True, "undoc-members": False, "show-inheritance": False}
default_role = "py:obj"
exclude_patterns = ["_build", "img"]
html_theme = "alabaster"
html_static_path = []
