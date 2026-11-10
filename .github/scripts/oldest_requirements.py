"""Print the oldest versions that pyproject.toml allows, one requirement per line, so that the CI can check that
the lower bounds are real: ``numpy>=1.23`` becomes ``numpy==1.23.*`` and ``statsmodels>=0.14.0`` becomes
``statsmodels==0.14.0``. Covers the core dependencies and the ``dev`` extra, except pytest."""
import pathlib
import re
import tomllib

project = tomllib.loads((pathlib.Path(__file__).resolve().parents[2] / "pyproject.toml").read_text("utf-8"))["project"]
seen = set()
for requirement in project["dependencies"] + project["optional-dependencies"]["dev"]:
    match = re.fullmatch(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*>=\s*([0-9][0-9.]*)\s*", requirement)
    if match is None or match.group(1).lower().startswith("pytest") or match.group(1).lower() == "ruff":
        continue
    name, lowest = match.groups()
    if name in seen:
        continue
    seen.add(name)
    print(f"{name}=={lowest}" if lowest.count(".") >= 2 else f"{name}=={lowest}.*")
