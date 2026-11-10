"""Check that the version is the same everywhere it is written: pyproject.toml, the package and CITATION.cff.
Exits with 1 and a message when they disagree."""
import pathlib
import re
import sys
import tomllib

root = pathlib.Path(__file__).resolve().parents[2]
found = {
    "pyproject.toml": tomllib.loads((root / "pyproject.toml").read_text("utf-8"))["project"]["version"],
    "src/agreemint/version.py": re.search(r'__version__\s*=\s*"([^"]+)"',
                                          (root / "src/agreemint/version.py").read_text("utf-8")).group(1),
    "CITATION.cff": re.search(r"^version:\s*\"?([^\"\n]+)\"?\s*$",
                              (root / "CITATION.cff").read_text("utf-8"), re.M).group(1),
}
versions = set(found.values())
if len(versions) != 1:
    print("the version differs between files:")
    for name, version in found.items():
        print(f"  {name}: {version}")
    sys.exit(1)
(version,) = versions
print(f"version {version} in pyproject.toml, agreemint.__version__ and CITATION.cff")
