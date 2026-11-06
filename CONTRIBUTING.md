# Contributing to agreemint

Bug reports, questions, fixes, readers for further annotation tools and new schemes are all welcome.

## Reporting a bug

Open an issue with:

- the versions of agreemint, Python and NumPy:
  `python -c "import sys, numpy, agreemint; print(agreemint.__version__, numpy.__version__, sys.version)"`;
- the scheme you used and a small example that shows the problem, as Python data or a short file;
- what you expected and what you got, with the full error message if there is one.

For a security problem, follow [SECURITY.md](SECURITY.md) instead of opening a public issue.

## Proposing a change

For anything larger than a small fix, such as a new coefficient, scheme preset or file format, open an issue
first so that the design can be agreed before the work starts.

## Setting up

```bash
git clone https://github.com/DS4AI-UPB/agreemint
cd agreemint
python -m pip install -e ".[dev]"
python -m pytest
```

agreemint needs Python 3.11 or later. The test suite also runs the examples in the docstrings, and the `dev`
extra installs scikit-learn, statsmodels and krippendorff, which the coefficients are checked against.

## Pull requests

- Keep each pull request to one topic, and say what it changes and why.
- Add or update tests. A new coefficient is checked against a published example or another implementation; a
  new reader needs a small sample file in `tests/data/formats/`.
- Keep the core dependent on NumPy only. Other packages go into an optional extra and are imported where they
  are used.
- Follow the style of the surrounding code: lines of at most 120 characters, NumPy-style docstrings with an
  example where it helps, and error messages defined in `src/agreemint/errors.py` that say what went wrong and
  how to fix it.
- Update the README and [CHANGELOG.md](CHANGELOG.md) when users will see the change.
- The tests run on GitHub Actions on Linux and Windows for Python 3.11 to 3.14, and must pass before a pull
  request is merged.

## Code of conduct

Everyone who takes part is expected to follow the [code of conduct](CODE_OF_CONDUCT.md).
