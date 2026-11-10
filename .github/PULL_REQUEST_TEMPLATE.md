<!-- Thank you for contributing. Keep the pull request to one topic; see CONTRIBUTING.md. -->

## What this changes, and why

<!-- A few sentences. Link the issue it closes, if there is one: "Closes #12". -->

## Checklist

- [ ] Tests added or updated: a new coefficient is checked against a published example or another
      implementation; a new reader has a small sample file in `tests/data/formats/`
- [ ] `python -m pytest` and `ruff check .` pass locally
- [ ] The core still depends on NumPy only; other packages are in an optional extra and imported where they are used
- [ ] README and docstrings updated when users will see the change
