# Contributing to sheafomics

Thank you for your interest. sheafomics is research software with one maintainer, so replies are best-effort (usually within a
few days). Bug reports, questions, real-data experience reports and pull requests are all welcome.

## Getting help or reporting a problem

- **Question or "how do I...?"** open a GitHub issue (or Discussion, if enabled) and start with the tutorials in `tutorials/`.
- **Bug**: open an issue and include `sheafomics --version`, your Python / numpy / pandas / scipy versions, the smallest example that
  fails (the synthetic generators `simulate_apoptosis(...)` are ideal) and the `run.json` of the run if you used the command line.
- **Statistical or methodological concern** (a test that looks miscalibrated, a missing adjustment): please open an issue too; these
  are the most valuable reports.

## Development setup

```bash
git clone <your fork>
cd sheafomics
pip install -e ".[all,dev]"        # numpy/scipy/pandas + matplotlib, plotly, pyyaml, networkx + pytest, ruff
python -m pytest -q                # about 100 s; unittest also works: python -m unittest discover -s tests
ruff check .
```

Tests must pass on Python 3.9 to 3.13 (CI runs all of them, plus a job with the oldest dependency versions declared in
`pyproject.toml`, plus jobs without Matplotlib/Plotly).

## Rules that keep the project stable

1. **The analytical core is protected.** `tests/test_viz_architecture.py` checks every core module against a SHA-256 manifest
   (`tests/core_manifest.json`) and `tests/golden_reference.json` pins numerical results. A change to a numerical algorithm needs an
   issue first, a regression test, a regenerated manifest (`python tests/_golden.py manifest tests/core_manifest.json`) and a
   CHANGELOG entry that says why results change.
2. **Visualisation lives in `sheafomics.viz` and never the other way round.** The core must not import `viz`; Matplotlib and Plotly
   are imported inside drawing functions only; private core attributes are read in `viz/_adapters.py` only (all tested).
3. **New figure families** return a table object plus a plot function, are exported in `sheafomics/viz/__init__.py`, and have a test
   that checks the drawn numbers against a core output (see `tests/test_viz_integration.py`).
4. **Tutorials** are generated: edit `tutorials/tools/nb_src/*.py`, then run `python tutorials/tools/build_notebooks.py`
   (`tests/test_tutorials.py` fails if a notebook differs from its source).
5. Keep lines at most 130 characters, add a CHANGELOG entry for user-visible changes, and say in the pull request which tests you ran.

## Citing

See `CITATION.cff`. If you use sheafomics in a study, please also tell us (an issue is fine): research use is what keeps the project alive.
