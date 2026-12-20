# sheafomics.viz: architecture and design decisions

Owner / developer: **Alamin Mustafa**, Al-Neelain University, Faculty of Medicine
Alamin900005@gmail.com | ORCID https://orcid.org/0000-0003-1129-6284

This note explains how the visualisation package is organised and why. The user guide is `docs/VIZ.md`.

## Principles

`sheafomics.viz` is an independent, modular package. It reads what the analytical core computes and never changes it. The core
algorithms stay stable and protected; Matplotlib and Plotly are optional; the package integrates with the existing outputs and APIs.
Priorities: reliability, a clean architecture and tests that tie every figure to a core number.

## Decisions

| # | Decision | Why |
|---|----------|-----|
| 1 | The core is protected twice: `tests/core_manifest.json` holds the SHA-256 of every core module (`tests/test_viz_architecture.py`), and `tests/golden_reference.json` holds recorded reference numbers that `tests/test_core_regression.py` recomputes. | Any change to the core is deliberate, and any change in a result is caught. |
| 2 | The core never imports `viz` (AST test). There is no `sheafomics viz` sub-command in the core CLI for that reason; `python -m sheafomics.viz report CONFIG OUTDIR` does the job. | Keeps the dependency direction one-way. |
| 3 | `compare_groups(..., keep_null=True)` is opt-in (the relation null is `n_perm x R`); `viz.plot_permutation_null` re-derives the p-values from it. | Memory cost only when asked; default results and objects are identical. |
| 4 | All access to private core attributes (`_within`, `_edges`) is confined to `viz/_adapters.py` (tested). | One place to fix if core internals change. |
| 5 | Matplotlib and Plotly are imported inside drawing functions only (`viz/_backends.py`); a missing library raises `MissingDependencyError` (an `ImportError`) with the pip command; `backend="auto"` prefers Plotly. | Optional dependencies. |
| 6 | Extras: `plot` (matplotlib>=3.6), `plotly` (plotly>=5.15), `viz` (both); `all` includes both. | Matplotlib 3.6 is the floor for constrained layout and `colormaps`. |
| 7 | The report writers (`write_report`, `write_scan_report`, `write_module_report`) skip their figure, not their tables, when Matplotlib is missing. | Tables, `summary.md` and `run.json` never depend on a plotting library. |
| 8 | The Matplotlib network figure has no x/y axis; legend, colour bar and key sit in a side panel (it cannot overlap the network; tested), gene labels are bold with a halo, and `highlight=` adds a note. Notebook 05 and `visualization_example.py` add a third view focused on the gene with the largest energy change. | Figure and legend must be clearly readable. |
| 9 | `tutorials/` holds the notebooks (`notebooks/`), their sources (`tools/nb_src`) and the builder. ruff excludes `tutorials/notebooks` and `tutorials/tools/nb_src` (notebook cell idioms). | Notebooks are generated, never hand-edited. |

## Layout

```
src/sheafomics/viz/
  __init__.py      public API (eager imports of submodules; no plotting library is imported)
  _backends.py     optional-dependency handling, resolve_backend       _common.py   palette, group resolution, save/close figure
  _adapters.py     the only code that reads private core attributes     _mpl.py      shared Matplotlib heat-map helper (lazy)
  network.py | restriction.py | energy.py | spectral.py | density.py | relations.py | overview.py | multigroup.py | modules.py
  wgcna.py | hodge.py | design.py | interactive.py | null.py
  report.py        write_viz_report -> figures + index.html          __main__.py   python -m sheafomics.viz check|demo|report
tutorials/  notebooks/ (6 executed .ipynb), tools/nb_src (sources) + build_notebooks.py, data/, examples/, outputs/, README, PROJECT_MEMORY
tests/  test_tutorials.py, core_manifest.json, golden_reference.json, golden_inputs.npz, _golden.py, _viz_fixtures.py,
        test_viz_architecture.py, test_viz_integration.py, test_viz_families.py, test_viz_extra.py, test_viz_report.py, test_core_regression.py
docs/VIZ.md   docs/viz/make_gallery.py + gallery/   examples/viz_demo.py   CITATION.cff
```

## Checks

```bash
PYTHONPATH=src python -m pytest -q                       # everything (unittest also works)
PYTHONPATH=src python -m pytest -q tests/test_viz_*.py   # visualisation only
```

The suite also runs in environments without Matplotlib and Plotly (drawing tests skip), with Matplotlib only, and with Plotly only.
