# Changelog

## 1.0.0
Initial release (pre-release). The public API (`sheafomics.__all__`, `sheafomics.viz.__all__`) follows semantic versioning. Validation rests on
synthetic data with planted effects (README, *Validation status*); there is no independent real-data validation yet.

**Core: graphs, sheaves and data**
- `Network` (graph Laplacians from correlations, with weight rules `abs`, `minmax`, `max`, `robust`, `rank`, `fisher`, `power`), `Sheaf`
  (scalar sheaves with signed relations between `(node, layer)` coordinates), `MapSheaf` (matrix-valued restriction maps) and `Dataset`
  (multi-layer data, pooled standardisation, `from_layers`, experimental `from_anndata`).
- Templates `central_dogma`, `matrix_maps` (CCA, regression, Procrustes; `sheafomics.maps`) and `signed_coexpression`, a template
  registry (`build_template`) and `Sheaf.add_relation` for your own relations.
- Density thresholds are exact: `Network.from_correlation(density=...)`, `signed_coexpression(density=...)` and `threshold_density` keep the
  requested number of pairs, with weights tied at the cut-off taken in pair order (deterministic).
- Missing values are ignored pair by pair everywhere (`sheafomics.corr.correlation_matrix`, `min_overlap`).
- Synthetic studies with planted effects: `simulate_apoptosis`, `simulate_apoptosis_subtypes`, `simulate_rotation_chain`,
  `simulate_module_study`, `simulate_edge_flow`, `write_example`.

**Statistics**
- `compare_groups`: permutation tests of the trace, spectral gap and Frobenius distance between two groups; per-relation tests with
  Benjamini-Hochberg q-values; per-sample energies; sparse partial eigensolvers (automatic above 1500 coordinates); opt-in
  `keep_null=True` to keep the permutation nulls.
- `center=True` (default), `center="standardise"` or `center=False`: group means (and optionally spreads) are removed before permuting, which
  keeps the tests calibrated under mean shifts and variance changes (README, *Validation status*).
- `compare_multi` for three or more groups: omnibus test, Holm-adjusted pairwise tests, per-relation range tests.
- `compare_scans` / `spectral_scan`: threshold-free density scans with a permutation test on the area between group curves. Every density
  has exactly the requested number of edges (`threshold_density` cuts ties at the threshold in pair order), so groups are compared at equal density.
- WGCNA-style baseline (`compare_wgcna`, `wgcna_adjacency`, `soft_threshold_scan`, `pick_soft_threshold`, `scale_free_fit`,
  `topological_overlap`) and module tools (`detect_modules`, `module_eigengenes`, `module_membership`, `module_trait`,
  `adjusted_rand_index`). A numpy implementation of the core recipe, not the WGCNA R package.

**Topology and cohomology**
- `clique_complex`, `betti`, Hodge Laplacians and `hodge_decompose` (dense and sparse LSQR solvers with a memory guard), persistent loops
  (`persistent_l1`).
- `cohomology`, `Sheaf.cohomology`, `global_sections`, and H2 from the balanced triangles of relations (`two_cells=True`, `cellular_cohomology`).

**Command line, configuration and reports**
- `sheafomics example | check | run | scan | modules` and `python -m sheafomics`; JSON or YAML configs with file readers that detect the
  orientation of each table.
- `diagnose` and `sheafomics check`: data-quality concerns (small groups, missing values, constant coordinates, prior-sign conflicts,
  differing spreads), also written to every report.
- Report writers (`write_report`, `write_scan_report`, `write_module_report`): Markdown summary, CSV tables, figure and `run.json` with the
  parameters, seed, package versions and the SHA-256 of every input file. They do not need Matplotlib: without it the tables, summary and
  run record are written and the summary says that the figure was not drawn.

**Visualisation (`sheafomics.viz`, optional and independent of the core)**
- Matplotlib and Plotly are optional (`pip install "sheafomics[viz]"`, `[plot]` or `[plotly]`); `MissingDependencyError` names the pip
  command; `backend="auto"` prefers Plotly and falls back to Matplotlib. The core never imports `viz`.
- Figures: interactive multi-layer network, sheaf design diagram, data overview, relation volcano / weight scatter / ranking, gene x layer
  energy and gene ranking, spectra / eigenmodes / global sections / H0-H1 curves, restriction maps with principal angles, density scans with
  bootstrap confidence intervals, multi-group, modules, WGCNA baseline, Hodge parts and permutation nulls.
- `write_viz_report(outdir, result, sheaf, data)` writes every applicable figure plus `index.html`;
  `python -m sheafomics.viz check | demo | report`; gallery in `docs/viz/gallery` (`make_gallery.py`); guide in `docs/VIZ.md`.
- The Matplotlib network figure has no axes; legend, colour bar and a short key sit in a side panel so they never cover the network.

**Tutorials and examples**
- `tutorials/`: six executed Jupyter notebooks (getting started, data preparation, core analysis, statistical analysis, visualisation,
  real-dataset case-study template), example data, three example scripts and the notebook builder (`tutorials/tools/build_notebooks.py`;
  notebooks are generated from `tools/nb_src/*.py`). `examples/` holds five worked examples (`ex1`-`ex5`), a synthetic demo, a template for your own data and a visualisation demo.

**Quality**
- 266 automated tests (unittest and pytest). Regression tests recompute recorded reference numbers (`tests/golden_reference.json`)
  and check every core module against a SHA-256 manifest (`tests/core_manifest.json`); `tests/test_tutorials.py` checks that the notebooks are
  executed, equal to their sources and use only existing API names; `tests/test_repo_files.py` checks versions and repository files.
- CI (GitHub Actions): ruff; Python 3.9 to 3.13; the oldest declared dependencies; jobs without Matplotlib and Plotly and with Matplotlib
  only; a tutorials job; wheel build and clean-install check. A release workflow builds the package and creates the GitHub release.
- Repository files: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, issue and pull-request templates, `CITATION.cff`,
  `docs/AI_USAGE.md`.
