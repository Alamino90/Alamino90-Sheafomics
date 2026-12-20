# sheafomics.viz: visualisation guide (1.0.0)

`sheafomics.viz` draws what the analytical core computes. It is a separate, optional layer: the core never imports it, and it never
changes a number of the core.

```bash
pip install "sheafomics[viz]"      # Matplotlib + Plotly      ("[plot]": Matplotlib only, "[plotly]": Plotly only)
python -m sheafomics.viz check     # which back-ends are installed
python -m sheafomics.viz demo out  # every figure on synthetic data, with out/index.html
python -m sheafomics.viz report my_config.yaml figs   # the same for your own `sheafomics run` config
```

```python
import sheafomics.viz as viz
res = compare_groups(sheaf, data, reference="Normal", n_perm=1000)     # the usual workflow
viz.write_viz_report("figures", res, sheaf, data)                        # all figures + index.html in one call
viz.plot_relation_volcano(res)                                           # or one figure at a time
```

## Principles

1. **Core protected.** The core never imports `viz`. Every core module is protected by a SHA-256 manifest test, and
   `tests/golden_reference.json` (recorded reference numbers) checks that no result changes.
2. **Optional back-ends.** Matplotlib and Plotly are imported inside drawing functions only. Tables and statistics need neither.
   A missing library raises `viz.MissingDependencyError` (an `ImportError`) naming the pip command. `backend="auto"` uses Plotly
   when installed and falls back to Matplotlib.
3. **Tables before pictures.** Each family has a function that returns the numbers (a dataclass or `DataFrame`), so everything drawn
   can also be exported, tested or plotted with other tools.
4. **One adapter.** Reading private attributes of `Sheaf`/`MapSheaf` is confined to `viz/_adapters.py`.

## What draws what

| Function | Reads | Back-end | Shows |
|----------|-------|----------|-------|
| `plot_data_overview`, `compute_data_overview` | `Dataset` (+ sheaf) | Matplotlib | group sizes, missing values, spread change, `diagnose` notes |
| `plot_sheaf_design`, `sheaf_design_table` | `Sheaf` / `MapSheaf` only | Plotly / Matplotlib | the sheaf's structure: coordinates by layer, within/between relations, negative prior signs |
| `plot_permutation_null`, `permutation_null_table` | `compare_groups(..., keep_null=True)` result | Matplotlib | permutation null histograms with the observed value, p-values re-derived |
| `plot_relation_volcano` | `compare_groups` result | Plotly / Matplotlib | weight change vs -log10 q per relation |
| `plot_weight_scatter` | result | Plotly / Matplotlib | weight in both groups, sign conflicts hollow |
| `plot_relation_ranking`, `rank_relations` | result | Matplotlib | largest energy / weight changes, q stars |
| `plot_multilayer_network`, `build_multilayer_network` | sheaf + result | Plotly / Matplotlib | multi-layer network, gene drop-down (Plotly) |
| `plot_energy_report`, `compute_energy_tables` | sheaf + data (+ result) | Matplotlib; `backend="plotly"` for the gene x layer map and the gene ranking | gene x layer energy, sample x gene energy, gene ranking |
| `plot_spectral_report`, `compute_spectral_tables` | sheaf + data (+ result) | Matplotlib; `backend="plotly"` for the spectra (linear scale) | spectra, eigenmodes, global sections, H0/H1 vs threshold |
| `plot_restriction_maps`, `rank_restriction_edges` | data + `MapSheaf` | Matplotlib | matrix maps per group, difference, principal angles |
| `plot_scan_with_ci`, `bootstrap_scan` | samples x genes table | Matplotlib | density scan with bootstrap CIs, informative density regions |
| `plot_multigroup`, `multigroup_distance_matrix` | `compare_multi` result | Matplotlib | pairwise distances, relation weights per group |
| `plot_modules` | `detect_modules` / `module_eigengenes` / `module_trait` | Matplotlib | module sizes, eigengenes by group, module-trait heat map |
| `plot_wgcna_comparison` | `compare_wgcna` result | Matplotlib | soft-threshold scan, gene connectivity, statistics |
| `plot_hodge`, `hodge_table` | `Complex` + edge flow | Matplotlib | gradient / curl / harmonic parts on the graph |
| `write_viz_report` | result + sheaf + data | both | all of the above that apply, plus `index.html` |

Figures are returned (Matplotlib `Figure` or Plotly `Figure`); `save=` writes them (`.html` for Plotly; other Plotly image formats need
`kaleido`). In loops use `viz.close_figure(fig)` to release Matplotlib figures.

## Gallery

Generated on synthetic data by `docs/viz/make_gallery.py` (all 15 figures are in `docs/viz/gallery/`).

| | | |
|---|---|---|
| ![design](viz/gallery/design.png) | ![network](viz/gallery/network.png) | ![volcano](viz/gallery/relation_volcano.png) |
| sheaf design | multi-layer network | relation volcano |
| ![energy](viz/gallery/energy_gene_layer.png) | ![spectra](viz/gallery/spectra.png) | ![maps](viz/gallery/restriction_maps.png) |
| gene x layer energy | spectra | restriction maps |

## Reading the figures

- **Design** (`plot_sheaf_design`): a check of the configuration before any analysis; node size = number of relations at the coordinate, dashed = negative prior sign.
- **Network** (`plot_multilayer_network`, Matplotlib): no x/y axes; layer colours, edge styles, colour bar and a short key sit in a side panel so nothing covers the network; `highlight="GENE"` keeps one gene's relations at full strength and dims the rest. Thickness = relation strength, colour = weight change (other - reference), dashed = data
  sign disagrees with the prior sign, faded = BH q above `q_max`. Matrix-map edges become one gene-to-gene edge.
- **Energy**: a relation's energy is shared equally by its two endpoints, so unit energies add up to the sample energy that
  `compare_groups` reports (checked at run time). Mann-Whitney p-values are descriptive; the permutation tests remain the inference.
- **Spectral**: dense eigendecomposition (default limit 3000 coordinates). Eigenvectors in a degenerate eigenspace are not unique; the
  overlap in the titles shows which modes are stable across groups.
- **Restriction maps**: maps are compared through the transfer map (invariant to the sign and rotation freedom of canonical vectors) and
  principal angles of the constraint subspaces. Coordinates are z-scored within group by default.
- **Density scan CIs**: bootstrap intervals describe how precisely each curve is estimated; they complement, and do not replace, the
  permutation test of `compare_scans`.
- **Permutation null**: `keep_null=True` stores `n_perm x 3` (and `n_perm x R`) numbers that are computed anyway; the table re-derives every p-value from them, so a mismatch would be visible.
- **Volcano**: permutation q-values have a floor of about 1/(n_perm + 1), so points sit in horizontal rows; raise `n_perm` for finer resolution.
- Plotly pages written with the default `include_plotlyjs="cdn"` need internet access to open; pass `include_plotlyjs="embed"` for a
  stand-alone file.

## Extending

A new figure family is one module in `src/sheafomics/viz/`: import from the core (never the reverse), read private core attributes only
through `_adapters.py`, import Matplotlib/Plotly inside the drawing function (`_backends.require_matplotlib` / `require_plotly`), return
a table object plus a plot function, export it in `__init__.py`, and add a test that checks the figure's numbers against a core output
(see `tests/test_viz_integration.py`). `tests/test_viz_architecture.py` enforces the dependency direction, lazy imports and Python 3.9 syntax.
