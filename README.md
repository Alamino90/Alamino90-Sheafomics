<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark_mode.png">
    <img src="assets/logo.png" alt="SheafOmics logo" width="380">
  </picture>
</p>

# SheafOmics (v1.0.0)

Graph and sheaf Laplacians for **multi-layer gene networks**: build a network or a sheaf from your
data, compute spectral statistics and energies, and compare two conditions with permutation tests,
per-relation FDR-controlled tests, threshold-free density scans, higher-order topology (Betti numbers, Hodge
decomposition, persistent loops) and automatic reports.

> Status: v1.0.0, pre-release of the research software accompanying the paper *Graph and Sheaf Laplacians in Gene Networks*.
> The public API (the names in `sheafomics.__all__` and `sheafomics.viz.__all__`) follows semantic versioning. Validation so far uses
> synthetic data with planted effects; there is no independent real-data validation yet. See *Validation status* and *Limitations*.

## What SheafOmics provides

* **Graph and sheaf Laplacians** for multi-layer gene networks (RNA, protein, copy number, methylation, ...): scalar sheaves with signed
  relations, matrix-valued restriction maps (CCA, regression, Procrustes), three templates and a `Sheaf.add_relation` hook for your own.
* **Two-group comparison** with label-permutation tests of the trace, spectral gap and Frobenius distance, per-relation tests with
  Benjamini-Hochberg q-values, per-sample energies, and centering options that keep the null calibrated under mean and variance changes.
* **Three or more groups**: omnibus test, Holm-adjusted pairwise tests and per-relation range tests (`compare_multi`).
* **Threshold-free analysis and higher-order topology**: density scans, Betti numbers, Hodge decomposition of edge flows, persistent loops.
* **Sheaf cohomology**: global sections, H0 and H1, and H2 from the balanced triangles of relations (2-cells).
* **WGCNA-style baseline and modules**: soft-threshold adjacency, connectivity, topological overlap, module detection, eigengenes,
  module-trait association (a compact numpy implementation, not the R package).
* **Data checks and provenance**: `diagnose` and `sheafomics check`, SHA-256 of every input file and the package versions in every run record.
* **Command line and configs** (JSON or YAML): `example`, `check`, `run`, `scan`, `modules`.
* **`sheafomics.viz`**: an optional, independent visualisation package (Matplotlib and Plotly) with figures for every analysis, a
  one-call report and an interactive multi-layer network.
* **Six executed tutorial notebooks**, example scripts, synthetic simulators with planted effects, and a regression suite with recorded
  reference numbers.

## Install

```bash
pip install -e .              # numpy, scipy, pandas
pip install -e ".[all]"       # + matplotlib and plotly (figures), pyyaml (YAML configs), networkx (layout, from_networkx)
pip install -e ".[viz]"       # only the optional plotting back-ends of sheafomics.viz (matplotlib + plotly)
pip install -e ".[all,dev]"   # + pytest, ruff, build, twine (development)
python -m unittest discover -s tests      # 266 tests (pytest also works); CI runs both, plus ruff
```

## Tutorials

Six executed Jupyter notebooks in `tutorials/` take you from installation to a complete, interpreted analysis: getting started, data
preparation, core analysis, statistical analysis, visualisation and a real-dataset case-study template. They come with example data
(synthetic, planted effects), three example scripts and the notebook builder. Start with `tutorials/README.md`.

## Fastest start: the command line

```bash
sheafomics example demo/                    # writes a synthetic study + config.json (+ config.yaml)
sheafomics check demo/config.json           # validates files, prints sizes
sheafomics run   demo/config.json           # sheaf comparison + report in demo/results/
sheafomics scan  demo/config.json           # threshold-free graph comparison (uses the config's "scan" section)
```

Report folder of `run`: `summary.md`, `stats.csv`, `relations.csv`, `patient_energy.csv`, `figure.png`,
`run.json` (parameters, seed, package versions). `scan` writes `scan_summary.md`, `scan_curves.csv`,
`scan_stats.csv`, `scan.png`.

## Your own data: what to provide

| File | Format | Notes |
|---|---|---|
| one file per layer | CSV/TSV, sample ids in the first column | genes in columns (default), rows, or `auto`; layers may cover different genes |
| samples | CSV/TSV with `id`, `group` (and optional numeric trait columns for `sheafomics modules`) | two groups for `run`/`scan`; `compare_multi` takes any number |
| edges | CSV/TSV with `source`, `target`, `sign` (+1/-1) | prior signs; no self-loops or duplicates; extra columns ignored |

Config (JSON or YAML; relative paths are resolved against the config's folder):

```yaml
data:
  layers: {RNA: rna.csv, PROT: prot.csv, CNV: cnv.csv}
  samples: samples.csv
  genes_in: auto            # columns | rows | auto
  on_missing_node: drop     # error (default) | drop edges that mention genes without data
edges: edges.csv
template: central_dogma     # or signed_coexpression
template_options:
  within: [[CNV, RNA, 1], [METH, RNA, -1], [RNA, PROT, 1]]
  shared: [RNA, PROT]
weights: {rule: abs, corr: pearson, standardise: z}     # rules: abs minmax max robust rank fisher power
compare: {reference: Normal, permutations: 1000, seed: 0, relation_tests: true, center: true}
scan:                       # used by `sheafomics scan` (no template or edge table needed)
  layer: RNA
  densities: [0.02, 0.05, 0.1, 0.2, 0.3]
  metrics: [gap, trace, components]   # also: lambda_max, eigen_ratio, beta1 (observed only, needs loops: true)
  permutations: 200
  center: true              # remove each group's mean before permuting (false = no centering)
output: results
```

## Templates

| Template | What it builds |
|---|---|
| `central_dogma` | variable stalks of the layers each gene has; within-gene links (CNV->RNA +, METH->RNA -, RNA->PROT +) skipped when a layer is absent; between-gene relations on shared layers with prior signs |
| `matrix_maps` | graph-edge maps are **estimated matrix maps** between the layers of two nodes: `method` = `cca` (canonical variates), `regression` (u on v) or `procrustes` (orthogonal rotation); optional `layers`, `n_components`, `ridge`; within-node scalar relations as in `central_dogma`. Edge signs are not used. See below |
| `signed_coexpression` | one layer; edges = strongest pairs by \|corr\| in the pooled data, signs from the data (see the caution in its docstring) |

A template only has to produce a list of **relations** `x[a] ~ sign * x[b]`; add your own with
`Sheaf.add_relation`. Multilayer designs (layers = groups, time points) are `central_dogma` with a custom `within` list.

## Python API (same engine)

```python
from sheafomics import Network, Dataset, central_dogma, compare_groups, write_report

net = Network.from_correlation(X, method="spearman", weights="minmax", density=0.10)  # graph case
print(net.stats())

data = Dataset.from_layers({"RNA": rna, "PROT": prot}, groups=groups)
data, _ = data.standardise()                                   # pooled parameters, shared by both groups
sheaf = central_dogma(data.stalks, [("TP53", "BAX", +1), ("BCL2", "BAX", -1)])
res = compare_groups(sheaf, data, reference="Normal", n_perm=1000)
print(res.summary()); res.significant()                        # BH q < 0.05 relations
write_report(res, sheaf, "results/")
```

## Reproducibility and data checks

`sheafomics check` lists concerns about the data (groups below 20 samples, layers with many missing values, constant
coordinates, prior signs that disagree with the data); the same list is written to `summary.md` under *Data checks* and to
`run.json`, together with the SHA-256 of every input file, so a report can be tied to its exact inputs. A relative `--out`
is relative to the current directory. `python -m sheafomics ...` works.

## Higher-order structure and threshold-free analysis

```python
from sheafomics import (full_weights, threshold_density, clique_complex, betti, hodge_decompose,
                      persistent_l1, spectral_scan, compare_scans)

Wp, tau = threshold_density(full_weights(X_samples_by_genes, "spearman", "abs"), 0.10)  # strongest 10% of pairs
cx = clique_complex(Wp)                 # genes, edges, triangles (2-skeleton of the clique complex)
b0, b1, b2 = betti(cx)                  # components, loops not filled by triangles, hollow shells
parts = hodge_decompose(cx, flow)       # gradient / curl / harmonic parts and energy fractions of an edge flow
pl = persistent_l1(Wp, tau_a=0.6, tau_b=0.4)["beta1"]    # loops present at 0.6 still unfilled at 0.4
scan = compare_scans(X, groups, densities=(0.05, 0.1, 0.2), metrics=("gap", "trace", "components"), n_perm=200)
```
`threshold_density` keeps exactly `round(p x pairs)` edges (pairs with equal weights are cut in pair order, so ties at the
threshold never add edges). `compare_scans` keeps the same number of edges in both groups at every density, summarises each statistic by the
mean absolute gap between the two groups' curves, and tests it by permuting group labels. An edge flow must come from a
*directed* estimator (an undirected correlation is not a flow), oriented from the lower to the higher node index.
`Network.stats(sparse=True)` uses partial eigensolvers (automatic above 1500 nodes). `Dataset.from_anndata` (experimental)
builds a dataset from an AnnData-like object.

## More groups, modules and traits, calibration, 2-cells, examples

* **Three or more groups.** `compare_multi(sheaf, data)`: omnibus test on the mean pairwise Frobenius distance between the group
  Laplacians (labels permuted, sizes preserved), Holm-adjusted pairwise tests, and per-relation tests of the weight range across groups
  (BH q-values). Works for any number of groups >= 2.
* **WGCNA-style summaries** (`sheafomics modules CONFIG` or the API): `detect_modules` (TOM hierarchical clustering or spectral
  clustering; `n_modules` = modules wanted after the size filter), `module_eigengenes`, `module_membership` (kME), `module_trait`
  (eigengene-trait correlations with BH q-values) and `adjusted_rand_index`. Traits are the numeric columns of the samples table plus
  one 0/1 column per group. This is a compact numpy version of the standard recipe: no dynamic tree cut, no module-preservation
  statistics, not the R package.
* **Calibration under variance changes.** `center="standardise"` (config `compare.center`, `scan.center`) removes each group's mean
  *and spread* before the permutation, which keeps the trace, gap and Frobenius tests at their nominal level when one group's
  coordinates are rescaled; `sheafomics check` recommends it when the spreads differ (see the validation table). The default
  is `center=True` (mean only).
* **2-cells.** `sheaf.cohomology(two_cells=True)` adds H2 using the balanced triangles of relations as 2-cells (frustrated triangles
  are counted and skipped; delta1 delta0 = 0 is checked). A balanced loop of three relations is filled, so h1 drops. Scalar sheaves only.
* **Synthetic examples** (`examples/ex1..ex5`, all run in the test suite): three subtypes with different lesions, modules with a
  trait and a dissolving module, direction changes with matrix maps, directed edge flows with a known split, and missing layers and values.
  Simulators: `simulate_apoptosis_subtypes`, `simulate_module_study`, `simulate_edge_flow`.

## Visualisation: `sheafomics.viz`

An independent, optional package draws what the core computes; the core never imports it (checked by a test), and the core modules
are protected by a SHA-256 manifest and a regression test against recorded reference numbers.
Matplotlib and Plotly are optional (tables and statistics work without them; a missing library raises an error with the pip command).

```python
import sheafomics.viz as viz
viz.write_viz_report("figures", result, sheaf, data)        # all applicable figures + index.html
viz.plot_relation_volcano(result)                           # weight change vs q, per relation (Plotly or Matplotlib)
viz.plot_multilayer_network(sheaf, result, q_max=0.05)      # interactive multi-layer network
```

Figures: sheaf design, data overview, relation volcano / weight scatter / ranking, multi-layer network, gene x layer energy, spectra and global
sections, restriction maps and principal angles, density scan with bootstrap CIs, multi-group, modules, WGCNA baseline, Hodge parts.
`python -m sheafomics.viz demo OUTDIR` writes them all on synthetic data; `python -m sheafomics.viz report CONFIG OUTDIR` does it for your own
config. `compare_groups(..., keep_null=True)` keeps the permutation nulls so `plot_permutation_null` can draw them. See `docs/VIZ.md`.

## WGCNA-style baseline

```python
from sheafomics import compare_wgcna, soft_threshold_scan, pick_soft_threshold, topological_overlap

res = compare_wgcna(X, groups, power=None, network_type="unsigned", n_perm=200)   # power picked on the pooled sample
res.stats           # mean connectivity, adjacency distance, TOM distance: difference and permutation p-value
res.significant()   # genes whose connectivity changed (BH q < 0.05); res.power_scan has the scale-free fit per power
```
A compact numpy version of the core WGCNA recipe (soft-threshold adjacency, scale-free fit, connectivity, topological
overlap matrix) so that the sheaf and density-scan results can be put next to a standard co-expression analysis on the same
data: connectivity difference (the analogue of the trace), adjacency and TOM distances (the analogue of the Frobenius
distance) and per-gene connectivity changes (the analogue of the relation table), tested with the same label permutations,
the same centering and the same pair-by-pair handling of missing values. **It is not the WGCNA R package** and has not been
compared with it numerically: there is no module detection (dynamic tree cut), no module preservation statistics, no
consensus networks, only the `min` TOM denominator, and where the R documentation is silent (empty bins in the scale-free
fit, the sign of R^2) the choices are in the docstrings. The comparison with the density scan is in *Validation status*.

## Matrix-valued maps, cohomology and sparse solvers

```python
from sheafomics import matrix_maps, compare_groups
sheaf = matrix_maps(data.stalks, edges, method="cca")          # or "regression", "procrustes"
res = compare_groups(sheaf, data, reference="Normal")           # maps are re-estimated for each group and permutation
print(res.cohomology)                                           # dim H0 (global sections), dim H1
```

*Why matrix maps.* A scalar sheaf compares same-layer coordinates with a sign and a weight, so it cannot see a change in
the **direction** of the relation between two multi-layer nodes (for example the (RNA, protein) vector of gene u being a
rotation of that of gene v, with the rotation flipping in disease). A `MapSheaf` estimates the map itself (CCA directions,
regression matrix or Procrustes rotation) on each fit; the Laplacian still lives on the coordinate space, so Laplacians of
different groups are directly comparable. With one-dimensional blocks all three methods reduce to the scalar relation
(tested). Row weights are the strength of the fit (canonical correlation, multiple correlation, Procrustes strength).
Relation tests then compare these strengths: a pure change of direction at constant strength is seen by the Frobenius
distance, not by the per-relation weight test.

*Cohomology.* `sheaf.cohomology()` returns `h0 = dim ker(delta)` (globally consistent assignments) and
`h1 = rows - rank(delta)`; for a connected signed graph `h0 = 1, h1 = rows - coords + 1` if balanced and `h0 = 0, h1 = rows - coords` if
frustrated. This is the cohomology of the graph sheaf (no 2-cells; `two_cells=True` adds balanced triangles). `global_sections(delta)` returns an orthonormal basis.
`compare_groups` reports it for the pooled sheaf.

*Sparse solvers.* `Sheaf.stats(w, sparse=True)` (automatic above 1500 coordinates) and `compare_groups(..., sparse=True)` use
partial eigensolvers for the gap, largest eigenvalue and kernel dimension (no Kirchhoff index and no stored spectra).

## Statistics

Per group: trace, smallest non-zero eigenvalue (gap), Frobenius distance between group Laplacians, with
permutation p-values (labels shuffled, weights re-estimated, p = (1+k)/(B+1)). Per relation: weight in each
group, sign agreement with the prior, mean energy, and a permutation p-value and Benjamini-Hochberg q-value
for the weight change. Per sample: sheaf energy on the pooled sheaf. `Sheaf.check` and `Sheaf.sign_audit`
give internal consistency checks.

**Mean shifts between groups.** The statistics depend only on within-group correlations, but a
label permutation mixes the two groups' *means* into both permuted groups. That inflates their correlations and, because the
sampling variance of a correlation shrinks as it grows, makes the permutation null too narrow, so a pure difference in
means (typical for disease vs normal) could be reported as a structural difference. `compare_groups` and
`compare_scans` subtract each group's own mean from every coordinate before fitting and permuting (`center=True`, the
default; `center=False` permutes without centering). The observed statistics do not change, only the null does; p-values are
invariant (to floating-point precision) to adding a constant to one group. Per-sample and per-relation *energies* still use the uncentred pooled data,
because a mean shift is a real feature of those quantities. Centering fixes the mean only: a difference in variances is not
removed (see the variance-change row below). Missing values are ignored pair by pair in both the sheaf comparison and the
density scan (a gene with a few missing values keeps its edges; a pair in the scan needs 5 shared observations).

## Validation status

Everything below is synthetic and reproducible with `python validation/run_validation.py` (about 4 minutes on two cores; full
output in `validation/results.md`). Rejection rates are at p < 0.05, so the nominal rate for a true null is
0.05 (binomial sd about 0.02 at 100 seeds, 0.035 at 40, 0.04 at 30). Columns headed *no centering* use `center=False`; columns headed
*centering* use the default (`center=True`).

**Planted-effect study** (7-gene synthetic study; 30 seeds; `--parts E`).

| Check | No centering (`center=False`) | Centering (default) |
|---|---|---|
| Frobenius distance, power at full / half effect, false positives with no effect (m=200, 200 perms) | 1.00 / 0.97 / 0.00 | 1.00 / 0.97 / 0.00 |
| trace difference, power full / half / false positives | 0.43 / 0.03 / 0.07 | 0.40 / 0.03 / 0.07 |
| gap difference, power full / half / false positives | 0.07 / 0.10 / 0.03 | 0.07 / 0.13 / 0.03 |
| relation tests (m=150): 4 of 5 planted relations flagged (q<0.05) | 100% of seeds each | 100% of seeds each |
| relation tests: planted TP53-BAX [RNA] flagged | 10% of seeds | 3% of seeds |
| relation tests: unaltered relations flagged (of 19) | 7.1 on average | 4.8 on average |
| relation tests: discoveries with no effect | 0 in 30 seeds | 0 in 30 seeds |
| density scan (60 genes, 100 samples per group, 100 permutations, 20 seeds), weights \|r\|: null / moderate / strong structural difference | trace area: 0.05 / 1.00 / 1.00; gap area: 0.05 / 0.20 / 0.25; components area: 0.05 / 0.30 / 0.55 | not repeated (a similar design is in the scan-vs-WGCNA table below) |

**Mean-shift null (`--parts A,B`).** Two groups with identical correlation structure, one group's mean shifted
(null study, 60 samples per group, 100 permutations, 100 seeds; density scan, 60 genes, 100 samples per group, 40 seeds).
Centering is the only difference between the rows.

| Shift of group 2 | Sheaf comparison: trace / gap / Frobenius, relations flagged per run (no centering) | same, with centering | Density scan: trace / gap / components area (no centering) | same, with centering |
|---|---|---|---|---|
| 0 sd | 0.00 / 0.03 / 0.00, 0.00 | 0.01 / 0.01 / 0.00, 0.00 | 0.05 / 0.05 / 0.02 | 0.05 / 0.05 / 0.02 |
| 1 sd | 0.08 / 0.09 / 0.09, 0.05 | 0.01 / 0.01 / 0.00, 0.00 | 0.08 / 0.08 / 0.15 | 0.05 / 0.05 / 0.02 |
| 2 sd | 0.10 / 0.07 / 0.23, 0.40 | 0.01 / 0.01 / 0.00, 0.00 | 0.50 / 0.02 / 0.15 | 0.05 / 0.05 / 0.02 |

With centering the results do not depend on the shift at all (identical rows), which is what the construction implies. The
sheaf comparison is conservative with these statistics even without a shift (Frobenius 0.00).

**Variance-change null (`--parts D`).** Same null study, group 2's coordinates rescaled by exp(s z), z ~ N(0,1) per coordinate
(100 seeds); trace / gap / Frobenius, relations flagged per run:

| s | No centering | Centering |
|---|---|---|
| 0.5 | 0.01 / 0.09 / 0.01, 0.00 | 0.01 / 0.05 / 0.01, 0.00 |
| 1.0 | 0.04 / 0.14 / 0.01, 0.00 | 0.06 / 0.11 / 0.01, 0.00 |

Centering does not remove a variance difference. The Frobenius, trace and relation tests stay near nominal; the gap test is
somewhat too liberal (0.11-0.14 at s = 1, nominal 0.05), which is another reason to treat the gap as a weak detector.

**Density scan against the WGCNA-style baseline (`--parts C`).** Same data for both (Pearson correlation, centering on; WGCNA-style
unsigned network with the power fixed at 6; 60 genes in two correlated blocks, 100 samples per group, 100 permutations, 40 seeds).

| Design | Scan: trace / gap / components area | WGCNA-style: mean connectivity / adjacency distance / TOM distance |
|---|---|---|
| no difference | 0.05 / 0.05 / 0.02 | 0.05 / 0.02 / 0.05 |
| mean shift of 2 sd | 0.05 / 0.05 / 0.02 | 0.05 / 0.02 / 0.05 |
| moderate structural change (block loading 1.0 to 0.6) | 1.00 / 0.15 / 0.02 | 1.00 / 1.00 / 1.00 |
| strong structural change (block loading 1.0 to 0) | 1.00 / 0.08 / 0.52 | 1.00 / 1.00 / 1.00 |

Without centering the WGCNA-style statistics were *not* inflated by the 2 sd mean shift in this design (0.02 / 0.00 / 0.00 against 0.05 / 0.02 / 0.05 with
centering), so here centering is not what keeps them valid.

**How to read this.** Use the Frobenius distance and the relation-level table as primary outputs; the trace and
gap are weak detectors in the sheaf comparison. A significant weight change means the *correlation* between two coordinates
changed, which includes secondary effects (for example copy-number events raise mRNA variance, which raises the
mRNA-protein correlation), so it is not proof that the relation itself was perturbed. In the density scan the trace area
(a strength comparison at matched density) is the sensitive statistic and, with centering, is calibrated under the null and
under mean shifts; the gap and component counts have low power. With rank weights the trace is identical by construction. In the
two-block design the distance statistics of the WGCNA-style baseline matched the scan's trace area and were more sensitive than its gap and component areas; this is
one synthetic design with a fixed power, not a benchmark against the WGCNA R package. All of these are small synthetic
designs, not general benchmarks.

**Matrix maps (rotation chain of 6 genes x 2 layers, direction of 2 of 5 relations flips; 100 samples per group,
100 permutations; `validation/run_validation_matrix_maps.py`).** Frobenius test, rejection rate at p < 0.05:

| sheaf | power, direction flips (30 seeds) | false positives, no change (100 seeds) |
|---|---|---|
| scalar same-layer relations | 0.00 | 0.08 |
| `matrix_maps` cca | 1.00 | 0.04 |
| `matrix_maps` regression | 1.00 | 0.03 |
| `matrix_maps` procrustes | 1.00 | 0.05 |

Cohomology of the 7-gene
apoptosis sheaf: 17 coordinates, 24 relations, dim H0 = 1, dim H1 = 8. This is one synthetic design in which the
information is purely directional; with real data the gain depends on whether the layers of a node genuinely vary together.

## Further validation: variance changes, three groups, modules (`validation/run_validation_groups_modules.py`)

| Check | Result |
|---|---|
| variance change (group 2 rescaled by exp(z), 100 seeds): trace / gap / Frobenius rejection, `center=True` | 0.06 / 0.11 / 0.01 |
| same, `center="standardise"` | 0.01 / 0.03 / 0.01 |
| three groups, two planted subtypes: omnibus rejection (30 seeds) | 1.00 |
| three groups, no difference: omnibus rejection (30 seeds) | 0.07 |
| modules: median adjusted Rand index, TOM / spectral (30 studies) | 0.81 / 0.70 |
| trait linked to its module (q < 0.05) / noise trait linked to some module | 1.00 / 0.03 (TOM), 1.00 / 0.07 (spectral) |

In the planted-effect study `standardise` left the global statistics unchanged (trace 0.40, gap 0.07, Frobenius 1.00) and lowered
relation-level recall slightly (about 0.80-0.87 to 0.73-0.80 per planted relation). **All validation so far is synthetic; there is no
independent real-data validation yet.**

## Limitations

- Dense `eigh` in the sheaf comparison: practical up to a few thousand coordinates (160 genes, 10 proteins, 500 samples, 600 edges: about 1 s per 100 permutations). Sparse partial-eigensolver paths exist for `Network.stats`, `Sheaf.stats` and `compare_groups(sparse=True)` (gap, largest eigenvalue and kernel dimension only; no Kirchhoff index or stored spectra).
- Stalks are lists of scalar `(node, layer)` coordinates. Matrix maps are estimated per edge and need at least 10 complete samples and 3x the number of coordinates involved, in every group and every permutation; 2-cells (`two_cells=True`) exist for scalar sheaves only, not for matrix maps.
- Three templates. `run`/`scan` compare two groups (`compare_multi` handles more, without per-pair relation tests). Betti numbers, Hodge decomposition and persistence are implemented for the graph case (clique complex of a thresholded network), not for sheaves; `betti` needs at most 4000 edges and the scan's loop counts are not permutation-tested.
- **`hodge_decompose` memory.** The dense solver needs about `2.1 x 8 x n_tris x n_edges` bytes (2,340 edges / 29,640 triangles: about 1.2 GB) and refuses to run above `max_bytes` (default 2 GB). `solver="auto"` (default) switches to a sparse LSQR solver above about 250 MB; at the 2,340 / 29,640 size it ran in well under a second with no measurable extra memory (peak 133 MB vs 132 MB baseline) and agrees with the dense solver to 1e-6 (tested). `betti` and `persistent_l1` build a dense edges x edges matrix and refuse above `max_edges` (4,000).
- Centering (`center=True`) removes group *mean* differences from the permutation null but not *variance* differences: if one group's coordinates are rescaled (each by exp(z), z ~ N(0,1)), the gap statistic is somewhat too liberal (validation, part D: 0.11 with centering, 0.14 without), while the Frobenius, trace and relation tests were not affected in that check.
- The WGCNA-style baseline is a re-implementation of the core recipe, not the R package (see its section); a head-to-head benchmark against the R package is not done.
- Relation q-values control the false discovery rate across relations, not across analyst choices (rule, threshold).
- Prior signs are the user's responsibility; correlation is not causation.

## Contributing, support and citation

Issues, questions and pull requests are welcome: see `CONTRIBUTING.md` (setup, the rules that keep the core stable, how to report a
problem) and `CODE_OF_CONDUCT.md`. Security reports: `SECURITY.md`. To cite sheafomics use `CITATION.cff` (GitHub shows a "Cite this
repository" button). Release notes are in `CHANGELOG.md`.

## AI assistance

Parts of this repository were developed with the help of an AI assistant (Claude, Anthropic & GPT-6, OpenAI). The disclosure, with what was done
and how the outputs were checked, is in `docs/AI_USAGE.md`.

## License

Apache License 2.0
