# %% [markdown]
# # Tutorial 05 — Visualization
#
# **Time:** about 20 minutes  |  **Data:** `data/apoptosis_demo`, `data/subtypes_demo`, `data/module_demo` (synthetic)
# |  **Level:** intermediate
#
# `sheafomics.viz` is an optional, independent layer that **only reads** results of the core. Every figure is a real call on real
# (synthetic) results — nothing is mocked. The tour:
#
# | Section | Figures |
# |---|---|
# | 1 | choosing a back-end, saving figures |
# | 2 | sheaf design, **multi-layer network** and its gene-focus view |
# | 3 | **relation volcano**, **weight scatter**, relation ranking |
# | 4 | data overview |
# | 5 | **energy** (gene × layer, sample × gene, group, ranking) |
# | 6 | **spectra**, eigenvectors, global sections, cohomology |
# | 7 | **multigroup** comparison |
# | 8 | **module** visualisation and the **WGCNA-style baseline** |
# | 9 | **Hodge decomposition** of an edge flow |
# | 10 | a complete visual **report** (`write_viz_report`) and export |
#
# All figures are drawn with Matplotlib so that they also work on a server. If Plotly is installed, several functions can
# return interactive versions (`backend="plotly"` or the default `"auto"`).

# %%
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import sheafomics
import sheafomics.viz as viz
from sheafomics import (Dataset, adjusted_rand_index, central_dogma, compare_groups, compare_multi, compare_wgcna,
                      detect_modules, hodge_decompose, module_eigengenes, module_trait, betti, simulate_edge_flow)
from sheafomics.io import load_edges, load_groups, load_layers

pd.set_option("display.precision", 3)
pd.set_option("display.width", 130)
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False})
ROOT = Path("..") if Path("../data").exists() else Path(".")
OUT = ROOT / "outputs" / "05_figures"
OUT.mkdir(parents=True, exist_ok=True)

D = ROOT / "data" / "apoptosis_demo"
edges = load_edges(D / "edges.csv", require_sign=True)
layers = load_layers({"RNA": "rna.csv", "PROT": "prot.csv", "CNV": "cnv.csv", "METH": "meth.csv"},
                     genes_in="auto", known=set(edges.source) | set(edges.target), base=D)
data, _ = Dataset.from_layers(layers, groups=load_groups(D / "samples.csv")).standardise()
sheaf = central_dogma(data.stalks, list(zip(edges.source, edges.target, edges.sign)))
result = compare_groups(sheaf, data, reference="Normal", n_perm=500, seed=0)      # the object every figure reads
print("back-ends installed:", viz.available_backends())
print(result.stats[["statistic", "p"]].round(4).to_string(index=False))

# %% [markdown]
# ## 1. Back-ends and saving
#
# * Most functions return a **Matplotlib `Figure`** (or a Plotly figure when `backend="plotly"`).
# * Every function that draws has an optional `save="path.png"` argument; `viz.save_figure(fig, path, dpi=300)` saves any figure
#   (`.png`, `.pdf`, `.svg`; Plotly figures save as `.html`).
# * Colours follow the colour-blind safe Okabe–Ito palette: reference group **blue** (`viz.C_REF`), other group **vermillion**
#   (`viz.C_OTH`).
# * Tables never need a plotting library: `viz.rank_relations`, `viz.compute_energy_tables`, `viz.compute_spectral_tables`.

# %%
print("reference colour:", viz.C_REF, "| other colour:", viz.C_OTH)
print("layer colours   :", viz.LAYER_COLORS[:4])
viz.rank_relations(result, by="E_diff", top=5)[["label", "w_ref", "w_other", "w_diff", "E_diff", "q_w"]]

# %% [markdown]
# ## 2. The sheaf and the multi-layer network
#
# **Design** — what the model contains: layers as colours, within-gene relations (green), between-gene relations (blue),
# dashed = negative prior sign.

# %%
fig = viz.plot_sheaf_design(sheaf, backend="matplotlib")
plt.show()

# %% [markdown]
# **Multi-layer network** — the same graph, now carrying the *result*: node size = energy, edge colour/width = weight change
# between groups, and with `q_max` only relations that pass the BH threshold are emphasised. The network has **no x or y
# axis** (it is a graph, not a coordinate plot); the layer colours, the edge styles, the colour bar and a short key sit in a
# side panel so that nothing is drawn on top of the network.

# %%
fig = viz.plot_multilayer_network(sheaf, result, backend="matplotlib", q_max=0.05)
plt.show()

# %% [markdown]
# **Third view — focus on one gene.** Same colours and encodings, but `highlight=` keeps the relations of one gene at full
# strength and dims all others, so the eye goes where the energy changed most. The gene is taken from the energy ranking
# (a table, so no plotting library is needed to find it). The figure is also saved at 200 dpi for a manuscript.

# %%
top_gene = viz.compute_energy_tables(sheaf, data, result).gene_ranking.index[0]
print("gene with the largest energy change:", top_gene)
fig = viz.plot_multilayer_network(sheaf, result, backend="matplotlib", q_max=0.05, highlight=top_gene,
                                  title=f"Focus on {top_gene}: {result.other} vs {result.reference}")
plt.show()
viz.save_figure(fig, OUT / "network_focus.png", dpi=200)

# %% [markdown]
# The nodes that grow and the strongly coloured edges are where the two groups differ. The same function with
# `backend="plotly"` gives an interactive version (hover, gene dropdown) saved as HTML.

# %%
if viz.has_plotly():
    figi = viz.plot_multilayer_network(sheaf, result, backend="plotly", q_max=0.05)
    viz.save_figure(figi, OUT / "network_interactive.html")
    print("interactive network saved")
else:
    print("Plotly is not installed in this environment: the interactive version is skipped "
          "(pip install 'sheafomics[plotly]' to enable it).")

# %% [markdown]
# ## 3. Relation-level results
#
# **Volcano:** each point is a relation; x = change of weight, y = $-\log_{10}q$. Orange points pass the q threshold.

# %%
fig = viz.plot_relation_volcano(result, q=0.05, backend="matplotlib", label_top=6)
plt.show()

# %% [markdown]
# **Weight scatter:** weight in the reference group (x) against weight in the other group (y). Points off the diagonal
# changed; points far from it and coloured are significant.

# %%
fig = viz.plot_weight_scatter(result, q=0.05, backend="matplotlib", label_top=6)
plt.show()

# %% [markdown]
# **Ranking:** the relations with the largest energy increase (or any column, `by=...`), flagged where significant.

# %%
fig = viz.plot_relation_ranking(result, top=12, by="E_diff", q=0.05)
plt.show()

# %% [markdown]
# ## 4. Data overview
#
# A one-page picture of the *input*: samples per group, missingness per layer/gene, and the data checks of Tutorial 02.
# Draw it before any test; it often explains surprising results.

# %%
overview = viz.compute_data_overview(data, sheaf)
fig = viz.plot_data_overview(overview, sheaf)
plt.show()

# %% [markdown]
# ## 5. Energy
#
# Energy shows *where* the sheaf is violated. `compute_energy_tables` collects everything; the plotting functions read it.

# %%
t_energy = viz.compute_energy_tables(sheaf, data, result)
fig = viz.plot_gene_layer_energy(t_energy)
plt.show()

# %% [markdown]
# Left/middle: mean energy of each gene × layer in the two groups; right: the difference (Disease − Normal). Grey cells are
# layers that do not exist for a gene.

# %%
fig = viz.plot_group_energy(t_energy)
plt.show()

# %%
fig = viz.plot_sample_gene_energy(t_energy)
plt.show()

# %% [markdown]
# Sample × gene heat-map: every row is a sample; vertical stripes are genes that violate the relations in many samples, a
# single bright row is an outlier sample.

# %%
fig = viz.plot_gene_ranking(t_energy)
plt.show()

# %% [markdown]
# ## 6. Spectra, global sections, cohomology

# %%
t_spec = viz.compute_spectral_tables(sheaf, data, result)
fig = viz.plot_spectra(t_spec)
plt.show()

# %%
fig = viz.plot_eigenvectors(t_spec, n_modes=3)
plt.show()

# %% [markdown]
# Eigenvectors are the collective modes of the sheaf; those with the smallest non-zero eigenvalue are the *softest*
# (cheapest) ways to deform the system and highlight which coordinates move together. Global sections and cohomology
# dimensions were explained in Tutorial 03.

# %%
fig = viz.plot_cohomology(t_spec)
plt.show()

# %% [markdown]
# ## 7. Multigroup comparison
#
# For three or more groups: the matrix of pairwise Frobenius distances (with Holm-adjusted *p*) and the relations whose weight
# varies most across groups.

# %%
S = ROOT / "data" / "subtypes_demo"
flat = pd.read_csv(S / "expression_all_layers.csv", index_col=0)
flat.columns = pd.MultiIndex.from_tuples([tuple(c.split("|")) for c in flat.columns])
sub_data, _ = Dataset(flat, load_groups(S / "samples.csv")).standardise()
sub_edges = load_edges(S / "edges.csv", require_sign=True)
sub_sheaf = central_dogma(sub_data.stalks, list(zip(sub_edges.source, sub_edges.target, sub_edges.sign)))
mres = compare_multi(sub_sheaf, sub_data, n_perm=500, seed=0)
viz.multigroup_distance_matrix(mres).round(2)

# %%
fig = viz.plot_multigroup(mres, top=10)
plt.show()

# %% [markdown]
# ## 8. Modules and the WGCNA-style baseline
#
# Single-layer expression (`data/module_demo`): detect co-expression modules (TOM hierarchical clustering), summarise each
# by its **eigengene**, and correlate eigengenes with traits and groups.

# %%
M_ = ROOT / "data" / "module_demo"
X = pd.read_csv(M_ / "expression.csv", index_col=0)
traits = pd.read_csv(M_ / "traits.csv", index_col=0)
groups = pd.read_csv(M_ / "groups.csv", index_col=0)["group"]
labels = detect_modules(X, method="tom", n_modules=3, seed=0)
eig = module_eigengenes(X, labels)
trait_tab = module_trait(eig, pd.concat([traits, pd.get_dummies(groups).astype(float)], axis=1))
truth = pd.read_csv(M_ / "true_modules.csv", index_col=0)["true_module"]
print("genes per module (0 = unassigned):", labels.value_counts().sort_index().to_dict())
print("adjusted Rand index against the simulated truth: %.2f (1 = perfect; the 15 background genes have no module)"
      % adjusted_rand_index(truth.loc[X.columns], labels.loc[X.columns]))
trait_tab[trait_tab["q"] < 0.05].round(4)

# %%
fig = viz.plot_modules(labels, eig, groups=groups, traits=traits, module_trait_table=trait_tab)
plt.show()

# %% [markdown]
# **WGCNA-style baseline.** `compare_wgcna` is a compact numpy re-implementation of the core WGCNA recipe (soft-threshold
# adjacency, scale-free fit, connectivity, topological overlap) tested with the same label permutations. **It is not the
# WGCNA R package.** `plot_wgcna_comparison` shows the scale-free fit used to pick the power, the global statistics with
# their permutation p-values, and the genes whose connectivity changed.

# %%
w = compare_wgcna(X, groups, power=None, network_type="unsigned", n_perm=200, seed=0, reference="Normal")
print("soft-threshold power picked:", w.power)
w.stats.round(4)

# %%
fig = viz.plot_wgcna_comparison(w, q=0.05)
plt.show()

# %% [markdown]
# **Reading it honestly.** In this synthetic dataset one module dissolves in *Disease* (known by construction). The *global*
# WGCNA-style tests are not significant, whereas the gene-level connectivity table is informative. The global result also
# depends on the soft-threshold power, which is an analyst choice (Tutorial 04, pitfalls). Both facts can be checked:

# %%
sig = w.significant()
print(f"{len(sig)} genes with a significant connectivity change (BH q < 0.05); true module of these genes:",
      truth.loc[sig["gene"]].value_counts().to_dict())
rows = []
for pw in (6, 10, None):
    r_ = compare_wgcna(X, groups, power=pw, n_perm=200, seed=0, reference="Normal")
    st = r_.stats.set_index("statistic")["p"]
    rows.append({"power": "auto -> %g" % r_.power if pw is None else pw, "mean connectivity p": st.iloc[0],
                 "adjacency distance p": st.iloc[1], "TOM distance p": st.iloc[2], "genes flagged": len(r_.significant())})
pd.DataFrame(rows).set_index("power")

# %% [markdown]
# The genes flagged by the connectivity test are the members of the dissolving module, but none of the three global tests
# reaches p < 0.05 at any of the powers tried. The density scan of Tutorial 04, which needs no power, did detect the change
# (trace area). Tutorial 06 puts the two approaches side by side on one dataset.

# %% [markdown]
# ## 9. Hodge decomposition of an edge flow
#
# If you have a *directed* quantity on edges (a flow: e.g. an estimated regulation strength oriented from the lower to the
# higher node index) its energy can be split into a **gradient** part (flows from sources to sinks), a **curl** part
# (circulation around filled triangles) and a **harmonic** part (circulation around unfilled loops). This is implemented for
# the clique complex of a thresholded graph. Here a flow with a *known* split is simulated, so we can check the recovery.

# %%
cx, flow, truth = simulate_edge_flow(n=14, seed=1)
print(f"genes {cx.n}, edges {cx.n_edges}, triangles {cx.n_tris}, Betti numbers (b0, b1, b2) = {betti(cx)}")
rec = hodge_decompose(cx, flow)["fractions"]
pd.DataFrame({"true share": truth, "recovered": rec}).round(3)

# %%
fig = viz.plot_hodge(cx, flow)
plt.show()

# %% [markdown]
# ## 10. A complete visual report in one call
#
# `write_viz_report(outdir, result, sheaf, data)` draws every applicable figure and writes an `index.html` that links them.
# Figures that cannot be drawn (for example restriction maps without a matrix-map sheaf) are listed as *skipped*, not as errors.

# %%
report = viz.write_viz_report(OUT / "report", result, sheaf, data, interactive=False, dpi=110,
                              title="SheafOmics tutorial 05 — synthetic apoptosis study")
print(f"{len(report.figures)} figures written to {report.outdir}")
print("open:", report.index)
print("skipped:", report.skipped or "nothing")
sorted(p.name for p in Path(report.outdir).iterdir())

# %% [markdown]
# ### Saving your own figures
#
# Any figure can be saved at publication resolution:

# %%
fig = viz.plot_relation_volcano(result, backend="matplotlib")
for ext in ("png", "pdf", "svg"):
    viz.save_figure(fig, OUT / f"volcano.{ext}", dpi=300)
plt.close(fig)
print(sorted(p.name for p in OUT.glob("volcano.*")))

# %% [markdown]
# ## Figure cheat sheet
#
# | You want to show | Function |
# |---|---|
# | the model | `plot_sheaf_design` |
# | result on the network | `plot_multilayer_network` |
# | which relations changed | `plot_relation_volcano`, `plot_weight_scatter`, `plot_relation_ranking` |
# | the input data | `plot_data_overview` |
# | where energy sits | `plot_gene_layer_energy`, `plot_sample_gene_energy`, `plot_group_energy`, `plot_gene_ranking` |
# | spectra / sections | `plot_spectra`, `plot_eigenvectors`, `plot_global_sections`, `plot_cohomology` |
# | three or more groups | `plot_multigroup` |
# | modules / baseline | `plot_modules`, `plot_wgcna_comparison` |
# | direction of relations | `plot_restriction_maps` (Tutorial 03) |
# | density scan | `plot_scan`, `plot_scan_with_ci` (Tutorial 04) |
# | edge flows | `plot_hodge` |
# | everything | `write_viz_report` |
#
# **Next:** Tutorial 06 is the template for your real dataset.
