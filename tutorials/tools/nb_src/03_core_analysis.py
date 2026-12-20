# %% [markdown]
# # Tutorial 03 — Core analysis
#
# **Time:** about 25 minutes  |  **Data:** `data/apoptosis_demo/` and `data/rotation_demo/` (synthetic)  |  **Level:** intermediate
#
# This is the heart of SheafOmics. You will
#
# 1. load a multi-layer study and **build the sheaf** (nodes, edges, relations, restrictions),
# 2. estimate **weights** and form the **sheaf Laplacian**,
# 3. read its **spectrum** (trace, gap, largest eigenvalue),
# 4. find **global sections** and compute **cohomology** ($H^0$, $H^1$, and $H^2$ with 2-cells), including *frustrated* sheaves,
# 5. compute **energy** per sample, per relation and per gene,
# 6. go beyond scalar relations with **matrix-valued maps** that can see a change in the *direction* of a relation.
#
# > The data are synthetic with *known planted effects*, so we can check what the method recovers. Nothing here is a
# > biological claim.

# %%
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import sheafomics
import sheafomics.viz as viz
from sheafomics import (Dataset, Sheaf, central_dogma, compare_groups, global_sections, matrix_maps, signed_coexpression)
from sheafomics.io import load_edges, load_groups, load_layers

pd.set_option("display.precision", 3)
pd.set_option("display.width", 130)
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False})
ROOT = Path("..") if Path("../data").exists() else Path(".")
D = ROOT / "data" / "apoptosis_demo"

# %% [markdown]
# ## 1. Load the study
#
# The folder `apoptosis_demo` is in the standard format (one file per layer, a samples table, an edge table). It has 7
# genes and four layers: **CNV** (copy number), **METH** (methylation), **RNA** and **PROT**; 60 *Normal* and 60 *Disease*
# samples. Planted in *Disease*: TP53 deletion and a weakened TP53→BAX link, MCL1 amplification, CASP8 methylation and BAX
# protein decoupled from its mRNA.

# %%
edges = load_edges(D / "edges.csv", require_sign=True)
layers = load_layers({"RNA": "rna.csv", "PROT": "prot.csv", "CNV": "cnv.csv", "METH": "meth.csv"},
                     genes_in="auto", known=set(edges.source) | set(edges.target), base=D)
raw = Dataset.from_layers(layers, groups=load_groups(D / "samples.csv"))
data, standardiser = raw.standardise()              # pooled z-scores, shared by both groups
print(data.X.shape, data.groups.value_counts().to_dict())
edge_list = list(zip(edges.source, edges.target, edges.sign))
edges

# %% [markdown]
# ## 2. Build the sheaf
#
# **Terminology**
#
# | Word | Meaning here |
# |---|---|
# | node | a gene |
# | stalk | the list of layers measured for a gene (sizes may differ) |
# | coordinate | one `(gene, layer)` pair — one column of the data |
# | relation / restriction | a constraint `x[a] ≈ sign · x[b]` between two coordinates; one row of $\delta$ |
# | `within` relation | two layers of the same gene (CNV→RNA +, METH→RNA −, RNA→PROT +) |
# | `between` relation | the same layer of two genes joined by a graph edge, with the prior sign |
#
# The `central_dogma` template creates all of them. Layers a gene does not have are skipped — no imputation.

# %%
sheaf = central_dogma(data.stalks, edge_list)
print(f"{len(data.stalks)} genes, {len(sheaf.coords)} coordinates, {len(sheaf.labels)} relations")
print(pd.Series(sheaf.kinds).value_counts().to_dict())
viz.sheaf_design_table(sheaf).head(8)

# %%
fig = viz.plot_sheaf_design(sheaf, backend="matplotlib")
plt.show()

# %% [markdown]
# ### Adding your own relation
#
# Templates are only convenience. Any constraint can be added with `add_relation(a, b, sign)`. The example below is a
# *hypothetical* relation, only to show the call; it is **not** part of the analysis.

# %%
custom = central_dogma(data.stalks, edge_list)
before = len(custom.labels)
custom.add_relation(("CASP8", "RNA"), ("XIAP", "RNA"), sign=-1, kind="custom", label="CASP8 vs XIAP [RNA] (hypothetical)")
print("relations:", before, "->", len(custom.labels), "| last:", custom.labels[-1])

# %% [markdown]
# ## 3. Weights and the Laplacian
#
# `fit_weights` computes, for every relation, the correlation $r$ of its two coordinates in the data; the weight is $|r|$
# (rule `abs`). `laplacian(w)` returns $L=\delta^\top \mathrm{diag}(w)\,\delta$ as a sparse matrix.

# %%
w, r = sheaf.fit_weights(data)
table = pd.DataFrame({"kind": sheaf.kinds, "prior sign": sheaf.signs, "r": r, "weight": w,
                      "sign agrees": np.sign(r) == sheaf.signs}, index=sheaf.labels)
print("relations whose observed sign contradicts the prior:", int((~table["sign agrees"]).sum()))
table.sort_values("weight", ascending=False).head(8)

# %%
L = sheaf.laplacian(w)
names = [f"{g}.{l}" for g, l in sheaf.coords]
fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.15]})
ax[0].spy(sheaf.delta, markersize=6, color="#0072B2")
ax[0].set_xticks(range(len(names))); ax[0].set_xticklabels(names, rotation=90, fontsize=7)
ax[0].set_ylabel("relation"); ax[0].set_title(f"delta: {sheaf.delta.shape[0]} relations x {sheaf.delta.shape[1]} coordinates")
im = ax[1].imshow(L.toarray(), cmap="RdBu_r", vmin=-1.5, vmax=1.5)
ax[1].set_xticks(range(len(names))); ax[1].set_xticklabels(names, rotation=90, fontsize=7)
ax[1].set_yticks(range(len(names))); ax[1].set_yticklabels(names, fontsize=7)
ax[1].set_title("Sheaf Laplacian (pooled weights)")
plt.colorbar(im, ax=ax[1], fraction=0.046)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 4. The spectrum
#
# The eigenvalues of $L$ summarise how tightly the relations hold the coordinates together.
#
# | Quantity | Meaning |
# |---|---|
# | trace | total weight of all relations (large = strongly related system) |
# | gap | smallest **non-zero** eigenvalue: resistance of the weakest collective mode |
# | $\lambda_{max}$ | strongest mode |
# | kernel dimension | number of zero eigenvalues = global sections |
# | Kirchhoff index | sum of inverse non-zero eigenvalues times n (how "stretched" the system is) |

# %%
eigenvalues, summary = sheaf.stats(w)
{k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary.items()}

# %%
print("self-checks:", sheaf.check(w))

# %% [markdown]
# `check` verifies symmetry, positive semi-definiteness, the bound of the normalised spectrum and the trace identity. If one
# is ever `False` there is a bug or a numerical problem — report it.
#
# For two groups the spectra can be put side by side. `compare_groups` stores them (full tests are the topic of Tutorial 04).

# %%
result = compare_groups(sheaf, data, reference="Normal", n_perm=200, seed=0)
t_spec = viz.compute_spectral_tables(sheaf, data, result)
fig = viz.plot_spectra(t_spec)
plt.show()

# %% [markdown]
# ## 5. Global sections and cohomology
#
# A **global section** is an assignment of values to all coordinates that satisfies *every* relation exactly — a zero-energy
# profile, i.e. an element of the kernel of $L$. Its dimension is $\dim H^0$.
#
# $\dim H^1 = \text{rows} - \text{rank}(\delta)$ counts the *independent* relations that cannot all be satisfied by an
# ordinary assignment — extra constraints around cycles.
#
# For a connected scalar sheaf the rule is simple:
#
# * **balanced** (signs around every cycle multiply to +1): $h^0 = 1$ and $h^1 = \text{rows} - \text{coords} + 1$;
# * **frustrated** (some cycle multiplies to −1): $h^0 = 0$ and $h^1 = \text{rows} - \text{coords}$.
#
# The smallest possible frustrated example is a triangle with one negative edge:

# %%
def triangle(sign_ac):
    s = Sheaf({"A": ["RNA"], "B": ["RNA"], "C": ["RNA"]})
    s.add_between("A", "B", +1, ("RNA",)); s.add_between("B", "C", +1, ("RNA",)); s.add_between("A", "C", sign_ac, ("RNA",))
    return s

fig, ax = plt.subplots(2, 2, figsize=(9.5, 6), gridspec_kw={"width_ratios": [1, 1.2]})
pos = {"A": (0, 0), "B": (1, 0), "C": (0.5, 0.85)}
for row, (sg, ttl) in enumerate([(+1, "balanced: signs + + +"), (-1, "frustrated: signs + + −")]):
    s = triangle(sg)
    ev, summ = s.stats(np.ones(3))
    coh = s.cohomology(two_cells=True)
    a = ax[row, 0]
    for (u, v, sgn) in [("A", "B", 1), ("B", "C", 1), ("A", "C", sg)]:
        a.plot(*zip(pos[u], pos[v]), color="#0072B2" if sgn > 0 else "#D55E00", lw=3, ls="-" if sgn > 0 else "--")
    for g, (x, y) in pos.items():
        a.scatter(x, y, s=500, color="white", edgecolor="black", zorder=3); a.text(x, y, g, ha="center", va="center", zorder=4)
    a.set_title(f"{ttl}\nh0={coh['h0']}  h1(graph)={s.cohomology()['h1']}  h2={coh['h2']}", fontsize=9)
    a.axis("off"); a.set_xlim(-0.2, 1.2); a.set_ylim(-0.2, 1.05)
    ax[row, 1].bar(range(3), ev, color=["#999999" if e < 1e-9 else "#0072B2" for e in ev])
    for i_, e_ in enumerate(ev):
        if e_ < 1e-9:
            ax[row, 1].plot(i_, 0, "o", color="#555555", ms=10, clip_on=False)
    ax[row, 1].set_title("eigenvalues of L (grey dot = zero = global section)", fontsize=9)
    ax[row, 1].set_xticks(range(3))
fig.tight_layout()
plt.show()

# %% [markdown]
# In the balanced triangle one global section exists (all three genes equal) and, with 2-cells, the loop is *filled*
# ($h^1$ drops from 1 to 0). In the frustrated triangle there is **no** global section: the relations contradict each
# other, so every profile pays an energy cost (the smallest eigenvalue is 1, not 0). This is the geometric meaning of
# an inconsistent prior network.
#
# Now the real sheaf:

# %%
print("graph sheaf        :", sheaf.cohomology(w))
print("with 2-cells       :", sheaf.cohomology(two_cells=True))

# %% [markdown]
# * `h0 = 1`: one global section (the system is connected and balanced).
# * `h1 = 8`: with 24 relations and 17 coordinates, $24-17+1=8$ independent cycle constraints.
# * With 2-cells the *balanced triangles of relations* are treated as filled, which lowers `h1`; `frustrated_triangles`
#   counts triangles that were skipped because their signs disagree. Scalar sheaves only.
#
# ### Sign audit: which prior signs are structural?
#
# Flip the prior sign of one between-gene edge at a time and measure the smallest eigenvalue. If it stays 0 the edge is on no
# cycle (the flip is harmless); if it becomes positive the edge lies on a cycle that the flip would frustrate.

# %%
audit = sheaf.sign_audit(w)
audit["lambda_min_after_flip"] = audit["lambda_min_after_flip"].clip(lower=0)
audit["on a cycle?"] = np.where(audit["lambda_min_after_flip"] > 1e-9, "yes - sign matters", "no - tree edge")
audit

# %% [markdown]
# The three edges into `CASP3` (from `BAX`, `CASP8`, `XIAP`) are bridges in the gene graph, so no sign choice on them can
# create a contradiction; the five edges in the TP53 / BAX / BCL2 / MCL1 core sit on cycles and their signs are constrained.
#
# Visualise the kernel and the cohomology dimensions with the spectral tables:

# %%
fig = viz.plot_global_sections(t_spec)
plt.show()

# %%
fig = viz.plot_cohomology(t_spec)
plt.show()

# %% [markdown]
# ## 6. Energy: how much does a sample violate the relations?
#
# For a profile $x$ (one sample) the **energy** is $x^\top L x=\sum w\,(x_a-\text{sign}\,x_b)^2$. `sheaf.energies` returns, for
# every sample, the energy of each relation, the total, and a normalised total in $[0,2]$. Here we score both groups
# against the **same pooled sheaf**, so differences reflect the samples, not the weights.

# %%
row_energy, total, normalised = sheaf.energies(data, w)
pe = pd.DataFrame({"group": data.groups.to_numpy(), "energy": total, "normalised": normalised}, index=data.X.index)
print(pe.groupby("group")["energy"].describe()[["count", "mean", "50%", "max"]].round(2))
print("AUC (Disease energy > Normal energy): %.3f" % result.patient["auc"])

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for g, colr in [("Normal", "#0072B2"), ("Disease", "#D55E00")]:
    ax[0].hist(pe.loc[pe.group == g, "energy"], bins=18, alpha=0.65, label=g, color=colr, edgecolor="white")
ax[0].set_xlabel("sheaf energy of a sample"); ax[0].set_ylabel("samples"); ax[0].legend(); ax[0].set_title("Sample energy by group")
E = pd.DataFrame(row_energy, columns=sheaf.labels, index=data.X.index)
diff = (E[data.groups.to_numpy() == "Disease"].mean() - E[data.groups.to_numpy() == "Normal"].mean()).sort_values()
ax[1].barh(diff.index[-10:], diff.values[-10:], color="#D55E00")
ax[1].set_xlabel("mean energy: Disease − Normal"); ax[1].set_title("Ten relations with the largest energy increase")
ax[1].tick_params(axis="y", labelsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# Energies use the **uncentred** pooled data, so a shift in the group mean (typical in disease) *does* raise the energy — this
# is a real feature of the quantity. The permutation tests of Tutorial 04 centre each group first and therefore test
# *structure* (correlations), not means.
#
# Per-gene and per-layer summaries:

# %%
t_energy = viz.compute_energy_tables(sheaf, data, result)
t_energy.gene_ranking.head(7).round(3)

# %%
fig = viz.plot_gene_layer_energy(t_energy)
plt.show()

# %%
fig = viz.plot_gene_ranking(t_energy)
plt.show()

# %% [markdown]
# ## 7. Beyond scalar relations: matrix-valued maps
#
# A scalar sheaf compares *same-layer* coordinates with a sign. It cannot see the **direction** of a relation between two
# multi-layer genes. Example (`data/rotation_demo`): a chain of 6 genes, each with an (RNA, PROT) pair, where the
# (RNA, PROT) vector of a gene is a **rotation** of its neighbour's. In *Disease* the rotation flips on two edges
# (`G3-G4`, `G4-G5`). The same-layer correlation is unchanged by the flip, so a scalar sheaf should be blind to it.
# `matrix_maps` estimates the map itself (`cca`, `regression` or `procrustes`) in every fit.

# %%
R = ROOT / "data" / "rotation_demo"
flat = pd.read_csv(R / "expression_all_layers.csv", index_col=0)
flat.columns = pd.MultiIndex.from_tuples([tuple(c.split("|")) for c in flat.columns])
rot = Dataset(flat, load_groups(R / "samples.csv"))
rot, _ = rot.standardise()
redges = load_edges(R / "edges.csv", require_sign=True)
redge_list = list(zip(redges.source, redges.target, redges.sign))
print(rot.X.shape, "| flipped in Disease: G3-G4, G4-G5 (known by construction)")

scalar = Sheaf(rot.stalks)
for u, v, sg in redge_list:
    scalar.add_between(u, v, sg, ("RNA", "PROT"))
sheaves = {"scalar (same-layer)": scalar}
for m in ("cca", "regression", "procrustes"):
    sheaves[f"matrix_maps / {m}"] = matrix_maps(rot.stalks, redge_list, method=m, within=())

rows = []
for name, sh in sheaves.items():
    res = compare_groups(sh, rot, reference="Normal", n_perm=100, seed=0, relation_tests=False)
    fro = res.stats.set_index("statistic").loc["Frobenius distance"]
    rows.append({"sheaf": name, "Frobenius distance": fro["difference (other - reference)"], "p": fro["p"]})
pd.DataFrame(rows)

# %% [markdown]
# Only the matrix-map sheaves detect the change of direction (with 100 permutations the smallest possible *p* is
# 1/101 ≈ 0.0099). Which edges changed? `rank_restriction_edges` compares the estimated maps between groups edge by edge
# (Frobenius distance, principal angle between the maps):

# %%
ranked = viz.rank_restriction_edges(rot, edges=redge_list, method="cca", reference="Normal")
ranked

# %%
fig = viz.plot_restriction_maps(rot, edges=redge_list, method="cca", reference="Normal", max_edges=4)
plt.show()

# %% [markdown]
# The two edges with large angular change (about 47–50°) are exactly `G3-G4` and `G4-G5`; the others differ by a few
# degrees, which is sampling noise. On real data, a large angle only says that the *relation between the layers of two
# genes* looks different — it is not proof of a mechanism.

# %% [markdown]
# ## 8. No prior network? `signed_coexpression`
#
# If you have only one layer and no prior edges, `signed_coexpression` takes the strongest gene pairs (by |correlation|)
# from the pooled data and uses the sign of the correlation as the prior sign.

# %%
sh_co, co_edges = signed_coexpression(data, layer="RNA", density=0.5, method="spearman")
print(len(co_edges), "edges chosen from the data, e.g.", co_edges[:3])

# %% [markdown]
# > **Caution.** Edges and signs are chosen from the same samples that are compared later. This biases a comparison
# > towards "consistency". For a fair test fix the structure on independent data, or on the pooled data of both groups
# > (as done here) and report it.

# %% [markdown]
# ## 9. Interpretation guide
#
# | Output | What it tells you | What it does **not** tell you |
# |---|---|---|
# | weight $w=\lvert r\rvert$ | strength of linear coupling of two coordinates | causation or direction |
# | sign agreement | observed correlation sign equals the prior | that the prior is biologically right |
# | trace, gap | global strength / weakest collective mode | where the change is (gap is a weak detector) |
# | $\dim H^0$ | number of zero-energy profiles | statistical significance |
# | $\dim H^1$, frustration | cycle constraints; inconsistent priors | anything about the data distribution |
# | sample energy | how strongly a sample violates the pooled relations | disease status by itself (mean shifts raise it) |
# | matrix-map angle | change of direction of a relation | the cause of the change |
#
# **Next:** Tutorial 04 puts statistical tests, confidence intervals and multiple-testing control around these numbers.
