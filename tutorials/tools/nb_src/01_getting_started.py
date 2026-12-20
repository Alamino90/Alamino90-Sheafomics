# %% [markdown]
# # Tutorial 01 — Getting started
#
# **Time:** about 10 minutes  |  **Data needed:** none (everything is built inside the notebook)  |  **Level:** beginner
#
# By the end of this notebook you will have
#
# 1. installed SheafOmics and checked that plotting works,
# 2. built your **first sheaf by hand** on three toy genes and understood what its Laplacian and energy mean,
# 3. fitted the weights of that sheaf **from data**,
# 4. run your **first group comparison** on the built-in synthetic study and drawn a first figure.
#
# > **Honesty note.** All data in this notebook are *synthetic*. Numbers shown here illustrate how the software behaves;
# > they are not biological findings.

# %% [markdown]
# ## 1. Install
#
# From the root of the SheafOmics repository (the folder that contains `pyproject.toml`):
#
# ```bash
# pip install -e .             # core: numpy, scipy, pandas
# pip install -e ".[all]"      # + matplotlib, plotly (figures), pyyaml, networkx
# ```
#
# Only the core is needed for statistics and tables. Matplotlib is needed for static figures; Plotly is optional and
# adds interactive versions of a few figures. This tutorial series draws everything with **Matplotlib**, so every
# figure also works in a plain terminal / CI run.

# %%
import warnings
warnings.filterwarnings("ignore")          # keep tutorial output readable; remove this line to see all warnings

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import sheafomics
import sheafomics.viz as viz
from sheafomics import (Dataset, Network, Sheaf, central_dogma, compare_groups, global_sections,
                      simulate_apoptosis)

pd.set_option("display.precision", 3)
pd.set_option("display.width", 120)
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False})

print("sheafomics version  :", sheafomics.__version__)
print("plotting back-ends:", viz.available_backends() or "none installed (tables still work)")

# %% [markdown]
# ## 2. The idea in one minute
#
# A normal **graph Laplacian** looks at *one number per gene* and asks: do connected genes have similar values?
#
# A **sheaf Laplacian** lets every gene carry *several measurements* — its **stalk** — such as `CNV`, `RNA`, `PROT`
# (copy number, mRNA, protein). We call each `(gene, layer)` pair a **coordinate**. The model is a list of
# **relations** between coordinates:
#
# $$x[a] \;\approx\; \text{sign}\cdot x[b]$$
#
# * a *within-gene* relation links two layers of the same gene (e.g. `RNA → PROT`, sign `+1`);
# * a *between-gene* relation links the same layer of two neighbouring genes (e.g. `TP53 — BAX [RNA]`, sign `+1` or `-1`).
#
# Stack the relations into the **coboundary matrix** $\delta$ (one row per relation) and give every relation a weight
# $w \ge 0$ (SheafOmics uses the absolute correlation observed in your data). Then
#
# $$L = \delta^\top \,\mathrm{diag}(w)\, \delta, \qquad \text{energy}(x) = x^\top L x = \sum_{\text{relations}} w\,\bigl(x_a - \text{sign}\cdot x_b\bigr)^2 .$$
#
# Energy is **zero when a profile obeys every relation** and grows when relations are violated. Profiles with zero energy
# are called **global sections** (the kernel of $L$).

# %% [markdown]
# ## 3. Your first sheaf, by hand (three toy genes)
#
# Gene `A` and gene `B` have `RNA` and `PROT`; gene `C` has only `RNA`. Stalks may have different sizes — nothing is imputed.

# %%
stalks = {"A": ["RNA", "PROT"], "B": ["RNA", "PROT"], "C": ["RNA"]}
sheaf = Sheaf(stalks)

sheaf.add_within("A", "RNA", "PROT", +1)          # A: RNA -> PROT, positive
sheaf.add_within("B", "RNA", "PROT", +1)          # B: RNA -> PROT, positive
n1 = sheaf.add_between("A", "B", +1)              # A-B on every shared layer (RNA and PROT)
n2 = sheaf.add_between("B", "C", -1)              # B-C: only RNA is shared, so only one row is added
print(f"A-B added {n1} relations, B-C added {n2} relation (C has no PROT layer)")

print("\ncoordinates:", sheaf.coords)
print("\nrelations  :")
for k, rel in enumerate(sheaf.relations):
    print(f"  {k}: {rel.label:<18} kind={rel.kind:<8} prior sign={rel.sign:+d}")

# %% [markdown]
# The coboundary matrix $\delta$ has one row per relation and one column per coordinate: `+1` at the target and
# `-sign` at the source.

# %%
delta = pd.DataFrame(sheaf.delta.toarray(), index=sheaf.labels,
                     columns=[f"{g}.{l}" for g, l in sheaf.coords])
delta

# %% [markdown]
# ### Weights, Laplacian, spectrum
#
# For now we choose the weights by hand (all relations equally strong); in section 4 they come from data.

# %%
w_equal = np.ones(len(sheaf.labels))
L = sheaf.laplacian(w_equal)                         # sparse matrix, coordinates x coordinates
names = [f"{g}.{l}" for g, l in sheaf.coords]
display_L = pd.DataFrame(L.toarray(), index=names, columns=names)
display_L

# %%
eigenvalues, summary = sheaf.stats(w_equal)
print("eigenvalues:", np.round(eigenvalues, 3))
print("summary    :", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary.items()})
print("self-checks:", sheaf.check(w_equal))

# %% [markdown]
# **Reading the output**
#
# * the **number of zero eigenvalues** is the dimension of the space of global sections (here 1: all five coordinates can
#   move together in a way that respects every relation);
# * the smallest **non-zero** eigenvalue is the *gap* — how strongly the relations tie the coordinates together;
# * `check` should always be all `True`: a Laplacian must be symmetric, positive semi-definite, and its trace must equal
#   the sum of weights times row norms.

# %% [markdown]
# ### The global section and the energy of a profile
#
# The global section is the pattern that costs nothing. Anything else costs energy.

# %%
section = global_sections(sheaf.delta, w_equal)       # orthonormal basis, coordinates x k
print("dimension of global sections:", section.shape[1])
print(pd.Series(section[:, 0] / np.abs(section[:, 0]).max(), index=names).round(3).to_string())

def energy(x, L=L):
    x = np.asarray(x, float)
    return float(x @ (L @ x))

x_ok = section[:, 0] * 3.0                              # a consistent profile
x_rand = np.random.default_rng(1).normal(size=len(names))   # random numbers
x_bad = x_ok.copy(); x_bad[names.index("B.PROT")] *= -1     # break one coordinate of the consistent profile
profiles = {"global section": x_ok, "one coordinate flipped": x_bad, "random profile": x_rand}
E = pd.Series({k: energy(v) for k, v in profiles.items()})
E

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw={"width_ratios": [1.2, 1, 1]})
im = axes[0].imshow(display_L.values, cmap="RdBu_r", vmin=-3, vmax=3)
axes[0].set_xticks(range(len(names))); axes[0].set_xticklabels(names, rotation=45, ha="right")
axes[0].set_yticks(range(len(names))); axes[0].set_yticklabels(names)
for i in range(len(names)):
    for j in range(len(names)):
        axes[0].text(j, i, f"{display_L.values[i, j]:.0f}", ha="center", va="center", fontsize=8,
                     color="white" if abs(display_L.values[i, j]) >= 2 else "black")
axes[0].set_title("Sheaf Laplacian L (equal weights)")
plt.colorbar(im, ax=axes[0], fraction=0.046)

axes[1].bar(range(len(eigenvalues)), eigenvalues, color=["#999999" if e < 1e-9 else "#0072B2" for e in eigenvalues])
axes[1].set_xlabel("eigenvalue index"); axes[1].set_ylabel("eigenvalue")
axes[1].set_title("Spectrum (grey = zero = global section)")

axes[2].bar(E.index, E.values, color=["#009E73", "#D55E00", "#D55E00"])
axes[2].set_ylabel("energy  xᵀLx"); axes[2].set_title("Consistent profiles cost nothing")
axes[2].tick_params(axis="x", rotation=20)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Weights from data
#
# SheafOmics estimates every relation weight from the data: the absolute Pearson correlation between its two coordinates.
# The *signed* correlation is kept too, so you can check it against the prior sign you assumed.
#
# We generate 60 toy samples in which the relations really hold (with noise), then wrap them in a `Dataset`.
# A `Dataset` is a samples × coordinates table whose columns are a two-level index `(gene, layer)`.

# %%
rng = np.random.default_rng(0)
n = 60
a_rna = rng.normal(size=n)
a_prot = 0.9 * a_rna + 0.3 * rng.normal(size=n)
b_rna = 0.8 * a_rna + 0.5 * rng.normal(size=n)
b_prot = 0.8 * b_rna + 0.4 * rng.normal(size=n)
c_rna = -0.6 * b_rna + 0.7 * rng.normal(size=n)          # negatively related to B, as the prior sign (-1) says

cols = pd.MultiIndex.from_tuples(sheaf.coords)
toy = pd.DataFrame(np.column_stack([a_rna, a_prot, b_rna, b_prot, c_rna]), columns=cols,
                   index=[f"S{i:02d}" for i in range(n)])
toy_data, _ = Dataset(toy).standardise()              # z-score each coordinate

w, r = sheaf.fit_weights(toy_data)                    # w = |r| (rule "abs"), r = signed correlation
rel = pd.DataFrame({"prior_sign": sheaf.signs, "correlation r": r, "weight w": w,
                    "sign agrees": np.sign(r) == sheaf.signs}, index=sheaf.labels)
rel

# %% [markdown]
# Every prior sign agrees with the data, and the weights are large where the toy data are tightly related. Now the
# per-sample **energy** tells you which samples violate the relations most — the basis of the patient-level analysis in
# Tutorial 03.

# %%
row_energy, total_energy, normalised = sheaf.energies(toy_data, w)
print("energy per sample: mean %.2f, max %.2f" % (total_energy.mean(), total_energy.max()))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].hist(total_energy, bins=15, color="#0072B2", edgecolor="white")
ax[0].set_xlabel("sheaf energy of a sample"); ax[0].set_ylabel("samples"); ax[0].set_title("Energy of the 60 toy samples")
ax[1].barh(sheaf.labels, row_energy.mean(axis=0), color="#D55E00")
ax[1].set_xlabel("mean energy contributed"); ax[1].set_title("Which relations carry the energy?")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 5. The special case: an ordinary graph
#
# If every gene has a single number you do not need a sheaf. `Network` builds a weighted gene–gene graph straight from a
# samples × genes table (keeping, here, the strongest 50% of the 21 gene pairs) and reports spectral statistics.

# %%
study = simulate_apoptosis(m=60, seed=1)              # built-in synthetic study (7 genes x 4 layers, 2 groups)
rna = study.data.X.xs("RNA", axis=1, level=1)         # samples x genes, mRNA only
net = Network.from_correlation(rna, method="spearman", weights="abs", density=0.5)
{k: (round(v, 3) if isinstance(v, float) else v) for k, v in net.stats().items()}

# %% [markdown]
# ## 6. Your first group comparison (the whole workflow in six lines)
#
# `simulate_apoptosis` builds a *Normal vs Disease* study on a 7-gene apoptosis network with **known planted effects**
# (so we know what a good method should find). `central_dogma` is the template that turns a gene graph into a
# multi-layer sheaf.

# %%
study = simulate_apoptosis(m=60, seed=1)              # 60 Normal + 60 Disease samples
data, _ = study.data.standardise()                    # z-score with parameters pooled over both groups
sheaf = study.sheaf()                                 # = central_dogma(stalks, edges)
result = compare_groups(sheaf, data, reference="Normal", n_perm=200, seed=0)
print(result.summary())

# %% [markdown]
# **How to read it**
#
# * *Frobenius distance* is the main global test: how different the two groups' Laplacians are. Trace and gap are weaker
#   detectors (see the README's validation section).
# * The relation table lists weights in each group and a permutation *p*/BH *q* value for the weight change.
# * The planted truth is `study.truth`; with only 60 samples per group, 200 permutations, and a single seed, some planted
#   effects will be found and others will not. Tutorial 04 shows how to judge this properly.

# %%
print("planted relations :", study.truth)
print("flagged (q < 0.05):", list(result.significant()["label"]))

# %%
fig = viz.plot_relation_volcano(result, backend="matplotlib")
plt.show()

# %% [markdown]
# Each dot is a relation: horizontal axis = change of weight between groups, vertical axis = significance. You will
# meet this figure and many others in Tutorial 05.

# %% [markdown]
# ## 7. Cheat sheet
#
# | Step | Code |
# |---|---|
# | Data container | `Dataset.from_layers({"RNA": rna_df, "PROT": prot_df}, groups=groups)` |
# | Standardise (pooled) | `data, _ = data.standardise()` |
# | Sheaf from a template | `sheaf = central_dogma(data.stalks, [("TP53", "BAX", +1), ...])` |
# | Sheaf by hand | `Sheaf(stalks)` → `.add_within(...)`, `.add_between(...)`, `.add_relation(...)` |
# | Weights, Laplacian | `w, r = sheaf.fit_weights(data)` → `sheaf.laplacian(w)` |
# | Self-checks | `sheaf.check(w)`, `sheaf.cohomology()` |
# | Compare two groups | `compare_groups(sheaf, data, reference="Normal", n_perm=1000)` |
# | Plain graph | `Network.from_correlation(X, density=0.1).stats()` |
#
# **Next:** Tutorial 02 shows how to get *your own* tables into this shape.
