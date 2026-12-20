# %% [markdown]
# # Tutorial 04 — Statistical analysis
#
# **Time:** about 30 minutes (the simulation cells take ~1 min)  |  **Data:** `data/apoptosis_demo`, `data/subtypes_demo`,
# `data/module_demo` (synthetic)  |  **Level:** intermediate
#
# A sheaf Laplacian is just a matrix until you ask *"is this difference larger than chance?"*. This notebook covers
#
# 1. the **global permutation tests** (trace, gap, Frobenius distance) — and a from-scratch re-implementation that
#    reproduces the library's p-value exactly,
# 2. **per-relation tests** with **multiple-testing correction** (Benjamini–Hochberg, compared with Holm and Bonferroni),
# 3. how many **permutations** you really need,
# 4. **effect sizes** and **bootstrap confidence intervals**,
# 5. **more than two groups** (`compare_multi`) and the **threshold-free density scan** (`compare_scans`),
# 6. **calibration and power** checked by simulation, and the role of **centering**,
# 7. what to **report**.
#
# > Everything is synthetic with known planted effects. p-values below describe these simulated data only.

# %%
import warnings
warnings.filterwarnings("ignore")

import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.sparse.linalg as spla

import sheafomics
import sheafomics.viz as viz
from sheafomics import (Dataset, PLANTED, SUBTYPE_TRUTH, center_within_groups, compare_groups, compare_multi,
                      compare_scans, fdr_bh, permutation_pvalue, plot_scan, simulate_apoptosis)
from sheafomics.io import load_edges, load_groups, load_layers

pd.set_option("display.precision", 3)
pd.set_option("display.width", 130)
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False})
ROOT = Path("..") if Path("../data").exists() else Path(".")
D = ROOT / "data" / "apoptosis_demo"
from sheafomics import central_dogma

edges = load_edges(D / "edges.csv", require_sign=True)
layers = load_layers({"RNA": "rna.csv", "PROT": "prot.csv", "CNV": "cnv.csv", "METH": "meth.csv"},
                     genes_in="auto", known=set(edges.source) | set(edges.target), base=D)
data, _ = Dataset.from_layers(layers, groups=load_groups(D / "samples.csv")).standardise()
sheaf = central_dogma(data.stalks, list(zip(edges.source, edges.target, edges.sign)))
print(f"{data.n_samples} samples {data.groups.value_counts().to_dict()}, {len(sheaf.coords)} coordinates, {len(sheaf.labels)} relations")

# %% [markdown]
# ## 1. Global tests
#
# `compare_groups` fits **one set of weights per group** (same relations, same prior signs), builds the two Laplacians
# $L_{ref}$ and $L_{oth}$ and computes
#
# | Statistic | Definition | Sensitivity |
# |---|---|---|
# | trace | $\mathrm{tr}\,L_{oth}-\mathrm{tr}\,L_{ref}$ | overall strength of coupling |
# | gap | smallest non-zero eigenvalue difference | weak detector — treat as secondary |
# | **Frobenius distance** | $\lVert L_{oth}-L_{ref}\rVert_F$ | any change in the pattern of weights — **primary test** |
#
# **Permutation test:** shuffle the group labels, refit both groups' weights, recompute the statistic; repeat $B$ times.
# The p-value is $(1+k)/(B+1)$ where $k$ is the number of permuted values at least as extreme as the observed one — never
# exactly zero. Before permuting, each group's own mean is removed (`center=True`, see section 7).

# %%
B = 500
t0 = time.time()
result = compare_groups(sheaf, data, reference="Normal", n_perm=B, seed=0)
print(f"{B} permutations in {time.time() - t0:.1f} s\n")
result.stats.round(4)

# %% [markdown]
# *Reading it:* the Frobenius distance is large relative to its permutation null (small p) — the two groups' relation
# structure differs — while trace and gap differences are not distinguishable from chance. That is the pattern the
# README's validation reports: the Frobenius test is the sensitive one here.

# %% [markdown]
# ### The permutation test from scratch
#
# Nothing is hidden inside `compare_groups`. The loop below is the whole algorithm for the Frobenius statistic; with the
# same seed it must reproduce the library's p-value.

# %%
M = data.matrix(sheaf.coords)
in_ref = (data.groups == "Normal").to_numpy()
Mc = center_within_groups(M, in_ref)                      # remove each group's own mean
Mr, Mo = Mc[in_ref], Mc[~in_ref]

def frobenius(Ma, Mb):
    return float(spla.norm(sheaf.fit(Ma).laplacian() - sheaf.fit(Mb).laplacian(), "fro"))

observed = frobenius(Mr, Mo)
rng = np.random.default_rng(0)                            # same seed as compare_groups(..., seed=0)
n_ref, N = len(Mr), len(Mc)
null = np.empty(B)
for b in range(B):
    perm = rng.permutation(N)                             # shuffle labels, keep group sizes
    null[b] = frobenius(Mc[perm[:n_ref]], Mc[perm[n_ref:]])
p_manual = (1 + np.sum(null >= observed)) / (B + 1)

p_lib = result.stats.set_index("statistic").loc["Frobenius distance", "p"]
print(f"observed Frobenius distance : {observed:.4f}")
print(f"p, from scratch             : {p_manual:.5f}")
print(f"p, library                  : {p_lib:.5f}   identical: {np.isclose(p_manual, p_lib)}")

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(null, bins=40, color="#999999", edgecolor="white", label="permutation null")
ax.axvline(observed, color="#D55E00", lw=2.5, label=f"observed = {observed:.2f}")
ax.set_xlabel("Frobenius distance between the two group Laplacians"); ax.set_ylabel("permutations")
ax.set_title(f"Frobenius test: p = {p_manual:.4f}  (B = {B})"); ax.legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Per-relation tests and multiple-testing correction
#
# With `relation_tests=True` (default) every relation gets a permutation p-value for its **weight change**
# $w_{oth}-w_{ref}$, from the same label shuffles. With 24 relations we are testing 24 hypotheses at once, so raw p-values
# must be adjusted. Three standard choices:
#
# | Method | Controls | Strength |
# |---|---|---|
# | Bonferroni: $p\cdot m$ | family-wise error | most conservative |
# | Holm: step-down Bonferroni | family-wise error | never worse than Bonferroni |
# | **Benjamini–Hochberg (BH)**: `q_w` | **false discovery rate** | most permissive; the SheafOmics default |
#
# Note that BH controls the *proportion* of false discoveries among the relations you flag, not the chance of making
# any false flag.

# %%
rel = result.relations.copy()
m = len(rel)
p = rel["p_w"].to_numpy()
order = np.argsort(p)
holm = np.empty(m); holm[order] = np.minimum.accumulate(((m - np.arange(m)) * p[order])[::-1])[::-1].clip(max=1)
rel["p_bonferroni"] = np.minimum(p * m, 1.0)
rel["p_holm"] = holm
rel["planted"] = rel["label"].isin(PLANTED)

counts = pd.Series({"raw p < 0.05": int((p < 0.05).sum()), "Bonferroni < 0.05": int((rel.p_bonferroni < 0.05).sum()),
                    "Holm < 0.05": int((rel.p_holm < 0.05).sum()), "BH q < 0.05": int((rel["q_w"] < 0.05).sum())})
print(f"{m} relations tested, {len(PLANTED)} of them truly altered (known by construction).\nRelations flagged:")
print(counts.to_string())

view = rel.sort_values("p_w")[["label", "planted", "w_ref", "w_other", "w_diff", "p_w", "q_w", "p_holm"]]
view.head(10)

# %%
fig, ax = plt.subplots(figsize=(7.5, 4))
x = np.arange(m)
ax.plot(x, np.sort(p), "o-", color="#0072B2", label="raw p (sorted)")
ax.plot(x, 0.05 * (x + 1) / m, "--", color="#D55E00", label="BH line  0.05·rank/m")
ax.axhline(0.05 / m, color="grey", ls=":", label="Bonferroni  0.05/m")
ax.set_xlabel("rank of relation"); ax.set_ylabel("p-value"); ax.set_title("Benjamini–Hochberg: flag all points up to the last one below the dashed line")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### How many permutations?
#
# The smallest possible p-value is $1/(B+1)$. With $m=24$ relations, a single relation at the minimum p has BH
# $q = m/(B+1)$ — for $B=200$ that is 0.12 and cannot pass 0.05 unless several relations tie at the minimum. **Use at least
# 1000 permutations for relation-level claims** (the CLI default in the README example is 1000; 500 above is for speed).

# %%
rows = []
for nperm in (100, 200, 500, 1000, 2000):
    r_ = compare_groups(sheaf, data, reference="Normal", n_perm=nperm, seed=0)
    flagged = list(r_.significant()["label"])
    rows.append({"permutations": nperm, "smallest possible p": 1 / (nperm + 1),
                 "Frobenius p": r_.stats.set_index("statistic").loc["Frobenius distance", "p"],
                 "relations flagged (q<0.05)": len(flagged),
                 "of which planted": len(set(flagged) & set(PLANTED)),
                 "false (not planted)": len(set(flagged) - set(PLANTED))})
pd.DataFrame(rows).set_index("permutations")

# %% [markdown]
# In this run, 100 permutations flag one *non-planted* relation (a false discovery) and 200 permutations flag only three
# planted relations; from 500 permutations on, the flagged set is stable (the same four planted relations). The fifth planted
# relation, `TP53-BAX [RNA]`, is not flagged at any setting; the README's validation also reports that it is rarely
# flagged. The global Frobenius p only needs enough resolution to be below your threshold. Fix the **seed** and report it.

# %% [markdown]
# ## 3. Effect sizes and confidence intervals
#
# A small p-value says "unlikely under no difference"; it does not say *how big* the difference is. Two complementary
# numbers per relation:
#
# * **Δ|r|** = `w_diff`, the change of the weight (absolute correlation), on a 0–1 scale — easy to read;
# * **Fisher-z effect** $q=\operatorname{arctanh}|r_{oth}|-\operatorname{arctanh}|r_{ref}|$ — comparable across relations
#   (Cohen's benchmarks for $q$: 0.1 small, 0.3 medium, 0.5 large).
#
# A **percentile bootstrap** (resample samples *within* each group with replacement, refit, take the 2.5% and 97.5%
# quantiles of the weight change) gives an interval for Δ|r|.

# %%
n_boot = 500
Mraw = data.matrix(sheaf.coords)
Mr_raw, Mo_raw = Mraw[in_ref], Mraw[~in_ref]
rng = np.random.default_rng(1)
boot = np.empty((n_boot, m))
for b in range(n_boot):
    ir = rng.integers(0, len(Mr_raw), len(Mr_raw))
    io = rng.integers(0, len(Mo_raw), len(Mo_raw))
    boot[b] = sheaf.fit(Mo_raw[io]).w - sheaf.fit(Mr_raw[ir]).w
lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)

eff = rel[["label", "planted", "w_ref", "w_other", "w_diff", "q_w"]].copy()
eff["ci_low"], eff["ci_high"] = lo, hi
eff["fisher_q"] = np.arctanh(np.clip(eff.w_other, 0, 0.999)) - np.arctanh(np.clip(eff.w_ref, 0, 0.999))
eff["CI excludes 0"] = (eff.ci_low > 0) | (eff.ci_high < 0)
eff.sort_values("w_diff", key=np.abs, ascending=False).head(8)

# %%
e = eff.sort_values("w_diff")
y = np.arange(len(e))
fig, ax = plt.subplots(figsize=(8, 7))
cols = np.where(e["q_w"] < 0.05, "#D55E00", "#0072B2")
ax.hlines(y, e.ci_low, e.ci_high, color=cols, lw=2)
ax.scatter(e.w_diff, y, color=cols, zorder=3, s=30)
ax.axvline(0, color="grey", lw=1)
ax.set_yticks(y); ax.set_yticklabels([lab + ("  *" if pl else "") for lab, pl in zip(e.label, e.planted)], fontsize=8)
ax.set_xlabel("change of weight  Δ|r| = Disease − Normal   (95% bootstrap CI)")
ax.set_title("Orange: BH q < 0.05    * = planted relation")
fig.tight_layout()
plt.show()

# %% [markdown]
# **Reading the forest plot.** The relations flagged by the permutation test have intervals far from 0. One further relation,
# `MCL1-BAX [PROT]` (not planted), has an interval that only just excludes 0 (upper end about −0.02) but is **not** flagged after BH
# correction: the bootstrap intervals are **not** multiplicity-adjusted, so use them to show *size and uncertainty* and the BH
# q-values to decide *what is flagged*. The bootstrap of an absolute correlation is also biased upward when the true
# correlation is near 0.

# %%
print("flagged by BH:", int((eff.q_w < 0.05).sum()), "| CI excludes 0:", int(eff["CI excludes 0"].sum()),
      "| both:", int(((eff.q_w < 0.05) & eff["CI excludes 0"]).sum()))
print("Fisher-z effects of the flagged relations:", eff[eff.q_w < 0.05].set_index("label")["fisher_q"].round(2).to_dict())

# %% [markdown]
# ## 4. More than two groups
#
# `compare_multi` handles any number of groups. Data: `data/subtypes_demo` — *Normal* and two subtypes with **different**
# planted lesions (SubtypeA: TP53 loss and BAX decoupling; SubtypeB: MCL1 amplification and CASP8 methylation).
#
# 1. **Omnibus test:** mean pairwise Frobenius distance, labels permuted (group sizes preserved);
# 2. **pairwise tests** with **Holm** adjustment;
# 3. **per-relation tests** of the weight *range* across groups, BH-adjusted.

# %%
S = ROOT / "data" / "subtypes_demo"
flat = pd.read_csv(S / "expression_all_layers.csv", index_col=0)
flat.columns = pd.MultiIndex.from_tuples([tuple(c.split("|")) for c in flat.columns])
sub_data, _ = Dataset(flat, load_groups(S / "samples.csv")).standardise()
sub_edges = load_edges(S / "edges.csv", require_sign=True)
sub_sheaf = central_dogma(sub_data.stalks, list(zip(sub_edges.source, sub_edges.target, sub_edges.sign)))
print(sub_data.groups.value_counts().to_dict())

mres = compare_multi(sub_sheaf, sub_data, n_perm=500, seed=0)
print(f"omnibus: statistic = {mres.omnibus['statistic']:.3f}, p = {mres.omnibus['p']:.4f}\n")
mres.pairs.round(4)

# %%
cols = ["label"] + [c for c in mres.relations.columns if c.startswith("w_") and c != "w_range"] + ["w_range", "q_w"]
print("planted per subtype:", {k: list(v) for k, v in SUBTYPE_TRUTH.items()})
mres.relations.sort_values("w_range", ascending=False).head(8)[cols]

# %% [markdown]
# The pairwise table shows *which* groups differ; the relation table with the largest weight range shows *where*. In
# this design each subtype has its own lesions, so the relations with the largest range are the planted ones of one
# subtype or the other. Remember the per-relation tests are on the *range across groups* — to say which group is
# responsible, look at the group-wise weights (`w_Normal`, `w_SubtypeA`, `w_SubtypeB`).

# %% [markdown]
# ## 5. No threshold, no prior network: the density scan
#
# `compare_scans` works on a single samples × genes layer and needs **no edge table and no template**. For a range of
# network densities (keep the strongest 5%, 10%, ... of gene pairs in *each group*), it computes graph statistics for
# both groups and summarises each statistic by the **area between the two groups' curves**. Labels are permuted for the
# test. Because both groups keep the **same number of edges** at every density, a difference can't be explained by one
# group simply having more edges.
#
# Data: `data/module_demo` — 75 genes in three correlated modules; one module *dissolves* in Disease and `trait1` follows
# a module. (Synthetic.)

# %%
M_ = ROOT / "data" / "module_demo"
X_mod = pd.read_csv(M_ / "expression.csv", index_col=0)
g_mod = pd.read_csv(M_ / "groups.csv", index_col=0)["group"]
scan = compare_scans(X_mod, g_mod, densities=(0.02, 0.05, 0.1, 0.2, 0.3), metrics=("gap", "trace", "components"),
                     n_perm=200, seed=0, reference="Normal")
scan.stats.round(4)

# %%
fig = plot_scan(scan)
plt.show()

# %% [markdown]
# *Trace area* (strength of the connections at matched density) is the sensitive statistic: the dissolving module lowers
# the correlations in Disease. Gap and component counts are known low-power detectors (README, validation) — do not read
# a non-significant gap as evidence of "no difference".
#
# **Bootstrap bands** show how stable each curve is (resample samples within group):

# %%
boot_scan = viz.bootstrap_scan(X_mod, g_mod, densities=(0.02, 0.05, 0.1, 0.2, 0.3), metrics=("trace", "gap"),
                               n_boot=100, seed=0, reference="Normal")
fig = viz.plot_scan_with_ci(boot_scan)
plt.show()

# %% [markdown]
# ## 6. Is the test calibrated? Is there power? (simulation)
#
# A method should (a) rarely reject when nothing differs and (b) usually reject when something does. We can check both with
# `simulate_apoptosis(effect=...)`: `effect=0` makes the two groups identical, `effect=1` is the planted setting.
# *(Small simulation: 10–30 repetitions per cell, 100 permutations. For publication-grade validation see the README and
# `validation/run_validation.py`.)*

# %%
def one_run(m, effect, seed, n_perm=100, **kw):
    study = simulate_apoptosis(m=m, seed=seed, effect=effect)
    d, _ = study.data.standardise()
    r = compare_groups(study.sheaf(), d, n_perm=n_perm, seed=seed, **kw)
    s = r.stats.set_index("statistic")["p"]
    return {"m": m, "effect": effect, "seed": seed, "p_trace": s.iloc[0], "p_gap": s.iloc[1], "p_frob": s.iloc[2],
            "flagged": int((r.relations["q_w"] < 0.05).sum()),
            "flagged_planted": len(set(r.significant()["label"]) & set(PLANTED))}

t0 = time.time()
null_runs = pd.DataFrame([one_run(40, 0.0, s) for s in range(30)])
print(f"{len(null_runs)} null studies in {time.time() - t0:.0f} s")
print("false-positive rate at p < 0.05 -> trace: %.2f   gap: %.2f   Frobenius: %.2f"
      % ((null_runs.p_trace < .05).mean(), (null_runs.p_gap < .05).mean(), (null_runs.p_frob < .05).mean()))
print("relations flagged (q<0.05) per null study: mean %.2f, studies with any flag: %d of %d"
      % (null_runs.flagged.mean(), (null_runs.flagged > 0).sum(), len(null_runs)))

# %%
fig, ax = plt.subplots(1, 3, figsize=(12, 3.3), sharey=True)
for a, col, ttl in zip(ax, ["p_trace", "p_gap", "p_frob"], ["trace", "gap", "Frobenius"]):
    a.hist(null_runs[col], bins=np.linspace(0, 1, 11), color="#0072B2", edgecolor="white")
    a.axhline(len(null_runs) / 10, color="#D55E00", ls="--", label="uniform")
    a.set_xlabel("p-value"); a.set_title(ttl)
ax[0].set_ylabel("null studies"); ax[0].legend()
fig.suptitle("p-values when there is NO difference (should be roughly uniform; conservative = piled up near 1)", fontsize=10)
fig.tight_layout()
plt.show()

# %% [markdown]
# With only 30 studies a rejection rate has a binomial standard error of about 0.04 around the nominal 0.05, so the
# observed rates (0.07–0.10) are consistent with it; the README's larger null study (60 samples per group, 100 seeds,
# 100 permutations) reports rejection rates of 0.01 (trace), 0.01 (gap) and 0.00 (Frobenius), i.e. a conservative test.
# No relation was flagged in any of our null studies. Now power: how often is a real
# difference detected, as the effect and the sample size grow?

# %%
t0 = time.time()
grid = pd.DataFrame([one_run(m, e, 100 + s) for m in (20, 40, 80) for e in (0.5, 1.0) for s in range(10)])
print(f"{len(grid)} studies in {time.time() - t0:.0f} s")
power = grid.assign(rej=grid.p_frob < 0.05).pivot_table(index="m", columns="effect", values="rej", aggfunc="mean")
power.index.name, power.columns.name = "samples per group", "effect size"
power

# %%
rec = grid.groupby(["m", "effect"])["flagged_planted"].mean().unstack()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
for e_, c_ in zip(power.columns, ["#56B4E9", "#D55E00"]):
    ax[0].plot(power.index, power[e_], "o-", color=c_, label=f"effect {e_}")
ax[0].set_ylim(-0.02, 1.05); ax[0].set_xlabel("samples per group"); ax[0].set_ylabel("Frobenius rejection rate")
ax[0].set_title("Global test: power"); ax[0].legend()
for e_, c_ in zip(rec.columns, ["#56B4E9", "#D55E00"]):
    ax[1].plot(rec.index, rec[e_], "o-", color=c_, label=f"effect {e_}")
ax[1].set_ylim(-0.1, 5.1)
ax[1].set_xlabel("samples per group"); ax[1].set_ylabel("planted relations flagged (of 5)")
ax[1].set_title("Relation level: recall (100 permutations)"); ax[1].legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# **Take-aways from the simulation (this design only):** the global test needs enough samples per group before it detects
# the planted change reliably; relation-level recall at 100 permutations is limited by the minimum-p effect of section 2,
# so increase the permutations for real analyses. Treat these numbers as an illustration of *how to check calibration and power
# for your own design* (simulate data resembling yours, then rerun), not as general guarantees.

# %% [markdown]
# ## 7. Centering: mean shifts versus structure
#
# Disease vs normal tissue almost always differs in *means*. A label permutation mixes the two groups' means into both
# permuted groups, which inflates their correlations and can make the null too narrow. SheafOmics therefore
# subtracts each group's own mean before fitting and permuting (`center=True`, default). `center="standardise"` also removes
# each group's *spread* (recommended by `sheafomics check` when SDs differ a lot, as in Tutorial 02). `center=False`
# permutes without centering.
#
# A direct demonstration: add +2 to every coordinate of the Disease group. The correlation structure is unchanged, so a
# structure test should give the same p-values.

# %%
X_shift = data.X.copy()
X_shift.loc[(data.groups == "Disease").to_numpy()] += 2.0
data_shift = Dataset(X_shift, data.groups)
rows = []
for c in (True, "standardise", False):
    a = compare_groups(sheaf, data, n_perm=200, seed=0, center=c, relation_tests=False).stats["p"].to_numpy()
    b = compare_groups(sheaf, data_shift, n_perm=200, seed=0, center=c, relation_tests=False).stats["p"].to_numpy()
    rows.append({"center": str(c), "trace p": f"{a[0]:.3f} -> {b[0]:.3f}", "gap p": f"{a[1]:.3f} -> {b[1]:.3f}",
                 "Frobenius p": f"{a[2]:.3f} -> {b[2]:.3f}", "p-values unchanged by the shift": bool(np.allclose(a, b))})
print("p-value before -> after adding a +2 mean shift to Disease")
pd.DataFrame(rows).set_index("center")

# %% [markdown]
# With centering the results are invariant to the mean shift; without it they change. Centering fixes *means* only. If one
# group's coordinates have a very different *variance*, prefer `center="standardise"` and treat the gap test with caution.

# %% [markdown]
# ## 8. What to report
#
# | Item | Example |
# |---|---|
# | design | groups and sizes, layers, number of coordinates/relations, how edges and signs were chosen |
# | preprocessing | missing-value handling, standardisation (`z` / `robust`), samples dropped |
# | statistic and test | Frobenius distance, label permutation, **B = ...**, **seed = ...**, `center = ...` |
# | result | observed value, p-value with the resolution $1/(B+1)$ |
# | relation level | BH FDR level, number flagged of number tested, **effect size (Δ|r|) with a bootstrap interval** |
# | validation | calibration/power simulation for a design like yours |
# | limits | correlation is not causation; prior signs are your assumption; relation-level q-values do not cover analyst choices |
#
# `sheafomics run` writes most of these into `run.json` and `summary.md` automatically (parameters, seed, package versions,
# SHA-256 of the input files).
#
# ### Common pitfalls
#
# 1. **Choosing edges and signs from the same samples you test** → bias toward consistency (see `signed_coexpression`).
# 2. **Too few permutations** → relation-level q-values cannot reach significance (section 2).
# 3. **Reading the gap / component statistics as "no difference"** → they have low power.
# 4. **Groups smaller than ~20** → unstable correlations (`diagnose` warns).
# 5. **Trying many weight rules / thresholds and reporting the best** → q-values do not control that.
#
# **Next:** Tutorial 05 turns these results into figures and a full visual report.
