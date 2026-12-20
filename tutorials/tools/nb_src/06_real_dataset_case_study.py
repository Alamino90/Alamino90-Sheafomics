# %% [markdown]
# # Tutorial 06 — Real dataset case study (template)
#
# **Time:** 20–30 minutes once your data are in place  |  **Level:** applied
#
# > ## ⚠️ This notebook is a TEMPLATE, currently running on SYNTHETIC stand-in data
# >
# > The real public dataset will be added later. Until then every number and figure below comes from the synthetic studies
# > in `data/` and **must not be read as a scientific result**. The pipeline is complete and tested end-to-end so that
# > switching to real data means editing **one settings cell** (section 0) and writing your own interpretation (section 7).
#
# The case study follows the structure recommended for the tutorial series:
#
# | # | Step | Where |
# |---|---|---|
# | 0 | settings: demo or real data | one cell |
# | 1 | load the data (with file fingerprints) | Tutorial 02 |
# | 2 | clean and prepare, check | Tutorial 02 |
# | 3 | build the sheaf / network | Tutorial 03 |
# | 4 | SheafOmics analysis | Tutorial 03 |
# | 5 | statistical tests, effect sizes, sensitivity analysis | Tutorial 04 |
# | 6 | figures | Tutorial 05 |
# | 7 | interpretation (you write it) | — |
# | 8 | comparison with a WGCNA-style analysis | here |
# | 9 | reproducibility record | here |

# %%
import warnings
warnings.filterwarnings("ignore")

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import sheafomics
import sheafomics.viz as viz
from sheafomics import (Dataset, adjusted_rand_index, central_dogma, compare_groups, compare_scans, compare_wgcna,
                      detect_modules, diagnose, module_eigengenes, module_trait, signed_coexpression)
from sheafomics.io import file_hashes, load_edges, load_groups, load_layers

pd.set_option("display.precision", 3)
pd.set_option("display.width", 130)
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False})
ROOT = Path("..") if Path("../data").exists() else Path(".")
OUT = ROOT / "outputs" / "06_case_study"
OUT.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 0. Settings — the only cell you edit
#
# `USE_DEMO = True` runs everything on synthetic data. For your dataset set `USE_DEMO = False`, put the files in
# `data/real_dataset/` (see the `README.md` there) and fill in the `else` branch.
#
# *Real-data fields to fill in:* dataset name and accession/DOI, citation, organism and tissue, which groups are compared, how
# the edge table and its signs were obtained, preprocessing already applied by the data provider.

# %%
USE_DEMO = True

if USE_DEMO:
    DATASET_NAME = "SYNTHETIC stand-in (sheafomics.simulate_apoptosis + simulate_module_study)"
    DATA_DIR = ROOT / "data" / "apoptosis_demo"
    LAYER_FILES = {"RNA": "rna.csv", "PROT": "prot.csv", "CNV": "cnv.csv", "METH": "meth.csv"}
    SAMPLES_FILE, EDGES_FILE = "samples.csv", "edges.csv"
    GENES_IN = "auto"                                  # "columns" | "rows" | "auto"
    REFERENCE = "Normal"                               # the group everything is compared to
    # single-layer expression used for the WGCNA-style comparison (samples x genes) and its group labels
    EXPR_FILE = ROOT / "data" / "module_demo" / "expression.csv"
    EXPR_GROUPS_FILE = ROOT / "data" / "module_demo" / "groups.csv"
    EXPR_REFERENCE = "Normal"
else:
    DATASET_NAME = "TODO: name, accession / DOI, citation"
    DATA_DIR = ROOT / "data" / "real_dataset"
    LAYER_FILES = {"RNA": "TODO_rna.csv"}              # add "PROT", "CNV", "METH", ... if you have them
    SAMPLES_FILE, EDGES_FILE = "TODO_samples.csv", "TODO_edges.csv"    # EDGES_FILE = None -> signed_coexpression (see section 3)
    GENES_IN = "auto"
    REFERENCE = "TODO_control_group"
    EXPR_FILE, EXPR_GROUPS_FILE, EXPR_REFERENCE = None, None, REFERENCE    # None -> use the RNA layer for section 8

N_PERM = 1000          # permutations for the final result (use >= 1000 for relation-level claims)
N_PERM_SENS = 200      # permutations in the sensitivity grid (speed)
SEED = 0
Q = 0.05               # BH false-discovery level
print("dataset :", DATASET_NAME)
print("folder  :", DATA_DIR)

# %% [markdown]
# ## 1. Load the data
#
# SHA-256 fingerprints of the input files are stored so that a result can be tied to the exact inputs later.

# %%
input_files = [DATA_DIR / f for f in LAYER_FILES.values()] + [DATA_DIR / SAMPLES_FILE] + ([DATA_DIR / EDGES_FILE] if EDGES_FILE else [])
fingerprints = {Path(k).name: v[:16] + "…" for k, v in file_hashes(input_files).items()}
pd.Series(fingerprints, name="sha256 (first 16 characters)").to_frame()

# %%
def prepare_dataset(layer_files, samples_file, edges_file, base, genes_in="auto"):
    """Layer files + samples + edges -> (Dataset, cleaned edge table or None, log). See Tutorial 02."""
    base, log = Path(base), []
    edges = load_edges(base / edges_file, require_sign=True) if edges_file else None
    known = sorted(set(edges.source) | set(edges.target)) if edges is not None else None
    if known is None and genes_in == "auto":
        genes_in = "columns"                               # without an edge table, auto-orientation has nothing to match
    layers = load_layers(layer_files, genes_in=genes_in, known=known, base=base)
    groups = load_groups(base / samples_file)
    data = Dataset.from_layers(layers, groups=groups)
    log.append(f"samples: {len(groups)} in the sample table, {data.n_samples} kept (present in every layer)")
    const = {c for c in data.X.columns if data.X[c].std(ddof=0) == 0}
    if edges is not None:
        bad = ~(edges.source.isin(data.stalks) & edges.target.isin(data.stalks))
        if bad.any():
            log.append(f"edges dropped (gene without data): {edges[bad][['source', 'target']].values.tolist()}")
            edges = edges[~bad].reset_index(drop=True)
        used = set(edges.source) | set(edges.target)
        keep = [c for c in data.X.columns if c[0] in used and c not in const]
    else:
        keep = [c for c in data.X.columns if c not in const]
    log.append(f"coordinates dropped (no edge, or constant): {len(data.X.columns) - len(keep)}")
    return Dataset(data.X[keep], data.groups), edges, log


raw, edges, log = prepare_dataset(LAYER_FILES, SAMPLES_FILE, EDGES_FILE, DATA_DIR, GENES_IN)
print("\n".join(log))
print("groups:", raw.groups.value_counts().to_dict(), "| layers:", sorted({l for _, l in raw.X.columns}))
assert REFERENCE in set(raw.groups), f"REFERENCE={REFERENCE!r} is not one of {sorted(set(raw.groups))}"

# %% [markdown]
# ## 2. Check the data
#
# Read this before anything else. If `diagnose` raises a concern (small groups, missing layers, spread differences, prior signs
# contradicting the data) decide what to do about it **now** and write it down.

# %%
data, standardiser = raw.standardise()                 # pooled z-scores; use method="robust" if outliers are a concern
sheaf_for_checks = central_dogma(data.stalks, list(zip(edges.source, edges.target, edges.sign))) if edges is not None else None
for note in diagnose(data, sheaf_for_checks) or ["no concerns"]:
    print("-", note)

# %%
fig = viz.plot_data_overview(viz.compute_data_overview(data, sheaf_for_checks), sheaf_for_checks)
plt.show()

# %% [markdown]
# ## 3. Build the sheaf
#
# * **With a prior edge table** (recommended): `central_dogma` — relations from the signed edges and the layers each gene
#   has.
# * **Without a prior network:** `signed_coexpression` takes edges and signs from the pooled data. This is
#   circular by design (structure and test use the same samples) — state it in the methods.
# * **If direction matters** (several layers per gene): `matrix_maps` (Tutorial 03, section 7).

# %%
if edges is not None:
    sheaf = central_dogma(data.stalks, list(zip(edges.source, edges.target, edges.sign)))
    design = "central_dogma with a prior edge table"
else:
    sheaf, _edges = signed_coexpression(data, layer=sorted({l for _, l in data.X.columns})[0], density=0.10)
    design = "signed_coexpression (edges and signs from the pooled data — circular, report as such)"
print(design)
print(f"{len(data.stalks)} genes, {len(sheaf.coords)} coordinates, {len(sheaf.labels)} relations "
      f"({pd.Series(sheaf.kinds).value_counts().to_dict()})")

# %% [markdown]
# ## 4. SheafOmics analysis: weights, spectrum, cohomology, energy

# %%
w, r = sheaf.fit_weights(data)
eigenvalues, summary = sheaf.stats(w)
coh = sheaf.cohomology(w)
bad_signs = [lab for lab, rr, sg in zip(sheaf.labels, r, sheaf.signs) if np.sign(rr) != sg]
print("self-checks            :", all(sheaf.check(w).values()))
print("trace / gap / lambda_max: %.2f / %.3f / %.2f" % (summary["trace"], summary["gap"], summary["lambda_max"]))
print("H0 / H1                :", coh["h0"], "/", coh["h1"])
print("relations whose pooled correlation sign disagrees with the prior:", len(bad_signs), bad_signs[:4])

# %% [markdown]
# ## 5. Statistical tests
#
# ### 5a. Global and relation-level comparison (final result)

# %%
t0 = time.time()
result = compare_groups(sheaf, data, reference=REFERENCE, n_perm=N_PERM, seed=SEED)
print(f"{N_PERM} permutations in {time.time() - t0:.1f} s\n")
print(result.stats.round(4).to_string(index=False))
print(f"\nrelations with BH q < {Q}: {len(result.significant(Q))} of {len(result.relations)}")
result.significant(Q)[["label", "w_ref", "w_other", "w_diff", "p_w", "q_w"]].round(3)

# %% [markdown]
# ### 5b. Effect sizes with bootstrap intervals (relations flagged above)

# %%
Mraw = data.matrix(sheaf.coords)
in_ref = (data.groups == REFERENCE).to_numpy()
rng = np.random.default_rng(SEED + 1)
n_boot = 500
boot = np.empty((n_boot, len(sheaf.labels)))
for b in range(n_boot):
    ir = rng.integers(0, in_ref.sum(), in_ref.sum()); io = rng.integers(0, (~in_ref).sum(), (~in_ref).sum())
    boot[b] = sheaf.fit(Mraw[~in_ref][io]).w - sheaf.fit(Mraw[in_ref][ir]).w
lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
effects = result.relations[["label", "w_ref", "w_other", "w_diff", "q_w"]].assign(ci_low=lo, ci_high=hi)
flagged = effects[effects.q_w < Q].sort_values("w_diff", key=np.abs, ascending=False)
flagged.round(3)

# %% [markdown]
# ### 5c. Sensitivity to analyst choices
#
# A finding that appears only under one centering/correlation choice is fragile. Re-run the global test and the relation
# test under the reasonable alternatives and **report all of them**.

# %%
rows = []
for center in (True, "standardise"):
    for corr in ("pearson", "spearman"):
        rr_ = compare_groups(sheaf, data, reference=REFERENCE, n_perm=N_PERM_SENS, seed=SEED, center=center, corr=corr)
        rows.append({"center": str(center), "correlation": corr,
                     "Frobenius p": rr_.stats.set_index("statistic").loc["Frobenius distance", "p"],
                     f"relations q<{Q}": len(rr_.significant(Q)), "set": ", ".join(rr_.significant(Q)["label"])[:90]})
sens = pd.DataFrame(rows)
sens

# %% [markdown]
# ## 6. Figures

# %%
fig = viz.plot_relation_volcano(result, q=Q, backend="matplotlib", label_top=6)
viz.save_figure(fig, OUT / "volcano.png", dpi=200)
plt.show()

# %%
fig = viz.plot_multilayer_network(sheaf, result, backend="matplotlib", q_max=Q)
viz.save_figure(fig, OUT / "network.png", dpi=200)
plt.show()

# %%
t_energy = viz.compute_energy_tables(sheaf, data, result)
fig = viz.plot_gene_layer_energy(t_energy)
viz.save_figure(fig, OUT / "energy_gene_layer.png", dpi=200)
plt.show()

# %%
fig = viz.plot_spectra(viz.compute_spectral_tables(sheaf, data, result))
viz.save_figure(fig, OUT / "spectra.png", dpi=200)
plt.show()

# %% [markdown]
# `viz.write_viz_report(OUT / "report", result, sheaf, data)` writes all of these and more, plus an `index.html`
# (Tutorial 05, section 10).

# %% [markdown]
# ## 7. Interpretation
#
# `describe` assembles the numbers for a *results sentence* so that nothing is copied by hand. **You** write the biological
# meaning. Checklist for the real dataset:
#
# * Which relations changed, and is that biologically coherent with what is known about these genes?
# * Is a change in weight (a change in *correlation*) possibly secondary — e.g. a copy-number event raising mRNA variance,
#   which raises the mRNA–protein correlation? (README, *How to read this*.)
# * Which findings survive the sensitivity grid in 5c?
# * What would you expect under no effect, and how did the calibration/power simulation of Tutorial 04 look for a design
#   like yours?
# * What are the limits: sample size, missing layers, origin of the prior signs, batch effects, confounders
#   (age, sex, treatment)?

# %%
def describe(result, q=Q, n_perm=N_PERM, seed=SEED, effects=effects):
    fro = result.stats.set_index("statistic").loc["Frobenius distance"]
    sig = effects[effects.q_w < q].sort_values("q_w")
    top = "; ".join(f"{r.label} (Δ|r| = {r.w_diff:+.2f}, 95% CI {r.ci_low:+.2f} to {r.ci_high:+.2f}, q = {r.q_w:.3f})"
                    for r in sig.head(3).itertuples())
    return (f"Between {result.reference} (n = {result.params['n_ref']}) and {result.other} (n = {result.params['n_other']}) "
            f"the Frobenius distance between the group sheaf Laplacians was {fro['difference (other - reference)']:.2f} "
            f"(label-permutation p = {fro['p']:.4f}; B = {n_perm} permutations, seed {seed}, centered). "
            f"{len(sig)} of {len(effects)} relations changed their weight at BH q < {q}"
            + (f", the strongest being {top}." if len(sig) else "."))

print(describe(result))

# %% [markdown]
# *(When the data are synthetic, the sentence above is just a formatting demonstration.)*
#
# **Write your interpretation here:**
#
# > TODO — one paragraph per finding: what changed, how large (with the interval), how robust (5c), what it could mean, what
# > it cannot tell you.

# %% [markdown]
# ## 8. Comparison with a WGCNA-style analysis
#
# A reviewer will ask: *"What would a standard co-expression analysis say?"* SheafOmics ships a compact numpy version of the core
# WGCNA recipe (`compare_wgcna`, `detect_modules`, …) so that the two analyses use **the same data, centering and
# permutation scheme**. It is **not** the WGCNA R package and has not been benchmarked against it, so for a publication also
# run the original (R snippet below).
#
# Input: one samples × genes expression layer with group labels. In demo mode this is `data/module_demo` (75 genes, three
# modules, one dissolving in *Disease*); with real data it defaults to the RNA layer.

# %%
if EXPR_FILE is not None:
    expr = pd.read_csv(EXPR_FILE, index_col=0)
    expr_groups = pd.read_csv(EXPR_GROUPS_FILE, index_col=0).iloc[:, 0]
else:
    expr = data.X.xs("RNA", axis=1, level=1)
    expr_groups = data.groups
expr_groups = expr_groups.loc[expr.index]
print(f"expression matrix: {expr.shape[0]} samples x {expr.shape[1]} genes; groups {expr_groups.value_counts().to_dict()}")

# %%
wg = compare_wgcna(expr, expr_groups, power=None, n_perm=N_PERM_SENS, seed=SEED, reference=EXPR_REFERENCE)
scan = compare_scans(expr, expr_groups, densities=(0.02, 0.05, 0.1, 0.2, 0.3), metrics=("gap", "trace", "components"),
                     n_perm=N_PERM_SENS, seed=SEED, reference=EXPR_REFERENCE)
print("WGCNA-style baseline (soft-threshold power picked: %g)" % wg.power)
print(wg.stats.round(4).to_string(index=False))
print("\nSheafOmics density scan (threshold-free)")
print(scan.stats.round(4).to_string(index=False))
print(f"\ngenes with a significant connectivity change (BH q < {Q}): {len(wg.significant(Q))}")

# %%
fig = viz.plot_wgcna_comparison(wg, q=Q)
viz.save_figure(fig, OUT / "wgcna_baseline.png", dpi=200)
plt.show()

# %% [markdown]
# **Side by side.** The sheaf analysis (section 5) and the density scan answer *"did the dependence structure between
# coordinates change?"*; the WGCNA-style baseline answers *"did connectivity and module structure change?"*. Different
# questions can have different answers on the same data — in the synthetic study of Tutorial 05, for example, the density scan
# detected the dissolving module through its trace area while the global WGCNA-style distances (at several soft-threshold
# powers) did not, though the gene-level connectivity table did single out that module's genes.
#
# **Modules and traits** (optional). Here only the group indicator is used as a trait; add numeric traits (age, stage, ...) as extra columns for a real analysis:

# %%
labels = detect_modules(expr, method="tom", n_modules=3, seed=SEED)
eig = module_eigengenes(expr, labels)
indicator = pd.get_dummies(expr_groups).astype(float)
trait_tab = module_trait(eig, indicator)
print("genes per module:", labels.value_counts().sort_index().to_dict())
trait_tab.round(4)

# %% [markdown]
# **The original WGCNA (R), for the manuscript** — run outside this notebook on the exported matrix:

# %%
expr.to_csv(OUT / "expression_for_wgcna.csv")
expr_groups.rename("group").to_csv(OUT / "groups_for_wgcna.csv")
r_code = '''library(WGCNA)
expr   <- read.csv("expression_for_wgcna.csv", row.names = 1)        # samples x genes
sft    <- pickSoftThreshold(expr, powerVector = 1:20, networkType = "unsigned")
net    <- blockwiseModules(expr, power = sft$powerEstimate, TOMType = "unsigned", minModuleSize = 10)
table(net$colors)                                                     # module sizes
'''
(OUT / "wgcna_reference.R").write_text(r_code)
print(r_code)

# %% [markdown]
# ## 9. Reproducibility record
#
# One JSON file with everything needed to rerun and audit the analysis.

# %%
record = {
    "dataset": DATASET_NAME, "synthetic_stand_in": bool(USE_DEMO),
    "versions": {"python": platform.python_version(), "sheafomics": sheafomics.__version__, "numpy": np.__version__,
                 "pandas": pd.__version__},
    "parameters": {"reference": REFERENCE, "n_perm": N_PERM, "seed": SEED, "q": Q, "design": design,
                   "standardise": "z", "weight_rule": "abs", "center": True, **{k: v for k, v in result.params.items()
                                                                                  if k in ("corr", "n_relations", "n_coordinates", "n_ref", "n_other")}},
    "preparation_log": log,
    "input_sha256": {Path(k).name: v for k, v in file_hashes(input_files).items()},
    "global_tests": result.stats.assign(statistic=result.stats["statistic"]).round(6).to_dict(orient="records"),
    "relations_flagged": list(result.significant(Q)["label"]),
}
(OUT / "run_record.json").write_text(json.dumps(record, indent=2, default=str))
print("written:", sorted(p.name for p in OUT.iterdir()))

# %% [markdown]
# ### The same analysis from the command line
#
# For batch runs the CLI performs steps 1–5 from a config file and writes `summary.md`, `stats.csv`, `relations.csv`,
# `patient_energy.csv`, `figure.png` and `run.json`.

# %%
cfg = DATA_DIR / "config.json"
if cfg.exists():
    run = subprocess.run([sys.executable, "-m", "sheafomics", "run", str(cfg), "--out", str(OUT / "cli_run")],
                         capture_output=True, text=True)
    print(run.stdout.split("report written")[0].rstrip()[-500:] or run.stderr)
    print("\nreport written to outputs/06_case_study/cli_run")
    print("files:", sorted(p.name for p in (OUT / "cli_run").iterdir()))
else:
    print(f"no config.json in {DATA_DIR}; write one as in Tutorial 02, section 10")

# %% [markdown]
# ## 10. Before you claim anything
#
# - [ ] Data provenance recorded (accession, version, fingerprints) and **licence allows redistribution**.
# - [ ] Every sample/gene removed during preparation is logged (section 1–2).
# - [ ] Origin of the edge table and of every prior sign is documented.
# - [ ] ≥ 1000 permutations, seed fixed, centering stated.
# - [ ] Effect sizes with intervals reported next to q-values.
# - [ ] Sensitivity grid (5c) shown; fragile findings flagged as such.
# - [ ] WGCNA comparison framed correctly: the baseline here is a re-implementation; the R package was run separately.
# - [ ] Confounders (age, sex, batch, treatment) considered.
# - [ ] Statements are about **correlations and their changes**, not causes or mechanisms.
# - [ ] Synthetic and real results are never mixed in one figure or table.
