"""Gene-by-layer energy heatmaps and gene ranking (``sheafomics.viz.energy``).

Energy is how badly a sample violates the sheaf: for relation ``r`` it is ``w_r (D x)_r^2`` on the pooled fit, and a
sample's total energy is the sum over relations (the quantity ``compare_groups`` reports as patient energy). This file
splits it down to genes and layers so you can see *where* two groups differ, not only whether the Laplacian changes.

Attribution: every relation shares its energy equally between its two endpoint coordinates (gene, layer), so the unit
energies add up exactly to the sample's total energy (checked). For a ``MapSheaf`` the rows of a matrix-map edge are
attributed to the two genes under the unit ``(map)``; within-gene rows go to their layers.

Outputs (``compute_energy_tables``):  gene x layer mean energy per group and their difference, sample x gene energies,
a gene ranking (and a gene-layer ranking) with the group difference, its 95% CI (Welch), the share of the total
difference, a Mann-Whitney p-value and its BH q-value, and the per-sample totals with the AUC.

    from sheafomics.viz import plot_energy_report
    tables, figs = plot_energy_report(sheaf, data, result, save_prefix="energy")      # four PNG files
    print(tables.gene_ranking.head(10))

Plots: ``plot_gene_layer_energy`` (reference | other | difference), ``plot_sample_gene_energy`` (samples grouped,
colour clipped at a percentile because energies are heavy tailed), ``plot_group_energy`` (total energy per group),
``plot_gene_ranking`` (largest group differences with CIs). The Mann-Whitney p-values are descriptive: they compare
sample-level energies from one pooled fit and are not a replacement for the permutation tests of ``compare_groups``.

``compute_energy_tables`` needs only numpy, pandas and scipy; the plots need Matplotlib (optional).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import mannwhitneyu

from ..sheaf import energies_from_fit
from ._adapters import row_endpoints
from ._backends import require_matplotlib, resolve_backend
from ._common import C_OTH, C_REF, fdr_bh, resolve_groups, two_group_labels

__all__ = ["EnergyTables", "compute_energy_tables", "plot_gene_layer_energy", "plot_sample_gene_energy",
           "plot_group_energy", "plot_gene_ranking", "plot_energy_report"]
MAP_UNIT = "(map)"


@dataclass
class EnergyTables:
    reference: str
    other: str
    gene_layer: dict              # group -> DataFrame genes x layers (mean energy)
    gene_layer_diff: pd.DataFrame  # other - reference
    sample_gene: pd.DataFrame     # samples x genes
    groups: pd.Series             # group label per sample (index = samples)
    gene_ranking: pd.DataFrame    # per gene, ordered by |difference|
    unit_ranking: pd.DataFrame    # per (gene, layer), ordered by |difference|
    patient: pd.DataFrame         # sample, group, energy
    patient_stats: dict = field(default_factory=dict)


def _row_units(sheaf) -> list:
    """Per relation row, its two energy units ``(gene, layer)`` (``(gene, "(map)")`` for matrix-map rows)."""
    return row_endpoints(sheaf, MAP_UNIT)


def _group_stats(E: pd.DataFrame, in_ref: np.ndarray) -> pd.DataFrame:
    """Per column: mean energy in each group, difference (other - reference), 95% CI half-width, p, q."""
    A, B = E.to_numpy()[in_ref], E.to_numpy()[~in_ref]
    m0, m1 = A.mean(axis=0), B.mean(axis=0)
    se = np.sqrt(A.var(axis=0, ddof=1) / len(A) + B.var(axis=0, ddof=1) / len(B))
    p = np.ones(E.shape[1])
    for j in range(E.shape[1]):
        if np.ptp(np.concatenate([A[:, j], B[:, j]])) > 0:
            p[j] = mannwhitneyu(B[:, j], A[:, j], alternative="two-sided").pvalue
    d = m1 - m0
    tot = float(np.abs(d).sum())
    return pd.DataFrame({"E_ref": m0, "E_other": m1, "diff": d, "ci95": 1.96 * se,
                         "share_of_difference": d / tot if tot > 0 else 0.0,
                         "p": p, "q": fdr_bh(p)}, index=E.columns)


def compute_energy_tables(sheaf, data, result=None, rule: str = "abs", corr: str = "pearson",
                          reference: str | None = None, **weight_kw) -> EnergyTables:
    """Energy tables for a two-group dataset. ``result`` (a ``compare_groups`` result) supplies the group names, the rule
    and the correlation type; without it ``reference`` defaults to "Normal" or the first label."""
    labels = two_group_labels(data.groups)
    if result is not None:
        ref, oth = result.reference, result.other
        rule, corr = result.params.get("rule", rule), result.params.get("corr", corr)
    else:
        ref, oth = resolve_groups(labels, reference)
    M = data.matrix(sheaf.coords)
    fit = sheaf.fit(M, rule, corr, **weight_kw)
    rowE, total, _ = energies_from_fit(M, fit)
    ends = _row_units(sheaf)
    if len(ends) != rowE.shape[1]:
        raise ValueError("sheaf rows and energies do not match")
    units = list(dict.fromkeys(u for pair in ends for u in pair))
    ui = {u: i for i, u in enumerate(units)}
    S = sp.lil_matrix((len(ends), len(units)))
    for r, (a, b) in enumerate(ends):
        S[r, ui[a]] += 0.5
        S[r, ui[b]] += 0.5
    E = pd.DataFrame(np.asarray(rowE @ S.tocsr()), index=data.X.index,
                     columns=pd.MultiIndex.from_tuples(units, names=["gene", "layer"]))
    if not np.allclose(E.sum(axis=1), total, rtol=1e-8, atol=1e-10):
        raise RuntimeError("unit energies do not add up to the sample energies")
    groups = pd.Series(data.groups.to_numpy(), index=data.X.index)
    in_ref = (groups == ref).to_numpy()
    layers = list(dict.fromkeys(l for _, l in units))
    gl = {}
    for g, mask in ((ref, in_ref), (oth, ~in_ref)):
        gl[g] = E[mask].mean().unstack("layer").reindex(columns=layers)
    genes = list(dict.fromkeys(g for g, _ in units))
    for g in gl:
        gl[g] = gl[g].reindex(genes)
    sample_gene = E.T.groupby(level="gene", sort=False).sum().T
    gene_rank = _group_stats(sample_gene, in_ref)
    gene_rank = gene_rank.reindex(gene_rank["diff"].abs().sort_values(ascending=False).index)
    gene_rank.insert(0, "rank", np.arange(1, len(gene_rank) + 1))
    unit_rank = _group_stats(E, in_ref)
    unit_rank = unit_rank.reindex(unit_rank["diff"].abs().sort_values(ascending=False).index)
    pat = pd.DataFrame({"sample": data.X.index, "group": groups.to_numpy(), "energy": total})
    x, y = total[in_ref], total[~in_ref]
    auc = float(mannwhitneyu(y, x).statistic / (len(x) * len(y)))
    stats = {"mean_ref": float(x.mean()), "mean_other": float(y.mean()), "auc": auc,
             "p": float(mannwhitneyu(y, x, alternative="two-sided").pvalue)}
    return EnergyTables(ref, oth, gl, gl[oth] - gl[ref], sample_gene, groups, gene_rank, unit_rank, pat, stats)


def _heat(ax, M, rows, cols, cmap, vmin, vmax, title, annotate=True):
    from ._mpl import heatmap
    return heatmap(ax, M, rows, cols, cmap=cmap, vmin=vmin, vmax=vmax, title=title, annotate=annotate, fmt=".2g",
                   max_annotate=150)


def plot_gene_layer_energy(t: EnergyTables, max_genes: int = 30, cmap: str = "magma_r", diff_cmap: str = "RdBu_r",
                           annotate: bool = True, backend: str = "matplotlib"):
    """Gene x layer heatmaps: reference and other (shared scale) and their difference (symmetric scale). Genes are
    ordered by the size of their total energy difference; grey cells are layers the gene does not have.
    ``backend="plotly"`` gives an interactive version (colour maps are fixed there)."""
    if resolve_backend(backend, ("matplotlib", "plotly"), "plot_gene_layer_energy") == "plotly":
        from .interactive import energy_heatmaps_plotly
        return energy_heatmaps_plotly(t, max_genes, annotate)
    plt = require_matplotlib("energy figure")
    genes = [g for g in t.gene_ranking.index[:max_genes]]
    A, B, D = (t.gene_layer[t.reference].loc[genes], t.gene_layer[t.other].loc[genes], t.gene_layer_diff.loc[genes])
    hi = max(float(np.nanmax(A.to_numpy())), float(np.nanmax(B.to_numpy())), 1e-12)
    dv = max(float(np.nanmax(np.abs(D.to_numpy()))), 1e-12)
    fig, axs = plt.subplots(1, 3, figsize=(13, 0.32 * len(genes) + 2.2), layout="constrained", sharey=True)
    cols = list(A.columns)
    im = _heat(axs[0], A.to_numpy(), genes, cols, cmap, 0, hi, f"{t.reference}: mean energy", annotate)
    _heat(axs[1], B.to_numpy(), genes, cols, cmap, 0, hi, f"{t.other}: mean energy", annotate)
    fig.colorbar(im, ax=axs[1], fraction=0.05, pad=0.02)
    imd = _heat(axs[2], D.to_numpy(), genes, cols, diff_cmap, -dv, dv, f"difference ({t.other} - {t.reference})", annotate)
    fig.colorbar(imd, ax=axs[2], fraction=0.05, pad=0.02)
    return fig


def plot_sample_gene_energy(t: EnergyTables, max_genes: int = 30, clip_percentile: float = 95.0, cmap: str = "magma_r"):
    """Sample x gene energy heatmap: samples grouped (reference first) and sorted by total energy, genes by group
    difference. The colour scale is clipped at ``clip_percentile`` of the plotted values."""
    plt = require_matplotlib("energy figure")
    genes = list(t.gene_ranking.index[:max_genes])
    tot = t.sample_gene.sum(axis=1)
    order = []
    for g in (t.reference, t.other):
        idx = t.groups.index[(t.groups == g).to_numpy()]
        order += list(tot[idx].sort_values(ascending=False).index)
    M = t.sample_gene.loc[order, genes].to_numpy()
    vmax = float(np.percentile(M, clip_percentile)) or float(M.max()) or 1.0
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 7), gridspec_kw={"width_ratios": [0.04, 1]}, layout="constrained",
                                 sharey=True)
    code = np.array([[0 if t.groups[s] == t.reference else 1] for s in order])
    from matplotlib.colors import ListedColormap
    a0.imshow(code, aspect="auto", cmap=ListedColormap([C_REF, C_OTH]), vmin=0, vmax=1)
    a0.set_xticks([]); a0.set_yticks([])
    n_ref = int((t.groups == t.reference).sum())
    im = a1.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
    a1.axhline(n_ref - 0.5, color="white", lw=2)
    a1.set_xticks(range(len(genes))); a1.set_xticklabels(genes, rotation=60, ha="right", fontsize=8)
    if len(order) <= 40:
        a1.set_yticks(range(len(order))); a1.set_yticklabels(order, fontsize=6)
    a1.set_title(f"sample energy by gene (colour clipped at the {clip_percentile:g}th percentile)  |  "
                 f"{t.reference} (blue, top) / {t.other} (orange, bottom)", fontsize=9)
    fig.colorbar(im, ax=a1, fraction=0.03, pad=0.01, label="energy", extend="max")
    return fig


def plot_group_energy(t: EnergyTables):
    """Total energy per sample in the two groups (box + points) with the mean difference, AUC and Mann-Whitney p."""
    plt = require_matplotlib("energy figure")
    fig, ax = plt.subplots(figsize=(4.8, 4.6), layout="constrained")
    rng = np.random.default_rng(0)
    for i, (g, c) in enumerate(((t.reference, C_REF), (t.other, C_OTH))):
        v = t.patient.loc[t.patient["group"] == g, "energy"].to_numpy()
        ax.boxplot([v], positions=[i], widths=0.5, showfliers=False, medianprops=dict(color="black"))
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=14, color=c, alpha=0.7, zorder=3)
        ax.scatter([i], [v.mean()], marker="D", s=40, color="white", edgecolor="black", zorder=4)
    ax.set_xticks([0, 1]); ax.set_xticklabels([t.reference, t.other])
    s = t.patient_stats
    ax.set_ylabel("total sample energy")
    ax.set_title(f"mean {s['mean_ref']:.3g} -> {s['mean_other']:.3g}   AUC = {s['auc']:.2f}   p = {s['p']:.2g}", fontsize=9)
    return fig


def plot_gene_ranking(t: EnergyTables, top: int = 15, q: float = 0.05, backend: str = "matplotlib"):
    """Genes with the largest energy difference (other - reference) with 95% CIs; ``*`` marks BH q < ``q``.
    ``backend="plotly"`` gives an interactive version."""
    if resolve_backend(backend, ("matplotlib", "plotly"), "plot_gene_ranking") == "plotly":
        from .interactive import gene_ranking_plotly
        return gene_ranking_plotly(t, top, q)
    plt = require_matplotlib("energy figure")
    r = t.gene_ranking.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 0.32 * len(r) + 1.6), layout="constrained")
    ax.barh(range(len(r)), r["diff"], xerr=r["ci95"], color=[C_OTH if d > 0 else C_REF for d in r["diff"]], ecolor="#333",
            capsize=2)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(r)))
    ax.set_yticklabels([f"{g}{' *' if qq < q else ''}" for g, qq in zip(r.index, r["q"])], fontsize=9)
    ax.set_xlabel(f"mean energy difference ({t.other} - {t.reference})")
    ax.set_title("genes contributing most to the energy difference", fontsize=10)
    return fig


def plot_energy_report(sheaf, data, result=None, save_prefix: str | None = None, **kwargs):
    """Compute the tables and draw the four figures; saves ``<prefix>_{gene_layer,sample_gene,group,ranking}.png`` if given.
    Returns ``(EnergyTables, {name: figure})``. Extra keyword arguments go to :func:`compute_energy_tables`."""
    t = compute_energy_tables(sheaf, data, result, **kwargs)
    figs = {"gene_layer": plot_gene_layer_energy(t), "sample_gene": plot_sample_gene_energy(t),
            "group": plot_group_energy(t), "ranking": plot_gene_ranking(t)}
    if save_prefix:
        for k, f in figs.items():
            f.savefig(f"{save_prefix}_{k}.png", dpi=150, bbox_inches="tight")
    return t, figs
