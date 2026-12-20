"""Spectral and cohomological visualization (``sheafomics.viz.spectral``).

For each of the two groups the sheaf Laplacian is fitted on the group's own samples (mean-centred, as in
``compare_groups``) and diagonalised. From it this file draws

* ``plot_spectra``            the full eigenvalue spectrum of both groups, the eigenvalue difference per index and the
                              empirical CDFs; the zero eigenvalues (the kernel) and the gaps are marked;
* ``plot_eigenvectors``       the lowest non-zero eigenvectors over genes x layers for both groups. These are the slowest
                              "modes": the patterns of gene-layer coordinates that disagree least with the relations.
                              Signs are aligned between groups; the title gives the overlap |<v_ref, v_other>|;
* ``plot_global_sections``    the exact global sections (kernel of the coboundary, H0): which combinations of gene-layer
                              coordinates stay globally consistent. For a scalar sheaf each connected component that is
                              balanced carries one section, drawn as a +/- pattern (red/blue) over its coordinates;
* ``plot_cohomology``         dim H0 and dim H1 of the two groups, also as a function of a weight threshold (relations with
                              weight <= threshold are removed), which shows how fast structure falls apart in each group.

Eigenvectors inside a degenerate eigenspace are not unique (they can rotate); the overlap in the titles tells you when a
mode is stable across groups. Global sections are made canonical per connected component for the same reason.
Dense eigendecomposition: up to ``max_coords`` coordinates (default 3000).

    from sheafomics.viz import plot_spectral_report
    tables, figs = plot_spectral_report(sheaf, data, result, save_prefix="spec")     # four PNG files

Works with ``Sheaf`` and ``MapSheaf``. ``compute_spectral_tables`` needs only numpy, pandas and scipy; the plots need
Matplotlib (optional).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from ..cohomology import cohomology, global_sections
from ._adapters import genes_and_layers
from ._backends import require_matplotlib, resolve_backend
from ._common import C_OTH, C_REF, resolve_groups, two_group_labels

__all__ = ["SpectralTables", "compute_spectral_tables", "plot_spectra", "plot_eigenvectors", "plot_global_sections",
           "plot_cohomology", "plot_spectral_report"]


@dataclass
class SpectralTables:
    reference: str
    other: str
    coords: list
    genes: list
    layers: list
    eigenvalues: dict            # group -> ascending eigenvalues
    eigenvectors: dict           # group -> N x N matrix (columns)
    kernel_dim: dict             # group -> number of (numerically) zero eigenvalues
    sections: dict               # group -> list of (component size, vector N) canonical global sections
    cohomology: pd.DataFrame     # group, threshold, h0, h1, rows
    deltas: dict = field(default_factory=dict)
    weights: dict = field(default_factory=dict)


def _kdim(lam, tol=1e-9) -> int:
    return int((lam <= tol * max(float(lam[-1]), 1.0)).sum())


def _canonical_sections(delta, w, coords, tol=1e-9) -> list:
    """One section per balanced connected component (unit norm, largest entry positive), as (size, N-vector)."""
    D = sp.csr_matrix(delta, dtype=float)
    D = D[np.asarray(w, float) > tol]
    N = D.shape[1]
    K = global_sections(D, None, tol)
    if K.shape[1] == 0:
        return []
    _, lab = connected_components(abs(D).T @ abs(D), directed=False)
    out = []
    for c in np.unique(lab):
        idx = np.where(lab == c)[0]
        U, s, _ = np.linalg.svd(K[idx, :], full_matrices=False)
        if s[0] > 1e-6:
            v = np.zeros(N)
            v[idx] = U[:, 0]
            v /= np.linalg.norm(v)
            if v[np.argmax(np.abs(v))] < 0:
                v = -v
            out.append((len(idx), v))
    return out


def compute_spectral_tables(sheaf, data, result=None, reference: str | None = None, rule: str = "abs",
                            corr: str = "pearson", center: bool = True, thresholds=None, max_coords: int = 3000,
                            **weight_kw) -> SpectralTables:
    """Fit one Laplacian per group and diagonalise it. ``result`` (a ``compare_groups`` result) supplies the group
    names, the rule and the correlation type. ``thresholds``: weight thresholds for the cohomology curves
    (default 0 to 0.6 in 13 steps)."""
    labels = two_group_labels(data.groups)
    if len(sheaf.coords) > max_coords:
        raise ValueError(f"{len(sheaf.coords)} coordinates: too many for a dense eigendecomposition (max_coords={max_coords})")
    if result is not None:
        ref, oth = result.reference, result.other
        rule, corr = result.params.get("rule", rule), result.params.get("corr", corr)
    else:
        ref, oth = resolve_groups(labels, reference)
    M = data.matrix(sheaf.coords)
    in_ref = (data.groups == ref).to_numpy()
    thr = np.linspace(0.0, 0.6, 13) if thresholds is None else np.asarray(thresholds, float)
    lam, vec, kd, sec, rows, deltas, ws = {}, {}, {}, {}, [], {}, {}
    for g, mask in ((ref, in_ref), (oth, ~in_ref)):
        Mg = M[mask]
        if center:
            Mg = Mg - np.nanmean(Mg, axis=0)
        fit = sheaf.fit(Mg, rule, corr, **weight_kw)
        L = fit.laplacian().toarray()
        lv, V = np.linalg.eigh((L + L.T) / 2)
        lam[g], vec[g] = np.clip(lv, 0, None), V
        kd[g] = _kdim(lam[g])
        sec[g] = _canonical_sections(fit.delta, fit.w, sheaf.coords)
        deltas[g], ws[g] = fit.delta, fit.w
        for t in thr:
            c = cohomology(fit.delta, fit.w, tol=max(float(t), 1e-9), sparse=False)
            rows.append({"group": g, "threshold": float(t), "h0": c["h0"], "h1": c["h1"], "rows": c["rows"]})
    genes, layers = genes_and_layers(sheaf)
    return SpectralTables(ref, oth, list(sheaf.coords), genes, layers, lam, vec, kd, sec, pd.DataFrame(rows), deltas, ws)


def _grid(t: SpectralTables, v) -> np.ndarray:
    G = np.full((len(t.genes), len(t.layers)), np.nan)
    gi, li = {g: i for i, g in enumerate(t.genes)}, {l: i for i, l in enumerate(t.layers)}
    for (g, l), x in zip(t.coords, v):
        G[gi[g], li[l]] = x
    return G


def _heat(ax, G, t, vmax, title, cmap="RdBu_r", annotate=False):
    from ._mpl import heatmap
    return heatmap(ax, G, t.genes, t.layers, cmap=cmap, vmin=-vmax, vmax=vmax, title=title, annotate=annotate)


def plot_spectra(t: SpectralTables, backend: str = "matplotlib"):
    """Eigenvalue spectra of both groups (symlog scale so the zero eigenvalues show), their difference per index and the ECDFs.
    ``backend="plotly"`` gives an interactive version (linear scale)."""
    if resolve_backend(backend, ("matplotlib", "plotly"), "plot_spectra") == "plotly":
        from .interactive import spectra_plotly
        return spectra_plotly(t)
    plt = require_matplotlib("spectral figure")
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    ref, oth = t.reference, t.other
    lr, lo = t.eigenvalues[ref], t.eigenvalues[oth]
    thin = max(float(max(lr[lr > 0].min(initial=1.0), lo[lo > 0].min(initial=1.0))), 1e-6)
    for lam, name, c in ((lr, ref, C_REF), (lo, oth, C_OTH)):
        axs[0].plot(np.arange(len(lam)), lam, "-", color=c, label=f"{name} (kernel dim {t.kernel_dim[name]})", lw=1.6)
        nz = lam[t.kernel_dim[name]] if t.kernel_dim[name] < len(lam) else np.nan
        axs[0].axhline(nz, color=c, ls=":", lw=0.8)
    axs[0].set_yscale("symlog", linthresh=thin / 10)
    axs[0].set_ylim(bottom=0)
    axs[0].set_xlabel("eigenvalue index"); axs[0].set_ylabel("eigenvalue")
    axs[0].set_title("Laplacian spectrum (dotted: smallest non-zero = gap)", fontsize=9)
    axs[0].legend(frameon=False, fontsize=8)
    d = lo - lr
    axs[1].bar(np.arange(len(d)), d, color=[C_OTH if x > 0 else C_REF for x in d], width=1.0)
    axs[1].axhline(0, color="black", lw=0.8)
    axs[1].set_xlabel("eigenvalue index"); axs[1].set_title(f"difference ({oth} - {ref}) at equal index", fontsize=9)
    for lam, name, c in ((lr, ref, C_REF), (lo, oth, C_OTH)):
        axs[2].step(np.sort(lam), np.arange(1, len(lam) + 1) / len(lam), where="post", color=c, label=name)
    axs[2].set_xlabel("eigenvalue"); axs[2].set_ylabel("fraction of eigenvalues <= x")
    axs[2].set_title("empirical CDF of the spectrum", fontsize=9); axs[2].legend(frameon=False, fontsize=8)
    return fig


def plot_eigenvectors(t: SpectralTables, n_modes: int = 4):
    """The ``n_modes`` lowest non-zero eigenvectors over genes x layers; row 1 reference, row 2 other (sign aligned to
    the reference). Titles show the eigenvalue and, for the other group, the overlap with the reference mode of the same rank."""
    plt = require_matplotlib("spectral figure")
    ref, oth = t.reference, t.other
    kr, ko = t.kernel_dim[ref], t.kernel_dim[oth]
    n = max(1, min(n_modes, len(t.coords) - max(kr, ko)))
    fig, axs = plt.subplots(2, n, figsize=(3.1 * n + 1, 0.3 * len(t.genes) * 2 + 3.2), squeeze=False, layout="constrained")
    for j in range(n):
        vr, vo = t.eigenvectors[ref][:, kr + j], t.eigenvectors[oth][:, ko + j]
        ov = float(abs(vr @ vo))
        if vr @ vo < 0:
            vo = -vo
        vm = max(float(np.abs(vr).max()), float(np.abs(vo).max()), 1e-9)
        im = _heat(axs[0, j], _grid(t, vr), t, vm, f"{ref}: mode {j + 1}, lambda = {t.eigenvalues[ref][kr + j]:.3g}")
        _heat(axs[1, j], _grid(t, vo), t, vm, f"{oth}: lambda = {t.eigenvalues[oth][ko + j]:.3g}, overlap {ov:.2f}")
        fig.colorbar(im, ax=axs[:, j], fraction=0.05, pad=0.02)
        if j:
            for a in axs[:, j]:
                a.set_yticklabels([])
    return fig


def plot_global_sections(t: SpectralTables, max_sections: int = 6):
    """Exact global sections per group (rows) as +/- patterns over genes x layers; grey = coordinate not in the component."""
    plt = require_matplotlib("spectral figure")
    groups = (t.reference, t.other)
    n = max(1, min(max_sections, max(len(t.sections[g]) for g in groups)))
    fig, axs = plt.subplots(2, n, figsize=(2.9 * n + 1, 0.3 * len(t.genes) * 2 + 3.2), squeeze=False, layout="constrained")
    for r, g in enumerate(groups):
        for j in range(n):
            ax = axs[r, j]
            if j < len(t.sections[g]):
                size, v = t.sections[g][j]
                G = _grid(t, np.where(np.abs(v) > 1e-9, v, np.nan))
                _heat(ax, G, t, float(np.abs(v).max()), f"{g}: section {j + 1} ({size} coordinates)")
            else:
                ax.axis("off")
                if j == 0:
                    ax.text(0.5, 0.5, f"{g}: no exact global section\n(every component is frustrated\nor not consistent)",
                            ha="center", va="center", fontsize=9)
    fig.suptitle(f"global sections (H0): dim {len(t.sections[t.reference])} in {t.reference}, "
                 f"{len(t.sections[t.other])} in {t.other}", fontsize=10)
    return fig


def plot_cohomology(t: SpectralTables):
    """dim H0 and dim H1 of the two groups, and both against the weight threshold (relations at or below it are removed)."""
    plt = require_matplotlib("spectral figure")
    fig, axs = plt.subplots(1, 3, figsize=(13, 4), layout="constrained", gridspec_kw={"width_ratios": [1, 1.4, 1.4]})
    c = t.cohomology
    base = c[c["threshold"] == c["threshold"].min()].set_index("group")
    x = np.arange(2)
    for i, (g, col) in enumerate(((t.reference, C_REF), (t.other, C_OTH))):
        axs[0].bar(x + (i - 0.5) * 0.38, [base.loc[g, "h0"], base.loc[g, "h1"]], 0.36, color=col, label=g)
    axs[0].set_xticks(x); axs[0].set_xticklabels(["dim H0", "dim H1"]); axs[0].legend(frameon=False, fontsize=8)
    axs[0].set_title("cohomology of the fitted sheaf", fontsize=9)
    for ax, key in ((axs[1], "h0"), (axs[2], "h1")):
        for g, col in ((t.reference, C_REF), (t.other, C_OTH)):
            s = c[c["group"] == g]
            ax.step(s["threshold"], s[key], where="post", color=col, label=g, lw=1.8)
        ax.set_xlabel("weight threshold (relations <= threshold removed)")
        ax.set_ylabel(f"dim {key.upper()}"); ax.set_title(f"dim {key.upper()} vs weight threshold", fontsize=9)
    return fig


def plot_spectral_report(sheaf, data, result=None, save_prefix: str | None = None, n_modes: int = 4, **kwargs):
    """Tables and the four figures; saves ``<prefix>_{spectra,eigenvectors,sections,cohomology}.png`` if given.
    Returns ``(SpectralTables, {name: figure})``. Extra keyword arguments go to :func:`compute_spectral_tables`."""
    t = compute_spectral_tables(sheaf, data, result, **kwargs)
    figs = {"spectra": plot_spectra(t), "eigenvectors": plot_eigenvectors(t, n_modes),
            "sections": plot_global_sections(t), "cohomology": plot_cohomology(t)}
    if save_prefix:
        for k, f in figs.items():
            f.savefig(f"{save_prefix}_{k}.png", dpi=150, bbox_inches="tight")
    return t, figs
