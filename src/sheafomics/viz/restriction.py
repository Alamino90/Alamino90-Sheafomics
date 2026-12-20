"""Matrix-valued restriction-map visualization (``sheafomics.viz.restriction``).

For an edge (u, v) of a ``MapSheaf`` the relation between the layers of u and the layers of v is a matrix map. For each
group this module estimates the map, draws the two group maps as heatmaps with a third panel for their difference, and
adds a summary panel (strengths and principal angles).

What is drawn as "the map" (always ``du x dv``, rows = layers of u, columns = layers of v, "effect of v on u"):

* ``cca``         ``T = pinv(A') B'``: the transfer map v -> u through the canonical edge stalk (``A'x_u = B'x_v``).
                  It does not change when canonical vectors flip sign or are mixed by an orthogonal matrix
                  (``A -> AQ, B -> BQ``), which is the non-uniqueness of canonical vectors. Raw canonical vectors
                  therefore should not be compared across groups; this file never does.
* ``regression``  the ridge regression matrix ``B`` in ``x_u ~ B x_v``.
* ``procrustes``  ``Omega'`` for ``x_u ~ Omega' x_v`` (orthogonal; for 2 x 2 maps the rotation angle is reported).

Principal angles (CCA): the edge constraint rows ``a_i'x_u - b_i'x_v`` span a subspace of R^(du+dv), the column space of
``[A; -B]``. Its principal angles between two groups are 0 when the groups define the same constraints and up to 90
degrees when they are unrelated. They are unchanged by sign flips and rotations of the canonical pairs. (The
spans of ``A`` alone would be useless here: with ``k = du`` they are all of R^du, so the angles are always 0.)

Maps are estimated after z-scoring every coordinate within its group (``standardise=True``), so the heatmaps compare
correlation structure, not variances. Use ``standardise=False`` to keep the data scale.

    from sheafomics.viz import plot_restriction_maps, rank_restriction_edges
    fig, maps = plot_restriction_maps(data, sheaf=map_sheaf, reference="Normal", save="maps.png")
    print(rank_restriction_edges(data, sheaf=map_sheaf))

The estimators come from ``sheafomics.maps``. The tables (``compare_restriction_maps``, ``rank_restriction_edges``) need
only numpy, pandas and scipy; drawing needs Matplotlib (optional).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ..maps import cca, procrustes, regression
from ._adapters import map_edge_specs
from ._backends import require_matplotlib
from ._common import C_OTH, C_REF, resolve_groups, two_group_labels

__all__ = ["EdgeMaps", "principal_angles", "edges_from_mapsheaf", "compare_restriction_maps", "rank_restriction_edges",
           "plot_restriction_maps"]
METHODS = ("cca", "regression", "procrustes")


@dataclass
class EdgeMaps:
    u: str
    v: str
    method: str
    layers_u: list
    layers_v: list
    groups: tuple                 # (reference, other)
    maps: dict                    # group -> (du x dv) map
    strength: dict                # group -> 1-D array (canonical correlations / multiple R per u-layer / Procrustes fit)
    strength_labels: list
    diff: np.ndarray              # maps[other] - maps[reference]
    angles_deg: np.ndarray | None = None      # principal angles of the CCA constraint subspaces (ascending)
    extra: dict = field(default_factory=dict)

    @property
    def frobenius(self) -> float:
        return float(np.linalg.norm(self.diff))

    @property
    def relative_change(self) -> float:
        """||difference|| / mean(||map_reference||, ||map_other||)."""
        d = np.mean([np.linalg.norm(m) for m in self.maps.values()])
        return float(self.frobenius / d) if d > 0 else float("nan")


def principal_angles(P: np.ndarray, Q: np.ndarray, degrees: bool = True) -> np.ndarray:
    """Principal angles (ascending) between the column spaces of ``P`` and ``Q`` (same number of rows)."""
    def basis(M):
        U, s, _ = np.linalg.svd(np.atleast_2d(M), full_matrices=False)
        return U[:, s > 1e-10 * max(float(s.max()), 1e-300)]
    a = np.arccos(np.clip(np.linalg.svd(basis(P).T @ basis(Q), compute_uv=False), -1.0, 1.0))
    a = np.sort(a)
    return np.degrees(a) if degrees else a


def edges_from_mapsheaf(sheaf) -> list:
    """Edge specifications (u, v, method, layers, n_components, ridge) read from a ``MapSheaf``."""
    return map_edge_specs(sheaf)


def _estimate(Xu, Xv, method, k, ridge):
    """-> (map v->u, strength, strength labels, constraint basis or None, extra)."""
    if method == "cca":
        A, B, rho = cca(Xu, Xv, k, ridge)
        T = np.linalg.pinv(A.T) @ B.T
        return T, rho, [f"cca{i + 1}" for i in range(len(rho))], np.vstack([A, -B]), {}
    if method == "regression":
        B, R = regression(Xu, Xv, ridge)
        return B, R, [f"R(u{i + 1})" for i in range(len(R))], None, {}
    Om, s = procrustes(Xu, Xv)
    T = Om.T
    extra = {}
    if T.shape == (2, 2):
        extra = {"rotation_deg": float(np.degrees(np.arctan2(T[1, 0], T[0, 0]))), "reflection": bool(np.linalg.det(T) < 0)}
    return T, np.array([s]), ["fit"], None, extra


def compare_restriction_maps(data, u: str, v: str, method: str = "cca", reference: str | None = None, layers_u=None,
                             layers_v=None, n_components: int | None = None, ridge: float = 1e-6, corr: str = "pearson",
                             standardise: bool = True) -> EdgeMaps:
    """Estimate the (u, v) map in each of the two groups of ``data`` and compare them (see the module docstring)."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    ref, oth = resolve_groups(two_group_labels(data.groups), reference)
    lu = list(layers_u) if layers_u is not None else list(data.stalks[u])
    lv = list(layers_v) if layers_v is not None else list(data.stalks[v])
    Xall = data.matrix([(u, l) for l in lu] + [(v, l) for l in lv])
    k = min(len(lu), len(lv), n_components or 10 ** 9)
    out, strengths, bases, extras = {}, {}, {}, {}
    for g in (ref, oth):
        X = Xall[(data.groups == g).to_numpy()]
        X = X[~np.isnan(X).any(axis=1)]
        if len(X) < max(10, 3 * X.shape[1]):
            raise ValueError(f"edge {u}-{v}, group {g}: only {len(X)} complete samples")
        if corr == "spearman":
            X = rankdata(X, axis=0)
        if standardise:
            sd = X.std(axis=0)
            X = (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
        out[g], strengths[g], slabels, bases[g], extras[g] = _estimate(X[:, :len(lu)], X[:, len(lu):], method, k, ridge)
    ang = principal_angles(bases[ref], bases[oth]) if method == "cca" else None
    extra = {f"{key}[{g}]": val for g in (ref, oth) for key, val in extras[g].items()}
    return EdgeMaps(u, v, method, lu, lv, (ref, oth), out, strengths, slabels, out[oth] - out[ref], ang, extra)


def _specs(data, edges, sheaf, method, layers, n_components, ridge):
    if edges is None:
        if sheaf is None:
            raise ValueError("give edges=[(u, v), ...] or a MapSheaf")
        return edges_from_mapsheaf(sheaf)
    return [dict(u=e[0], v=e[1], method=method, layers_u=layers, layers_v=layers, n_components=n_components, ridge=ridge)
            for e in edges]


def _all_maps(data, edges, sheaf, method, reference, layers, n_components, ridge, corr, standardise) -> list:
    res = []
    for sp in _specs(data, edges, sheaf, method, layers, n_components, ridge):
        try:
            res.append(compare_restriction_maps(data, reference=reference, corr=corr, standardise=standardise, **sp))
        except ValueError as exc:
            warnings.warn(f"skipped {sp['u']}-{sp['v']}: {exc}", UserWarning, stacklevel=3)
    return res


def _table(maps) -> pd.DataFrame:
    rows = [{"edge": f"{m.u}-{m.v}", "method": m.method, "frobenius": m.frobenius, "relative_change": m.relative_change,
             "max_angle_deg": float(m.angles_deg.max()) if m.angles_deg is not None else np.nan,
             "max_strength_change": float(np.max(np.abs(m.strength[m.groups[1]] - m.strength[m.groups[0]]))), **m.extra}
            for m in maps]
    return pd.DataFrame(rows)


def rank_restriction_edges(data, edges=None, sheaf=None, method: str = "cca", reference: str | None = None, layers=None,
                           n_components=None, ridge: float = 1e-6, corr: str = "pearson", standardise: bool = True,
                           by: str = "frobenius") -> pd.DataFrame:
    """Edges ordered by how much their map changed (``by``: ``"frobenius"``, ``"relative_change"`` or ``"max_angle_deg"``)."""
    t = _table(_all_maps(data, edges, sheaf, method, reference, layers, n_components, ridge, corr, standardise))
    return t.sort_values(by, ascending=False, ignore_index=True) if len(t) else t


def _heat(ax, M, rows, cols, vlim, cmap, annotate, title):
    from ._mpl import heatmap
    return heatmap(ax, M, rows, cols, cmap=cmap, vmin=-vlim, vmax=vlim, title=title, annotate=annotate, fmt=".2f",
                   max_annotate=64)


def plot_restriction_maps(data, edges=None, sheaf=None, method: str = "cca", reference: str | None = None, layers=None,
                          n_components: int | None = None, ridge: float = 1e-6, corr: str = "pearson",
                          standardise: bool = True, max_edges: int = 6, rank_by: str = "frobenius", cmap: str = "RdBu_r",
                          annotate: bool = True, save: str | None = None):
    """One row per edge: reference map | other map | difference | summary (strengths, principal angles).

    Give ``sheaf=`` (a ``MapSheaf``; its edges, methods and layers are used) or ``edges=[(u, v), ...]`` with
    ``method``/``layers``. At most ``max_edges`` edges are drawn, the ones whose map changed most (``rank_by``).
    The two group maps share one colour scale; the difference has its own (symmetric) scale. Returns
    ``(figure, list of EdgeMaps)`` in the order drawn.
    """
    plt = require_matplotlib("restriction-map figure")
    maps = _all_maps(data, edges, sheaf, method, reference, layers, n_components, ridge, corr, standardise)
    if not maps:
        raise ValueError("no edge could be estimated")
    key = {"frobenius": lambda m: m.frobenius, "relative_change": lambda m: m.relative_change,
           "max_angle_deg": lambda m: float(m.angles_deg.max()) if m.angles_deg is not None else m.frobenius}[rank_by]
    maps = sorted(maps, key=key, reverse=True)[:max_edges]
    fig = plt.figure(figsize=(14, 3.2 * len(maps)), layout="constrained")
    outer = fig.add_gridspec(len(maps), 4, width_ratios=[1, 1, 1, 1.1])
    for r, m in enumerate(maps):
        ref, oth = m.groups
        rows = [f"{m.u}:{l}" for l in m.layers_u]
        cols = [f"{m.v}:{l}" for l in m.layers_v]
        vl = max(float(np.abs(m.maps[ref]).max()), float(np.abs(m.maps[oth]).max()), 1e-9)
        vd = max(float(np.abs(m.diff).max()), 1e-9)
        axs = [fig.add_subplot(outer[r, c]) for c in range(3)]
        _heat(axs[0], m.maps[ref], rows, cols, vl, cmap, annotate, f"{ref}: {m.u} <- {m.v} ({m.method})")
        im = _heat(axs[1], m.maps[oth], rows, cols, vl, cmap, annotate, f"{oth}")
        fig.colorbar(im, ax=axs[1], fraction=0.05, pad=0.02)
        imd = _heat(axs[2], m.diff, rows, cols, vd, cmap, annotate, f"difference ({oth} - {ref}), ||.|| = {m.frobenius:.2f}")
        fig.colorbar(imd, ax=axs[2], fraction=0.05, pad=0.02)
        sub = outer[r, 3].subgridspec(2, 1, height_ratios=[1, 1])
        a1 = fig.add_subplot(sub[0])
        x = np.arange(len(m.strength_labels))
        a1.bar(x - 0.2, m.strength[ref], 0.4, label=ref, color=C_REF)
        a1.bar(x + 0.2, m.strength[oth], 0.4, label=oth, color=C_OTH)
        a1.set_xticks(x); a1.set_xticklabels(m.strength_labels, fontsize=8)
        a1.set_ylim(0, 1.05); a1.set_title("strength", fontsize=9); a1.legend(fontsize=7, frameon=False)
        a2 = fig.add_subplot(sub[1])
        if m.angles_deg is not None:
            a2.bar(range(len(m.angles_deg)), m.angles_deg, color="#555555")
            a2.set_ylim(0, 90); a2.set_ylabel("degrees", fontsize=8)
            a2.set_xticks(range(len(m.angles_deg)))
            a2.set_xticklabels([f"angle {i + 1}" for i in range(len(m.angles_deg))], fontsize=8)
            a2.set_title("principal angles (constraint subspaces)", fontsize=9)
        else:
            a2.axis("off")
            if m.extra:
                a2.text(0, 0.5, "\n".join(f"{k}: {v:.1f}" if isinstance(v, float) else f"{k}: {v}"
                                         for k, v in m.extra.items()), fontsize=8, va="center")
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig, maps
