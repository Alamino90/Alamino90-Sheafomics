"""Plots for ``compare_multi`` results (``sheafomics.viz.multigroup``).

* :func:`multigroup_distance_matrix`  table of pairwise Frobenius distances between the groups' Laplacians;
* :func:`plot_multigroup`             distance heat map (with Holm-adjusted p) and the relations whose weight differs most
                                      between the groups, one dot per group (``*`` = BH q below ``q``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._backends import require_matplotlib
from ._common import LAYER_COLORS

__all__ = ["multigroup_distance_matrix", "plot_multigroup"]


def multigroup_distance_matrix(res, column: str = "frobenius") -> pd.DataFrame:
    """Symmetric groups x groups matrix of ``res.pairs[column]`` (zero diagonal)."""
    groups = [str(g) for g in res.groups]
    M = pd.DataFrame(0.0, index=groups, columns=groups)
    for r in res.pairs.itertuples(index=False):
        M.loc[str(r.group_a), str(r.group_b)] = M.loc[str(r.group_b), str(r.group_a)] = getattr(r, column)
    return M


def plot_multigroup(res, top: int = 12, q: float = 0.05, save: str | None = None):
    """Left: pairwise distances (annotated with the Holm-adjusted permutation p). Right: the ``top`` relations with the
    largest weight range across groups."""
    plt = require_matplotlib("multi-group figure")
    from ._mpl import heatmap
    groups = [str(g) for g in res.groups]
    dist = multigroup_distance_matrix(res)
    rel = res.relations.sort_values("w_range", ascending=False).head(top).iloc[::-1].reset_index(drop=True)
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12.5, max(4.2, 0.34 * len(rel) + 1.8)), layout="constrained",
                                 gridspec_kw={"width_ratios": [1, 1.5]})
    im = heatmap(a0, dist.to_numpy(), groups, groups, cmap="Blues", vmin=0, vmax=max(float(dist.to_numpy().max()), 1e-9),
                 title="Frobenius distance between group Laplacians", rotation=30)
    dmax = float(dist.to_numpy().max())
    for r in res.pairs.itertuples(index=False):
        i, j = groups.index(str(r.group_a)), groups.index(str(r.group_b))
        for a, b in ((i, j), (j, i)):
            a0.text(b, a, f"{r.frobenius:.2f}\np_holm = {r.p_holm:.2g}", ha="center", va="center", fontsize=7,
                    color="white" if r.frobenius > 0.6 * dmax else "black")
    fig.colorbar(im, ax=a0, fraction=0.05, pad=0.02)
    y = np.arange(len(rel))
    for k, row in rel.iterrows():
        w = [row[f"w_{g}"] for g in groups]
        a1.plot([min(w), max(w)], [k, k], color="#bbbbbb", lw=2, zorder=1)
    for gi, g in enumerate(groups):
        a1.scatter(rel[f"w_{g}"], y, s=46, color=LAYER_COLORS[gi % len(LAYER_COLORS)], label=g, zorder=2, edgecolors="white")
    star = [" *" if ("q_w" in rel and pd.notna(v) and v < q) else "" for v in (rel["q_w"] if "q_w" in rel else [1.0] * len(rel))]
    a1.set_yticks(y)
    a1.set_yticklabels([f"{lab}{s}" for lab, s in zip(rel["label"].astype(str), star)], fontsize=8)
    a1.set_xlabel("relation weight")
    a1.set_title(f"largest weight range across groups (* BH q < {q:g}); omnibus p = {res.omnibus.get('p', float('nan')):.3g}",
                 fontsize=9)
    a1.legend(frameon=False, fontsize=8)
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
