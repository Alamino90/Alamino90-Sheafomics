"""Module overview (``sheafomics.viz.modules``): sizes, eigengenes by group and module-trait correlations.

Takes the outputs of ``detect_modules``, ``module_eigengenes`` and ``module_trait``; with ``traits=`` the module-trait table
is computed by ``sheafomics.module_trait``. Panels that need an input you did not give are left out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..modules import module_trait
from ._backends import require_matplotlib
from ._common import C_OTH, C_REF, LAYER_COLORS

__all__ = ["plot_modules"]


def plot_modules(labels: pd.Series, eig: pd.DataFrame | None = None, *, groups=None, traits: pd.DataFrame | None = None,
                 module_trait_table: pd.DataFrame | None = None, q: float = 0.05, save: str | None = None):
    """``labels``: gene -> module (0 = unassigned). ``eig``: module eigengenes (columns ``ME1``...). ``groups``: sample labels
    for the eigengene box plots. ``traits``: samples x traits (or pass a ready ``module_trait_table``)."""
    plt = require_matplotlib("module overview")
    from ._mpl import heatmap
    mt = module_trait_table
    if mt is None and traits is not None and eig is not None:
        mt = module_trait(eig, traits)
    panels = ["sizes"] + (["eig"] if eig is not None and groups is not None else []) + (["trait"] if mt is not None else [])
    piv = mt.pivot(index="module", columns="trait", values="r") if mt is not None else None
    width = {"sizes": 3.8, "eig": 4.6 + (0.5 * eig.shape[1] if eig is not None else 0),
             "trait": 2.6 + (0 if piv is None else piv.shape[1])}
    fig, axs = plt.subplots(1, len(panels), figsize=(sum(width[p] for p in panels), 4.4), layout="constrained", squeeze=False,
                            gridspec_kw={"width_ratios": [width[p] for p in panels]})
    axs = dict(zip(panels, axs[0]))
    sizes = pd.Series(labels).value_counts().sort_index()
    axs["sizes"].bar([f"M{k}" if k else "unassigned" for k in sizes.index], sizes.to_numpy(),
                     color=[LAYER_COLORS[(int(k) - 1) % len(LAYER_COLORS)] if k else "#bbbbbb" for k in sizes.index])
    axs["sizes"].set_ylabel("genes")
    axs["sizes"].set_title("module sizes", fontsize=9)
    axs["sizes"].tick_params(axis="x", rotation=45)
    if "eig" in axs:
        g = pd.Series(np.asarray(groups), index=eig.index)
        names = sorted(g.unique(), key=str)
        cols = ([C_REF, C_OTH] + LAYER_COLORS[2:])
        w = 0.8 / len(names)
        for j, gname in enumerate(names):
            sub = eig[(g == gname).to_numpy()]
            pos = np.arange(eig.shape[1]) + (j - (len(names) - 1) / 2) * w
            bp = axs["eig"].boxplot([sub[c] for c in eig.columns], positions=pos, widths=w * 0.9, patch_artist=True,
                                    showfliers=False, medianprops=dict(color="black"))
            for b in bp["boxes"]:
                b.set(facecolor=cols[j % len(cols)], alpha=0.7)
            axs["eig"].scatter([], [], color=cols[j % len(cols)], label=str(gname))
        axs["eig"].set_xticks(range(eig.shape[1]))
        axs["eig"].set_xticklabels(list(eig.columns), rotation=45, ha="right")
        axs["eig"].axhline(0, color="black", lw=0.6)
        axs["eig"].set_ylabel("eigengene")
        axs["eig"].legend(frameon=False, fontsize=8)
        axs["eig"].set_title("module eigengenes by group", fontsize=9)
    if "trait" in axs:
        qq = mt.pivot(index="module", columns="trait", values="q").reindex(index=piv.index, columns=piv.columns)
        im = heatmap(axs["trait"], piv.to_numpy(float), list(piv.index), list(piv.columns), cmap="RdBu_r", vmin=-1, vmax=1,
                     title=f"module-trait correlation (* BH q < {q:g})", annotate=True, fmt=".2f")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                if qq.iloc[i, j] < q:
                    axs["trait"].text(j, i + 0.28, "*", ha="center", va="center", fontsize=12)
        fig.colorbar(im, ax=axs["trait"], fraction=0.08, pad=0.02)
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
