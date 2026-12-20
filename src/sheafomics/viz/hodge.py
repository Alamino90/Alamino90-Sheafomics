"""Hodge decomposition of an edge flow (``sheafomics.viz.hodge``): gradient, curl and harmonic parts on the graph.

Uses ``sheafomics.topology.hodge_decompose`` (nothing is recomputed here). ``flow`` has one value per edge of the ``Complex``
(oriented i -> j with i < j). Arrows point in the direction of positive flow; colour and width show the signed size.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..topology import hodge_decompose
from ._backends import require_matplotlib
from .network import _spring_layout

__all__ = ["hodge_table", "plot_hodge"]


def hodge_table(cx, flow, decomposition: dict | None = None, labels=None, **kw) -> pd.DataFrame:
    """One row per edge: ends, the flow and its gradient / curl / harmonic parts (``kw`` go to ``hodge_decompose``)."""
    dec = decomposition if decomposition is not None else hodge_decompose(cx, flow, **kw)
    names = list(labels) if labels is not None else list(range(cx.n))
    return pd.DataFrame({"i": [names[i] for i, _ in cx.edges], "j": [names[j] for _, j in cx.edges],
                         "flow": np.asarray(flow, float), "gradient": dec["gradient"], "curl": dec["curl"],
                         "harmonic": dec["harmonic"]})


def plot_hodge(cx, flow, decomposition: dict | None = None, labels=None, pos=None, seed: int = 0, save: str | None = None, **kw):
    """Energy fractions (bars) and the flow with its three parts drawn on the graph (shared colour scale)."""
    plt = require_matplotlib("Hodge decomposition")
    from matplotlib.collections import LineCollection
    dec = decomposition if decomposition is not None else hodge_decompose(cx, flow, **kw)
    names = list(labels) if labels is not None else [str(i) for i in range(cx.n)]
    P = np.asarray(pos, float) if pos is not None else _spring_layout(cx.n, list(cx.edges), seed)
    parts = [("flow", np.asarray(flow, float)), ("gradient", dec["gradient"]), ("curl", dec["curl"]),
             ("harmonic", dec["harmonic"])]
    vmax = max(float(np.abs(v).max()) for _, v in parts) or 1.0
    fig, axs = plt.subplots(1, 5, figsize=(19, 4.2), layout="constrained", gridspec_kw={"width_ratios": [0.9, 1, 1, 1, 1]})
    fr = dec["fractions"]
    axs[0].bar(list(fr), [fr[k] for k in fr], color=["#0072B2", "#D55E00", "#009E73"])
    axs[0].set_ylim(0, 1)
    axs[0].set_ylabel("fraction of the flow's energy")
    axs[0].set_title("Hodge decomposition", fontsize=9)
    cmap = plt.get_cmap("RdBu_r")
    arrows = cx.n_edges <= 150
    for ax, (name, v) in zip(axs[1:], parts):
        for k, (i, j) in enumerate(cx.edges):
            a, b = (P[i], P[j]) if v[k] >= 0 else (P[j], P[i])
            colour = cmap(0.5 + 0.5 * v[k] / vmax)
            width = 0.6 + 4.0 * abs(v[k]) / vmax
            if arrows:
                ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=colour, lw=width, shrinkA=6, shrinkB=6))
            else:
                ax.add_collection(LineCollection([[a, b]], colors=[colour], linewidths=width))
        ax.scatter(P[:, 0], P[:, 1], s=60, color="#333333", zorder=3)
        if cx.n <= 40:
            for i, nm in enumerate(names):
                ax.annotate(nm, P[i], xytext=(4, 4), textcoords="offset points", fontsize=7)
        pad = 0.15
        ax.set_xlim(P[:, 0].min() - pad, P[:, 0].max() + pad)
        ax.set_ylim(P[:, 1].min() - pad, P[:, 1].max() + pad)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{name}  (energy {fr[name]:.0%})" if name in fr else name, fontsize=9)
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(-vmax, vmax), cmap=cmap)
    fig.colorbar(sm, ax=axs[-1], fraction=0.06, pad=0.02, label="signed flow")
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
