"""Sheaf design diagram (``sheafomics.viz.design``): the structure of a sheaf before any data is analysed.

Genes are clusters of layer coordinates; every relation row of the sheaf is an edge (green = within a gene, blue = between
genes, grey = custom) and a dashed edge carries a negative prior sign. Node size grows with the number of relations at a
coordinate. Use it to check a configuration (are the intended layers and edges there? are the prior signs what you meant?)
before running a comparison. It needs no data and no comparison result; Plotly (hover) or Matplotlib.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from ._adapters import row_endpoints
from ._backends import require_matplotlib, require_plotly, resolve_backend
from ._common import LAYER_COLORS, save_figure
from .network import build_multilayer_network

__all__ = ["sheaf_design_table", "plot_sheaf_design"]
KIND_COLORS = {"within": "#009E73", "between": "#0072B2"}
OTHER_COLOR = "#7f7f7f"


def sheaf_design_table(sheaf) -> pd.DataFrame:
    """One row per relation row: label, kind, prior sign and the two endpoints ``(gene, layer)``."""
    ends = row_endpoints(sheaf)
    return pd.DataFrame({"label": list(sheaf.labels), "kind": [str(k) for k in sheaf.kinds],
                         "prior_sign": np.asarray(sheaf.signs, float), "a": [a for a, _ in ends], "b": [b for _, b in ends]})


def _design_network(sheaf, positions=None, seed: int = 0):
    t = sheaf_design_table(sheaf)
    rel = pd.DataFrame({"label": t["label"], "kind": t["kind"], "w_ref": 1.0, "w_other": 1.0, "w_diff": 0.0, "E_ref": 1.0,
                        "E_other": 1.0, "prior_sign": t["prior_sign"]})
    net = build_multilayer_network(sheaf, SimpleNamespace(relations=rel, reference="design", other="design"),
                                   positions=positions, seed=seed)
    E = net.edges
    E["dashed"] = E["prior_sign"].fillna(0) < 0
    E["kcolor"] = [KIND_COLORS.get(str(k), OTHER_COLOR) for k in E["kind"]]
    return net


def _groups(E):
    for (kc, dash), g in E.groupby(["kcolor", "dashed"]):
        yield kc, bool(dash), g


def _hover(e) -> str:
    sign = "" if pd.isna(e["prior_sign"]) else f"<br>prior sign {int(e['prior_sign']):+d}"
    rows = f"<br>{int(e['n_rows'])} relation rows" if e.get("n_rows", 1) > 1 else ""
    return f"<b>{e['label']}</b> ({e['kind']}){sign}{rows}"


def _plotly(net, title):
    go = require_plotly("interactive sheaf design")
    fig = go.Figure()
    E, N = net.edges, net.nodes
    for kc, dash, g in _groups(E):
        xs, ys = [], []
        for r in g.itertuples():
            xs += [r.x0, r.x1, None]
            ys += [r.y0, r.y1, None]
        name = f"{g['kind'].iloc[0]}{' (negative prior sign)' if dash else ''}"
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", name=name,
                                 line=dict(color=kc, width=2.4, dash="dash" if dash else "solid")))
        fig.add_trace(go.Scatter(x=((g["x0"] + g["x1"]) / 2).tolist(), y=((g["y0"] + g["y1"]) / 2).tolist(), mode="markers",
                                 marker=dict(size=9, color="rgba(0,0,0,0)"), showlegend=False, hoverinfo="text",
                                 text=[_hover(e) for _, e in g.iterrows()]))
    for layer in net.layers:
        n = N[N["layer"] == layer]
        if len(n):
            fig.add_trace(go.Scatter(x=n["x"].tolist(), y=n["y"].tolist(), mode="markers", name=str(layer), hoverinfo="text",
                                     text=[f"<b>{g}</b> [{layer}]" for g in n["gene"]],
                                     marker=dict(size=n["size"].tolist(), color=n["color"].iloc[0],
                                                 line=dict(color="white", width=1.5))))
    fig.add_trace(go.Scatter(x=[p[0] for p in net.positions.values()], y=[p[1] for p in net.positions.values()], mode="text",
                             text=list(net.positions), textposition="top center", showlegend=False, hoverinfo="skip"))
    fig.update_layout(template="simple_white", title=title, xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
                      height=620)
    return fig


def _matplotlib(net, title):
    plt = require_matplotlib("sheaf design")
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(8.5, 6.5), layout="constrained")
    E, N = net.edges, net.nodes
    for kc, dash, g in _groups(E):
        segs = [[(r.x0, r.y0), (r.x1, r.y1)] for r in g.itertuples()]
        ax.add_collection(LineCollection(segs, colors=kc, linewidths=2.2, linestyles="--" if dash else "-", zorder=1))
    ax.scatter(N["x"], N["y"], s=N["size"] ** 1.6, c=N["color"], edgecolors="white", linewidths=1.2, zorder=2)
    for g, (x, y) in net.positions.items():
        ax.annotate(g, (x, y), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=8)
    handles = [Line2D([], [], marker="o", ls="", color=LAYER_COLORS[i % len(LAYER_COLORS)], label=str(l))
               for i, l in enumerate(net.layers)]
    kinds = list(dict.fromkeys(str(k) for k in E["kind"]))
    handles += [Line2D([], [], color=KIND_COLORS.get(k, OTHER_COLOR), lw=2.2, label=f"{k} relation") for k in kinds]
    handles.append(Line2D([], [], color="#555", lw=2.2, ls="--", label="negative prior sign"))
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10)
    return fig


def plot_sheaf_design(sheaf, *, backend: str = "auto", save: str | None = None, title: str | None = None,
                      positions: dict | None = None, seed: int = 0):
    """Draw the structure of ``sheaf`` (a ``Sheaf`` or ``MapSheaf``): coordinates by layer, relations by kind, prior signs.
    ``positions``: optional ``{gene: (x, y)}`` instead of the spring layout. Returns the Plotly or Matplotlib figure."""
    backend = resolve_backend(backend, ("plotly", "matplotlib"), "plot_sheaf_design")
    net = _design_network(sheaf, positions, seed)
    n_genes = len(net.positions)
    ttl = title or f"Sheaf design: {n_genes} genes, {len(sheaf.coords)} coordinates, {len(sheaf.labels)} relation rows"
    fig = (_plotly if backend == "plotly" else _matplotlib)(net, ttl)
    if save:
        save_figure(fig, save)
    return fig
