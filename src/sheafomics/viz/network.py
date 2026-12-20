"""Interactive multi-layer sheaf network (``sheafomics.viz.network``).

Every gene is drawn as a small cluster of layer-specific coordinates (RNA, PROT, CNV, METH, ...). Two kinds of
relations are shown: within-gene (between layers of one gene, short edges inside a cluster) and between-gene (long
edges between clusters).

    edge thickness   relationship strength (mean of the two groups' weights; see ``strength``)
    edge colour      change between conditions: weight(other) - weight(reference), diverging, grey = no change
    dashed edge      the data sign disagrees with the prior sign (in either group, see ``sign_rule``)
    node size        aggregated energy / importance of the coordinate (see ``size_by``)
    node colour      omics layer

Faded edges (``q_max``) are relations that are not significant at the given BH q-value.

Works with a ``Sheaf`` (scalar relations) and, in a reduced form, with a ``MapSheaf`` (within-node relations are drawn
between layers; every matrix-map edge becomes one gene-to-gene edge between the gene centres, aggregated over its rows).

Plotly (interactive, with a gene drop-down) and Matplotlib (static, same encodings) are both optional; ``backend="auto"``
uses Plotly when it is installed, otherwise Matplotlib. ``build_multilayer_network`` needs neither.

    from sheafomics.viz import plot_multilayer_network
    res = compare_groups(sheaf, data, reference="Normal")
    fig = plot_multilayer_network(sheaf, res, save="network.html", q_max=0.05)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._adapters import is_map_sheaf, row_endpoints, stalks_of
from ._backends import require_matplotlib, require_plotly, resolve_backend
from ._common import LAYER_COLORS

__all__ = ["MultilayerNetwork", "build_multilayer_network", "plot_multilayer_network"]

_NEG, _MID, _POS = (33, 102, 172), (208, 208, 208), (178, 24, 43)       # blue - grey - red
N_COLOR_BINS = 11


@dataclass
class MultilayerNetwork:
    nodes: pd.DataFrame      # gene, layer (None = gene hub), x, y, value, size, color
    edges: pd.DataFrame      # label, kind, a, b, x0, y0, x1, y1, w_ref, w_other, w_diff, strength, width, dashed, faded, ...
    layers: list
    labels: tuple            # (reference, other)
    vmax: float              # symmetric colour limit for w_diff
    positions: dict = field(default_factory=dict)   # gene -> (x, y) of the gene centre


# --------------------------------------------------------------------------------------------- data layer
def _spring_layout(n: int, pairs, seed: int = 0, iters: int = 300) -> np.ndarray:
    """Small Fruchterman-Reingold layout (numpy only), scaled to [-1, 1]."""
    if n == 1:
        return np.zeros((1, 2))
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-1, 1, (n, 2))
    pairs = np.array(sorted(set(pairs)), dtype=int).reshape(-1, 2)
    k, t = 1.0 / math.sqrt(n), 0.1
    for _ in range(iters):
        d = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(d, axis=2)
        np.fill_diagonal(dist, 1.0)
        dist = np.maximum(dist, 1e-6)
        disp = (d / dist[..., None] * (k * k / dist)[..., None]).sum(axis=1)
        if len(pairs):
            i, j = pairs[:, 0], pairs[:, 1]
            dl = pos[i] - pos[j]
            ds = np.maximum(np.linalg.norm(dl, axis=1), 1e-6)
            f = (dl / ds[:, None]) * (ds ** 2 / k)[:, None]
            np.add.at(disp, i, -f)
            np.add.at(disp, j, f)
        disp -= pos * (0.5 * k)                                                  # weak gravity: components stay together
        ln = np.maximum(np.linalg.norm(disp, axis=1), 1e-9)
        pos += disp / ln[:, None] * np.minimum(ln, t)[:, None]
        t *= 0.985
    pos -= pos.mean(axis=0)
    return pos / max(float(np.abs(pos).max()), 1e-9)


def _blend(c0, c1, t):
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c0, c1))


def _diverging(v: float, vmax: float) -> tuple:
    """RGB for a value in [-vmax, vmax]: blue (negative) - grey (0) - red (positive)."""
    x = 0.0 if vmax <= 0 else max(-1.0, min(1.0, v / vmax))
    return _blend(_MID, _POS, x) if x >= 0 else _blend(_MID, _NEG, -x)


def _hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(rgb)


def build_multilayer_network(sheaf, result, *, size_by: str = "energy", strength: str = "mean",
                             sign_rule: str = "either", sign_min_weight: float = 0.1, q_max: float | None = None,
                             vmax: float | None = None, positions: dict | None = None, seed: int = 0) -> MultilayerNetwork:
    """Node and edge tables (with layout and encodings) for a ``compare_groups`` result.

    ``size_by``: ``"energy"`` (mean relation energy of the two groups, shared equally by the two endpoints),
    ``"energy_diff"`` (|E_other - E_ref|) or ``"weight"`` (sum of incident strengths).
    ``strength``: ``"mean"``, ``"max"``, ``"ref"`` or ``"other"`` weight of the relation (edge thickness).
    ``sign_rule``: dashed when the data sign disagrees with the prior in ``"either"`` group, ``"ref"``, ``"other"`` or
    ``"both"``; only counted when that group's weight is at least ``sign_min_weight`` (a near-zero weight has a noisy sign).
    ``q_max``: relations with ``q_w > q_max`` are faded (needs ``relation_tests=True``). ``vmax``: colour limit
    (default: the 95th percentile of |w_diff|). ``positions``: optional ``{gene: (x, y)}`` instead of the spring layout.
    """
    rel = result.relations.reset_index(drop=True)
    ends = row_endpoints(sheaf)                       # gene hubs (layer None) for matrix-map rows
    if len(ends) != len(rel):
        raise ValueError(f"sheaf has {len(ends)} relation rows but the result has {len(rel)}; "
                         "pass the sheaf used for the comparison")
    for c in ("w_ref", "w_other", "w_diff"):
        if c not in rel:
            raise ValueError(f"result.relations needs a {c!r} column (is this a compare_groups result?)")
    if size_by not in ("energy", "energy_diff", "weight") or strength not in ("mean", "max", "ref", "other"):
        raise ValueError("size_by must be energy / energy_diff / weight and strength mean / max / ref / other")
    ref_name, oth_name = str(getattr(result, "reference", "reference")), str(getattr(result, "other", "other"))

    E = pd.DataFrame({"a": [a for a, _ in ends], "b": [b for _, b in ends], "label": rel.get("label", pd.Series(range(len(rel)))),
                      "kind": rel.get("kind", "between"), "w_ref": rel["w_ref"], "w_other": rel["w_other"],
                      "w_diff": rel["w_diff"],
                      "E_ref": rel.get("E_ref", 0.0), "E_other": rel.get("E_other", 0.0)})
    for c in ("p_w", "q_w", "prior_sign"):
        E[c] = rel[c] if c in rel else np.nan
    ok_ref = rel["sign_ok_ref"] if "sign_ok_ref" in rel else pd.Series(True, index=rel.index)
    ok_oth = rel["sign_ok_other"] if "sign_ok_other" in rel else pd.Series(True, index=rel.index)
    bad_ref = (~ok_ref.astype(bool)) & (E["w_ref"] >= sign_min_weight)
    bad_oth = (~ok_oth.astype(bool)) & (E["w_other"] >= sign_min_weight)
    E["dashed"] = {"either": bad_ref | bad_oth, "both": bad_ref & bad_oth, "ref": bad_ref, "other": bad_oth}[sign_rule]
    E["n_rows"] = 1
    if is_map_sheaf(sheaf):                            # one gene-to-gene edge per matrix map
        hub = E["a"].map(lambda t: t[1] is None)
        agg = (E[hub].assign(key=lambda d: d["a"].astype(str) + "|" + d["b"].astype(str))
               .groupby("key", sort=False)
               .agg(a=("a", "first"), b=("b", "first"), kind=("kind", "first"), w_ref=("w_ref", "mean"),
                    w_other=("w_other", "mean"),
                    w_diff=("w_diff", "mean"), E_ref=("E_ref", "sum"), E_other=("E_other", "sum"), p_w=("p_w", "min"),
                    q_w=("q_w", "min"), prior_sign=("prior_sign", "first"), dashed=("dashed", "any"), n_rows=("a", "size"))
               .reset_index(drop=True))
        agg["label"] = [f"{a[0]}-{b[0]} (map, {n} rows)" for a, b, n in zip(agg["a"], agg["b"], agg["n_rows"])]
        E = pd.concat([E[~hub], agg], ignore_index=True)
    s = {"mean": (E["w_ref"] + E["w_other"]) / 2, "max": np.maximum(E["w_ref"], E["w_other"]), "ref": E["w_ref"],
         "other": E["w_other"]}[strength]
    E["strength"] = s.to_numpy(float)
    E["width"] = 0.8 + 6.2 * (E["strength"] / max(float(E["strength"].max()), 1e-12)).clip(0, 1)
    E["faded"] = False if q_max is None else (E["q_w"].isna() | (E["q_w"] > q_max)).to_numpy()
    v = vmax if vmax is not None else float(np.nanpercentile(np.abs(E["w_diff"]), 95)) or float(np.abs(E["w_diff"]).max()) or 1.0
    E["color"] = [_hex(_diverging(d, v)) for d in E["w_diff"]]

    # ---- layout: gene centres by spring layout, layers on a ring with a fixed angle per layer
    stalks = stalks_of(sheaf)
    genes = list(stalks)
    layers = list(dict.fromkeys(l for ls in stalks.values() for l in ls))
    gi = {g: i for i, g in enumerate(genes)}
    if positions is None:
        pairs = [(gi[a[0]], gi[b[0]]) for a, b in zip(E["a"], E["b"]) if a[0] != b[0]]
        P = _spring_layout(len(genes), pairs, seed)
    else:
        P = np.array([positions[g] for g in genes], float)
    if len(genes) > 1:
        dd = np.linalg.norm(P[:, None] - P[None], axis=2) + np.eye(len(genes)) * 1e9
        radius = 0.33 * float(np.median(dd.min(axis=1)))
    else:
        radius = 0.25
    centre = {g: tuple(P[gi[g]]) for g in genes}

    def xy(key):
        g, l = key
        cx, cy = centre[g]
        if l is None or len(stalks[g]) == 1:
            return cx, cy
        ang = math.pi / 2 - 2 * math.pi * layers.index(l) / len(layers)
        return cx + radius * math.cos(ang), cy + radius * math.sin(ang)

    pa, pb = [xy(a) for a in E["a"]], [xy(b) for b in E["b"]]
    E["x0"], E["y0"] = [p[0] for p in pa], [p[1] for p in pa]
    E["x1"], E["y1"] = [p[0] for p in pb], [p[1] for p in pb]
    E["gene_a"], E["gene_b"] = [a[0] for a in E["a"]], [b[0] for b in E["b"]]

    # ---- node values
    val = {}
    for _, e in E.iterrows():
        if size_by == "energy":
            share = (e["E_ref"] + e["E_other"]) / 4.0                     # mean of two groups, half to each endpoint
        elif size_by == "energy_diff":
            share = abs(e["E_other"] - e["E_ref"]) / 2.0
        else:
            share = e["strength"]
        for key in (e["a"], e["b"]):
            val[key] = val.get(key, 0.0) + float(share)
    rows = [(g, l) for g, ls in stalks.items() for l in ls]
    hubs = [(g, None) for g in genes if any(k == (g, None) for k in val)]
    nodes = pd.DataFrame({"gene": [k[0] for k in rows + hubs], "layer": [k[1] for k in rows + hubs]})
    nodes["value"] = [val.get(k, 0.0) for k in rows + hubs]
    nodes["x"], nodes["y"] = [xy(k)[0] for k in rows + hubs], [xy(k)[1] for k in rows + hubs]
    vmx = max(float(nodes["value"].max()), 1e-12)
    nodes["size"] = 9 + 24 * np.sqrt(nodes["value"] / vmx)
    nodes["color"] = [LAYER_COLORS[layers.index(k[1]) % len(LAYER_COLORS)] if k[1] is not None else "#444444"
                      for k in rows + hubs]
    return MultilayerNetwork(nodes, E, layers, (ref_name, oth_name), v, centre)


# --------------------------------------------------------------------------------------------- drawing
def _hover_edge(e, ref, oth) -> str:
    q = "" if pd.isna(e["q_w"]) else f"<br>p = {e['p_w']:.3g}, q = {e['q_w']:.3g}"
    sg = "" if pd.isna(e["prior_sign"]) else (f"<br>prior sign {int(e['prior_sign']):+d}"
                                              + (" (data disagrees)" if e["dashed"] else ""))
    return (f"<b>{e['label']}</b> ({e['kind']})<br>weight {ref}: {e['w_ref']:.3f}, {oth}: {e['w_other']:.3f}"
            f"<br>change: {e['w_diff']:+.3f}<br>energy {ref}: {e['E_ref']:.3g}, {oth}: {e['E_other']:.3g}{q}{sg}")


def _top_genes(net: MultilayerNetwork, n: int) -> list:
    return list(net.nodes.groupby("gene")["value"].sum().sort_values(ascending=False).index[:n])


def _plot_plotly(net, title, highlight, label_top, max_dropdown, include_plotlyjs):
    go = require_plotly("interactive multi-layer network; use backend='matplotlib' for a static figure")
    ref, oth = net.labels
    E, N = net.edges, net.nodes
    fig = go.Figure()
    # --- edges: one trace per (colour, dash, width bin, faded) -> few traces even for large networks
    wbin = np.minimum(((E["width"] - 0.8) / 6.2 * 4).astype(int), 3)
    base_edge = []
    for (col, dsh, _wb, fd), g in E.assign(wb=wbin).groupby(["color", "dashed", "wb", "faded"]):
        xs, ys = [], []
        for _, e in g.iterrows():
            xs += [e["x0"], e["x1"], None]; ys += [e["y0"], e["y1"], None]
        rgb = tuple(int(col[i:i + 2], 16) for i in (1, 3, 5))
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{0.25 if fd else 0.9})",
                                           width=float(g["width"].mean()), dash="dash" if dsh else "solid")))
        base_edge.append(len(fig.data) - 1)
    mid = go.Scatter(x=((E["x0"] + E["x1"]) / 2).tolist(), y=((E["y0"] + E["y1"]) / 2).tolist(), mode="markers", hoverinfo="text",
                     hovertext=[_hover_edge(e, ref, oth) for _, e in E.iterrows()], showlegend=False,
                     marker=dict(size=9, opacity=0))
    fig.add_trace(mid)
    # --- nodes: one trace per layer (legend = layer colours)
    for layer in net.layers + [None]:
        n = N[N["layer"].isna()] if layer is None else N[N["layer"] == layer]
        if n.empty:
            continue
        fig.add_trace(go.Scatter(
            x=n["x"].tolist(), y=n["y"].tolist(), mode="markers", name="gene centre" if layer is None else str(layer),
            hoverinfo="text",
            hovertext=[f"<b>{g}</b>{'' if l is None else ' [' + str(l) + ']'}<br>importance {v:.3g}"
                       for g, l, v in zip(n["gene"], n["layer"], n["value"])],
            marker=dict(size=n["size"].tolist(), color=n["color"].iloc[0], symbol="diamond" if layer is None else "circle",
                        line=dict(color="white", width=1))))
    keep = _top_genes(net, label_top)
    lab = [(g, net.positions[g]) for g in keep]
    fig.add_trace(go.Scatter(x=[p[0] for _, p in lab], y=[p[1] for _, p in lab], mode="text", text=[g for g, _ in lab],
                             textposition="top center", hoverinfo="skip", showlegend=False, textfont=dict(size=11, color="#222")))
    # --- legend helpers: dash meaning and colour scale
    for name, dsh in (("prior sign agrees", "solid"), ("prior sign disagrees", "dash")):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=name, line=dict(color="#555", dash=dsh, width=2)))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", hoverinfo="none", showlegend=False,
                             marker=dict(color=[0], cmin=-net.vmax, cmax=net.vmax, showscale=True,
                                         colorscale=[[0, _hex(_NEG)], [0.5, _hex(_MID)], [1, _hex(_POS)]],
                                         colorbar=dict(title=dict(text=f"weight change<br>({oth} - {ref})"),
                                                       thickness=12, len=0.5))))
    # --- gene selection overlays (hidden until chosen in the drop-down)
    genes = _top_genes(net, max_dropdown) if net.nodes["gene"].nunique() > max_dropdown else list(net.nodes["gene"].unique())
    overlays = {}
    for g in genes:
        inc = E[(E["gene_a"] == g) | (E["gene_b"] == g)]
        xs, ys = [], []
        for _, e in inc.iterrows():
            xs += [e["x0"], e["x1"], None]; ys += [e["y0"], e["y1"], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False, visible=False,
                                 line=dict(color="#111", width=3.5)))
        overlays[g] = len(fig.data) - 1
    total = len(fig.data)

    def state(g):
        op = [1.0] * total
        vis = [True] * total
        for i in overlays.values():
            vis[i] = False
        if g is not None:
            for i in base_edge:
                op[i] = 0.12
            vis[overlays[g]] = True
        return {"opacity": op, "visible": vis}

    buttons = [dict(label="All genes", method="update", args=[state(None)])] + \
              [dict(label=str(g), method="update", args=[state(g)]) for g in genes]
    active = 0 if highlight not in overlays else 1 + genes.index(highlight)
    fig.update_layout(
        title=title, template="simple_white", hovermode="closest", dragmode="pan",
        xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x", scaleratio=1),
        legend=dict(title=dict(text="layer / edge style")), margin=dict(l=10, r=10, t=70, b=10),
        updatemenus=[dict(type="dropdown", buttons=buttons, active=active, x=0.0, y=1.08, xanchor="left", showactive=True)])
    if highlight in overlays:
        for i, (op, vis) in enumerate(zip(state(highlight)["opacity"], state(highlight)["visible"])):
            fig.data[i].opacity, fig.data[i].visible = op, vis
    return fig


def _plot_matplotlib(net, title, highlight, label_top):
    """Static figure: the network on the left (no axes, ticks or axis names), legend, colour bar and notes in a side panel so that
    nothing is drawn on top of the network. Colours and encodings are those of the Plotly version."""
    plt = require_matplotlib("static multi-layer network")
    import matplotlib.patheffects as pe
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    ref, oth = net.labels
    E, N = net.edges, net.nodes
    fig = plt.figure(figsize=(11, 7.6), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[4.2, 1.35])
    ax = fig.add_subplot(gs[0, 0])
    side = gs[0, 1].subgridspec(3, 1, height_ratios=[2.3, 0.9, 1.1])
    a_leg, a_bar, a_note = (fig.add_subplot(side[k, 0]) for k in range(3))
    segs = [[(e.x0, e.y0), (e.x1, e.y1)] for e in E.itertuples()]
    inc = np.ones(len(E), bool) if highlight is None else ((E["gene_a"] == highlight) | (E["gene_b"] == highlight)).to_numpy()
    alpha = np.where(E["faded"], 0.25, 0.9) * np.where(inc, 1.0, 0.12)
    cols = [tuple(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)) + (a,) for c, a in zip(E["color"], alpha)]
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=E["width"],
                                     linestyles=["--" if d else "-" for d in E["dashed"]], zorder=1))
    ax.scatter(N["x"], N["y"], s=N["size"] ** 1.6, c=N["color"], edgecolors="white", linewidths=0.8, zorder=2, marker="o")
    halo = [pe.withStroke(linewidth=3.2, foreground="white")]
    for g in _top_genes(net, label_top):
        x, y = net.positions[g]
        ax.annotate(g, (x, y), xytext=(0, 17), textcoords="offset points", ha="center", fontsize=10, fontweight="bold",
                    zorder=3, path_effects=halo)
    ax.autoscale_view()
    ax.margins(0.08)
    ax.set_aspect("equal")
    ax.axis("off")                                              # no x or y axis, ticks or axis names
    ax.set_title(title, fontsize=12)
    layer_handles = [Line2D([], [], marker="o", ls="", markersize=9, color=LAYER_COLORS[i % len(LAYER_COLORS)], label=str(l))
                     for i, l in enumerate(net.layers)]
    sign_handles = [Line2D([], [], color="#555", lw=2.5, ls="-", label="prior sign agrees"),
                    Line2D([], [], color="#555", lw=2.5, ls="--", label="prior sign disagrees")]
    a_leg.axis("off")
    first = a_leg.legend(handles=layer_handles, title="omics layer", loc="upper left", fontsize=10, title_fontsize=10,
                         frameon=False, alignment="left")
    a_leg.add_artist(first)
    below = max(0.12, 1.0 - 0.078 * (len(layer_handles) + 1) - 0.07)              # directly under the layer legend
    a_leg.legend(handles=sign_handles, title="edge style", loc="upper left", bbox_to_anchor=(0.0, below), fontsize=10,
                 title_fontsize=10, frameon=False, alignment="left")
    a_bar.axis("off")
    cax = a_bar.inset_axes([0.04, 0.45, 0.92, 0.22])
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(-net.vmax, net.vmax),
                               cmap=LinearSegmentedColormap.from_list(
                                   "d", [np.array(_NEG) / 255, np.array(_MID) / 255, np.array(_POS) / 255]))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label(f"edge colour: weight change\n({oth} - {ref})", fontsize=10)
    cb.ax.tick_params(labelsize=9)
    a_note.axis("off")
    notes = ["line thickness: relationship strength", "node size: energy / importance"]
    if bool(E["faded"].any()):
        notes.append("faded line: not significant")
    if highlight is not None:
        notes.append(f"dimmed line: not a relation of {highlight}")
    a_note.text(0.02, 0.98, "\n".join(notes), va="top", ha="left", fontsize=9.5, color="#333333", linespacing=1.5)
    return fig


def plot_multilayer_network(sheaf, result, *, backend: str = "auto", save: str | None = None, title: str | None = None,
                            highlight: str | None = None, label_top: int = 40, max_dropdown: int = 200,
                            include_plotlyjs: str = "cdn", network: MultilayerNetwork | None = None, **build_kwargs):
    """Draw the multi-layer sheaf network of a comparison.

    ``backend``: ``"auto"`` (Plotly if installed, else Matplotlib), ``"plotly"`` (interactive) or ``"matplotlib"``
    (static). ``save``: path ending in
    ``.html`` (plotly; ``include_plotlyjs="cdn"`` keeps the file small, ``"embed"``/``True`` makes it work offline) or any
    image extension (matplotlib). ``highlight``: gene to select initially. ``label_top``: label this many genes (largest
    importance). ``max_dropdown``: at most this many genes in the drop-down (largest importance first).
    ``network``: a prebuilt :func:`build_multilayer_network` result. Other keyword arguments go to
    :func:`build_multilayer_network` (``size_by``, ``strength``, ``sign_rule``, ``sign_min_weight``, ``q_max``, ...).
    Returns the Plotly or Matplotlib figure.
    """
    net = network or build_multilayer_network(sheaf, result, **build_kwargs)
    if highlight is not None and highlight not in net.positions:
        raise ValueError(f"unknown gene {highlight!r}")
    ttl = title or f"Multi-layer sheaf network: {net.labels[1]} vs {net.labels[0]}"
    backend = resolve_backend(backend, ("plotly", "matplotlib"), "plot_multilayer_network")
    if backend == "plotly":
        fig = _plot_plotly(net, ttl, highlight, label_top, max_dropdown, include_plotlyjs)
        if save:
            fig.write_html(save, include_plotlyjs=include_plotlyjs)
        return fig
    fig = _plot_matplotlib(net, ttl, highlight, label_top)
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
