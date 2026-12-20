"""Plotly versions of the energy and spectral figures (``sheafomics.viz.interactive``).

Reached through the ``backend="plotly"`` argument of ``plot_gene_layer_energy``, ``plot_gene_ranking`` and ``plot_spectra``
(the default is Matplotlib). They read the same table objects, so the numbers are identical.
"""
from __future__ import annotations

import numpy as np

from ._backends import require_plotly
from ._common import C_OTH, C_REF

__all__ = ["energy_heatmaps_plotly", "gene_ranking_plotly", "spectra_plotly"]


def energy_heatmaps_plotly(t, max_genes: int = 30, annotate: bool = True):
    """Gene x layer mean energy of both groups (shared scale) and their difference; hover shows gene, layer and value."""
    go = require_plotly("interactive energy heat maps")
    from plotly.subplots import make_subplots
    ref, oth = str(t.reference), str(t.other)
    genes = list(t.gene_ranking.index[:max_genes])
    A, B, D = t.gene_layer[t.reference].loc[genes], t.gene_layer[t.other].loc[genes], t.gene_layer_diff.loc[genes]
    cols = [str(c) for c in A.columns]
    hi = max(float(np.nanmax(A.to_numpy())), float(np.nanmax(B.to_numpy())), 1e-12)
    dv = max(float(np.nanmax(np.abs(D.to_numpy()))), 1e-12)
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=(f"{ref}: mean energy", f"{oth}: mean energy", f"difference ({oth} - {ref})"))
    spec = ((A, dict(colorscale="Magma", reversescale=True, zmin=0, zmax=hi, showscale=False)),
            (B, dict(colorscale="Magma", reversescale=True, zmin=0, zmax=hi,
                     colorbar=dict(x=0.645, len=0.9, thickness=10))),
            (D, dict(colorscale="RdBu", reversescale=True, zmin=-dv, zmax=dv, colorbar=dict(x=1.01, len=0.9, thickness=10))))
    for k, (M, kw) in enumerate(spec, start=1):
        fig.add_trace(go.Heatmap(z=M.to_numpy(float), x=cols, y=genes, hovertemplate="%{y} [%{x}]<br>%{z:.3g}<extra></extra>",
                                 texttemplate="%{z:.2g}" if annotate and M.size <= 150 else None, textfont=dict(size=9), **kw),
                      row=1, col=k)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(template="simple_white", height=max(380, 22 * len(genes) + 160), showlegend=False)
    return fig


def gene_ranking_plotly(t, top: int = 15, q: float = 0.05):
    """Genes with the largest energy difference (other - reference), 95% CI bars, ``*`` for BH q below ``q``."""
    go = require_plotly("interactive gene ranking")
    r = t.gene_ranking.head(top).iloc[::-1]
    ref, oth = str(t.reference), str(t.other)
    hover = [f"<b>{g}</b><br>energy {ref}: {a:.3g}, {oth}: {b:.3g}<br>difference {d:+.3g} (95% CI +/- {c:.2g})"
             f"<br>p = {p:.3g}, q = {qq:.3g}" for g, a, b, d, c, p, qq in
             zip(r.index, r["E_ref"], r["E_other"], r["diff"], r["ci95"], r["p"], r["q"])]
    fig = go.Figure(go.Bar(y=[f"{g}{' *' if qq < q else ''}" for g, qq in zip(r.index, r["q"])], x=r["diff"].tolist(),
                           orientation="h", marker_color=[C_OTH if d > 0 else C_REF for d in r["diff"]],
                           error_x=dict(type="data", array=r["ci95"].tolist(), visible=True), hovertext=hover,
                           hoverinfo="text"))
    fig.update_layout(template="simple_white", title="genes contributing most to the energy difference",
                      xaxis_title=f"mean energy difference ({oth} - {ref})", height=max(320, 26 * len(r) + 140))
    return fig


def spectra_plotly(t):
    """Laplacian spectra of both groups (linear scale), difference at equal index and the empirical CDFs."""
    go = require_plotly("interactive spectra")
    from plotly.subplots import make_subplots
    ref, oth = str(t.reference), str(t.other)
    lr, lo = t.eigenvalues[t.reference], t.eigenvalues[t.other]
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08,
                        subplot_titles=("Laplacian spectrum", f"difference ({oth} - {ref}) at equal index", "empirical CDF"))
    for lam, name, c in ((lr, ref, C_REF), (lo, oth, C_OTH)):
        kd = t.kernel_dim[name]
        fig.add_trace(go.Scatter(x=np.arange(len(lam)).tolist(), y=lam.tolist(), mode="lines", name=f"{name} (kernel dim {kd})",
                                 line=dict(color=c), hovertemplate="index %{x}<br>%{y:.4g}<extra>" + name + "</extra>"),
                      row=1, col=1)
        fig.add_trace(go.Scatter(x=np.sort(lam).tolist(), y=(np.arange(1, len(lam) + 1) / len(lam)).tolist(), mode="lines",
                                 line=dict(color=c, shape="hv"), name=name, showlegend=False,
                                 hovertemplate="%{x:.4g}: %{y:.2f}<extra>" + name + "</extra>"), row=1, col=3)
    d = lo - lr
    fig.add_trace(go.Bar(x=np.arange(len(d)).tolist(), y=d.tolist(), marker_color=[C_OTH if v > 0 else C_REF for v in d],
                         showlegend=False, hovertemplate="index %{x}<br>%{y:+.3g}<extra></extra>"), row=1, col=2)
    fig.update_xaxes(title_text="eigenvalue index", row=1, col=1)
    fig.update_xaxes(title_text="eigenvalue index", row=1, col=2)
    fig.update_xaxes(title_text="eigenvalue", row=1, col=3)
    fig.update_layout(template="simple_white", height=420, legend=dict(orientation="h", y=-0.2))
    return fig
