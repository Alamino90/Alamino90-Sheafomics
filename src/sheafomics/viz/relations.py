"""Relation-level plots of a two-group comparison (``sheafomics.viz.relations``).

Everything here reads only ``compare_groups(...).relations`` (weights, sign agreement, energies, permutation p and BH q), so no
sheaf and no data are needed once the comparison has been run.

* :func:`rank_relations`         table of the relations ordered by the size of a change (energy, weight or significance);
* :func:`plot_relation_volcano`  weight change against -log10(q): which relations changed, and how reliably;
* :func:`plot_weight_scatter`    weight in the reference group against weight in the other group (distance from the
                                 diagonal = change); hollow markers are relations whose data sign disagrees with the prior;
* :func:`plot_relation_ranking`  the relations with the largest change as a bar chart with significance stars.

The volcano and the scatter have a Plotly version with hover labels (``backend="plotly"``) and a Matplotlib version. Remember
that permutation q-values have a floor of ``1 / (n_perm + 1)`` (times the multiplicity), so points pile up in horizontal rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._backends import require_matplotlib, require_plotly, resolve_backend
from ._common import C_OTH, C_REF, neg_log10

__all__ = ["rank_relations", "plot_relation_volcano", "plot_weight_scatter", "plot_relation_ranking"]
C_NS = "#9a9a9a"
_CHANGE_COLUMNS = ("w_diff", "E_diff", "q_w", "p_w")


def _classes(oth: str, ns_name: str) -> tuple:
    return (("ns", C_NS, ns_name), ("down", C_REF, f"weaker in {oth}"), ("up", C_OTH, f"stronger in {oth}"))


def _relations(result, need_tests: bool = False) -> pd.DataFrame:
    rel = getattr(result, "relations", None)
    if rel is None or not {"w_ref", "w_other", "w_diff"} <= set(rel.columns):
        raise ValueError("expected a compare_groups result (result.relations with w_ref, w_other and w_diff)")
    if need_tests and "q_w" not in rel:
        raise ValueError("this plot needs relation tests: run compare_groups(..., relation_tests=True)")
    return rel.reset_index(drop=True)


def _names(result) -> tuple:
    return str(getattr(result, "reference", "reference")), str(getattr(result, "other", "other"))


def _labels(rel: pd.DataFrame) -> list:
    return [str(x) for x in (rel["label"] if "label" in rel else range(len(rel)))]


def _state(rel: pd.DataFrame, q: float, min_abs_diff: float) -> np.ndarray:
    sig = ((rel["q_w"] < q) & (rel["w_diff"].abs() >= min_abs_diff)).to_numpy()
    d = rel["w_diff"].to_numpy()
    return np.where(sig & (d > 0), "up", np.where(sig & (d < 0), "down", "ns"))


def _conflict(rel: pd.DataFrame) -> np.ndarray:
    if "sign_ok_ref" in rel and "sign_ok_other" in rel:
        return (~(rel["sign_ok_ref"].astype(bool) & rel["sign_ok_other"].astype(bool))).to_numpy()
    return np.zeros(len(rel), bool)


def _hover(rel: pd.DataFrame, ref: str, oth: str) -> list:
    out = []
    for lab, r in zip(_labels(rel), rel.itertuples(index=False)):
        q = f"<br>q = {r.q_w:.3g}" if hasattr(r, "q_w") and pd.notna(r.q_w) else ""
        e = f"<br>energy change {r.E_diff:+.3g}" if hasattr(r, "E_diff") else ""
        out.append(f"<b>{lab}</b><br>weight {ref}: {r.w_ref:.3f}, {oth}: {r.w_other:.3f}<br>change {r.w_diff:+.3f}{e}{q}")
    return out


def rank_relations(result, by: str = "E_diff", top: int | None = None, q: float | None = None) -> pd.DataFrame:
    """Relations ordered by ``|by|`` (``"E_diff"``, ``"w_diff"``; ``"q_w"``/``"p_w"`` order by increasing value).

    ``q`` keeps only relations with BH q below it (needs relation tests); ``top`` keeps the first rows. A ``sign_conflict``
    column marks relations whose data sign disagrees with the prior sign in either group.
    """
    rel = _relations(result)
    if by not in _CHANGE_COLUMNS or by not in rel:
        raise ValueError(f"by must be one of {[c for c in _CHANGE_COLUMNS if c in rel]}")
    if q is not None:
        rel = rel[_relations(result, need_tests=True)["q_w"] < q]
    key = rel[by] if by in ("q_w", "p_w") else -rel[by].abs()
    t = rel.assign(sign_conflict=_conflict(rel)[rel.index]).iloc[np.argsort(key.to_numpy(), kind="stable")]
    cols = [c for c in ("label", "kind", "prior_sign", "w_ref", "w_other", "w_diff", "E_ref", "E_other", "E_diff", "p_w", "q_w",
                        "sign_conflict") if c in t]
    t = t[cols].reset_index(drop=True)
    return t.head(top) if top is not None else t


def _volcano_matplotlib(rel, ref, oth, q, ycol, state, label_idx, title):
    plt = require_matplotlib("relation volcano")
    fig, ax = plt.subplots(figsize=(6.6, 5.2), layout="constrained")
    y = neg_log10(rel[ycol])
    x = rel["w_diff"].to_numpy()
    for key, col, name in _classes(oth, "not significant"):
        m = state == key
        ax.scatter(x[m], y[m], s=30, c=col, alpha=0.5 if key == "ns" else 0.9, edgecolors="white", linewidths=0.5,
                   label=f"{name} ({int(m.sum())})")
    ax.axhline(float(neg_log10(q)), ls="--", lw=0.8, color="#555")
    ax.axvline(0, color="black", lw=0.8)
    labs = _labels(rel)
    for k, i in enumerate(label_idx):
        ax.annotate(labs[i], (x[i], y[i]), xytext=(5, 6 if k % 2 == 0 else -10), textcoords="offset points", fontsize=7)
    ax.set_xlabel(f"weight change ({oth} - {ref})")
    ax.set_ylabel(f"-log10 {ycol[0]}-value (BH q)" if ycol == "q_w" else "-log10 p-value (permutation)")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    return fig


def _volcano_plotly(rel, ref, oth, q, ycol, state, label_idx, title):
    go = require_plotly("interactive relation volcano")
    y = neg_log10(rel[ycol])
    hov = np.array(_hover(rel, ref, oth), dtype=object)
    fig = go.Figure()
    for key, col, name in _classes(oth, "not significant"):
        m = state == key
        fig.add_trace(go.Scatter(x=rel.loc[m, "w_diff"].tolist(), y=y[m].tolist(), mode="markers",
                                 name=f"{name} ({int(m.sum())})",
                                 text=hov[m].tolist(), hoverinfo="text",
                                 marker=dict(color=col, size=9, opacity=0.55 if key == "ns" else 0.9,
                                             line=dict(color="white", width=0.5))))
    labs = _labels(rel)
    fig.add_trace(go.Scatter(x=[rel["w_diff"][i] for i in label_idx], y=[y[i] for i in label_idx], mode="text", showlegend=False,
                             text=[labs[i] for i in label_idx], textposition="top right", hoverinfo="skip",
                             textfont=dict(size=10)))
    fig.add_hline(y=float(neg_log10(q)), line_dash="dash", line_color="#555")
    fig.add_vline(x=0, line_color="black", line_width=1)
    fig.update_layout(template="simple_white", title=title, hovermode="closest",
                      xaxis_title=f"weight change ({oth} - {ref})",
                      yaxis_title="-log10 q (BH)" if ycol == "q_w" else "-log10 p (permutation)")
    return fig


def plot_relation_volcano(result, q: float = 0.05, min_abs_diff: float = 0.0, y: str = "q", label_top: int = 8,
                          backend: str = "auto", save: str | None = None, title: str | None = None):
    """Weight change (other - reference) against -log10(q) for every relation.

    ``y``: ``"q"`` (BH q-value, default) or ``"p"`` (permutation p). ``q``: significance line and colour threshold;
    ``min_abs_diff``: also require this change. ``label_top``: label the most significant relations (largest change breaks
    ties). ``backend``: ``"auto"`` (Plotly if installed, else Matplotlib), ``"plotly"`` or ``"matplotlib"``.
    """
    rel = _relations(result, need_tests=True)
    if y not in ("q", "p"):
        raise ValueError("y must be 'q' or 'p'")
    ref, oth = _names(result)
    ycol = "q_w" if y == "q" else "p_w"
    state = _state(rel, q, min_abs_diff)
    order = np.lexsort((-rel["w_diff"].abs().to_numpy(), rel[ycol].to_numpy()))
    label_idx = [int(i) for i in order[:label_top] if state[i] != "ns"]
    ttl = title or f"Relation changes: {oth} vs {ref} ({int((state != 'ns').sum())} of {len(rel)} with q < {q:g})"
    backend = resolve_backend(backend, ("plotly", "matplotlib"), "plot_relation_volcano")
    fig = (_volcano_plotly if backend == "plotly" else _volcano_matplotlib)(rel, ref, oth, q, ycol, state, label_idx, ttl)
    _save(fig, save, backend)
    return fig


def _scatter_matplotlib(rel, ref, oth, state, conflict, label_idx, title):
    plt = require_matplotlib("weight scatter")
    fig, ax = plt.subplots(figsize=(5.6, 5.6), layout="constrained")
    hi = float(max(rel["w_ref"].max(), rel["w_other"].max(), 1e-9)) * 1.05
    ax.plot([0, hi], [0, hi], color="black", lw=0.8)
    for key, col, name in _classes(oth, "no significant change"):
        for hollow in (False, True):
            m = (state == key) & (conflict == hollow)
            if m.any():
                ax.scatter(rel["w_ref"][m], rel["w_other"][m], s=34, marker="o", c="none" if hollow else col, edgecolors=col,
                           linewidths=1.4 if hollow else 0.5, alpha=0.9, label=f"{name}{' (sign conflict)' if hollow else ''}")
    labs = _labels(rel)
    for i in label_idx:
        ax.annotate(labs[i], (rel["w_ref"][i], rel["w_other"][i]), xytext=(5, 5), textcoords="offset points", fontsize=7)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(f"weight in {ref}")
    ax.set_ylabel(f"weight in {oth}")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    return fig


def _scatter_plotly(rel, ref, oth, state, conflict, label_idx, title):
    go = require_plotly("interactive weight scatter")
    hi = float(max(rel["w_ref"].max(), rel["w_other"].max(), 1e-9)) * 1.05
    hov = np.array(_hover(rel, ref, oth), dtype=object)
    fig = go.Figure(go.Scatter(x=[0, hi], y=[0, hi], mode="lines", line=dict(color="black", width=1), hoverinfo="skip",
                               showlegend=False))
    for key, col, name in _classes(oth, "no significant change"):
        for hollow in (False, True):
            m = (state == key) & (conflict == hollow)
            if m.any():
                fig.add_trace(go.Scatter(x=rel["w_ref"][m].tolist(), y=rel["w_other"][m].tolist(), mode="markers",
                                         hoverinfo="text",
                                         text=hov[m].tolist(), name=f"{name}{' (sign conflict)' if hollow else ''}",
                                         marker=dict(size=9, color="rgba(0,0,0,0)" if hollow else col, opacity=0.9,
                                                     line=dict(color=col, width=2 if hollow else 0.5))))
    labs = _labels(rel)
    fig.add_trace(go.Scatter(x=[rel["w_ref"][i] for i in label_idx], y=[rel["w_other"][i] for i in label_idx], mode="text",
                             text=[labs[i] for i in label_idx], textposition="top right", showlegend=False, hoverinfo="skip"))
    fig.update_layout(template="simple_white", title=title, xaxis_title=f"weight in {ref}", yaxis_title=f"weight in {oth}",
                      xaxis=dict(range=[0, hi]), yaxis=dict(range=[0, hi], scaleanchor="x", scaleratio=1))
    return fig


def plot_weight_scatter(result, q: float = 0.05, min_abs_diff: float = 0.0, label_top: int = 8, backend: str = "auto",
                        save: str | None = None, title: str | None = None):
    """Relation weight in the reference group (x) against the other group (y). Points off the diagonal changed; colour marks
    significant increases/decreases (needs relation tests, otherwise everything is grey); hollow points are relations whose
    data sign disagrees with the prior sign in either group."""
    rel = _relations(result)
    ref, oth = _names(result)
    tested = "q_w" in rel
    state = _state(rel, q, min_abs_diff) if tested else np.array(["ns"] * len(rel))
    conflict = _conflict(rel)
    order = np.argsort(-rel["w_diff"].abs().to_numpy(), kind="stable")
    label_idx = [int(i) for i in order[:label_top]]
    ttl = title or f"Relation weights: {oth} vs {ref}"
    backend = resolve_backend(backend, ("plotly", "matplotlib"), "plot_weight_scatter")
    fig = (_scatter_plotly if backend == "plotly" else _scatter_matplotlib)(rel, ref, oth, state, conflict, label_idx, ttl)
    _save(fig, save, backend)
    return fig


def plot_relation_ranking(result, top: int = 15, by: str = "E_diff", q: float = 0.05, save: str | None = None):
    """Bar chart of the ``top`` relations with the largest ``|by|`` (``"E_diff"`` energy change or ``"w_diff"`` weight change).
    ``*`` marks BH q < ``q`` (when relation tests were run); bar colour shows the sign of the weight change."""
    plt = require_matplotlib("relation ranking")
    rel = _relations(result)
    t = rank_relations(result, by=by, top=top).iloc[::-1]
    ref, oth = _names(result)
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(t) + 1.8), layout="constrained")
    ax.barh(range(len(t)), t[by], color=[C_OTH if d > 0 else C_REF for d in t["w_diff"]])
    ax.axvline(0, color="black", lw=0.8)
    star = [(" *" if ("q_w" in t and qq < q) else "") for qq in (t["q_w"] if "q_w" in t else [1.0] * len(t))]
    ax.set_yticks(range(len(t)))
    names = t["label"].astype(str) if "label" in t else range(len(t))
    ax.set_yticklabels([f"{lab}{s}" for lab, s in zip(names, star)], fontsize=8)
    ax.set_xlabel(f"{'energy' if by == 'E_diff' else 'weight'} change ({oth} - {ref})")
    note = f"* BH q < {q:g}; " if "q_w" in rel else ""
    ax.set_title(f"largest changes by |{by}|   ({note}blue = weaker, orange = stronger in {oth})", fontsize=9)
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def _save(fig, save, backend):
    if save:
        from ._common import save_figure
        save_figure(fig, save)
