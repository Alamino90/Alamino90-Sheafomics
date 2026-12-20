"""Panel for the WGCNA-style baseline (``sheafomics.viz.wgcna``): the soft-threshold scan, the connectivity of every
gene in the two groups and the permutation statistics of ``compare_wgcna``."""
from __future__ import annotations

import numpy as np

from ._backends import require_matplotlib
from ._common import C_OTH, C_REF, neg_log10

__all__ = ["plot_wgcna_comparison"]


def plot_wgcna_comparison(w, q: float = 0.05, r2_cut: float = 0.85, label_top: int = 6, save: str | None = None):
    """Scale-free fit and mean connectivity against the soft-threshold power (chosen power marked), gene connectivity in the
    two groups (colour: BH q of the change) and the statistics table of a ``WgcnaComparison``."""
    plt = require_matplotlib("WGCNA comparison")
    ps = w.power_scan
    fig, axs = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    a = axs[0, 0]
    a.plot(ps["power"], ps["sft_r2"], "o-", color=C_REF)
    a.axhline(r2_cut, ls="--", color="#555", lw=0.8)
    a.axvline(w.power, color=C_OTH, lw=1.2, label=f"power used: {w.power:g}")
    a.set_xlabel("soft-threshold power")
    a.set_ylabel("scale-free fit R^2")
    a.set_title("scale-free topology fit (pooled, centred sample)", fontsize=9)
    a.legend(frameon=False, fontsize=8)
    b = axs[0, 1]
    b.plot(ps["power"], ps["mean_k"], "o-", color=C_REF)
    b.axvline(w.power, color=C_OTH, lw=1.2)
    b.set_yscale("log")
    b.set_xlabel("soft-threshold power")
    b.set_ylabel("mean connectivity")
    b.set_title("mean connectivity", fontsize=9)
    g = w.genes
    c = axs[1, 0]
    sig = (g["q_k"] < q).to_numpy()
    hi = float(max(g["k_ref"].max(), g["k_other"].max(), 1e-9)) * 1.05
    c.plot([0, hi], [0, hi], color="black", lw=0.8)
    c.scatter(g["k_ref"][~sig], g["k_other"][~sig], s=14, color="#9a9a9a", alpha=0.6, label="not significant")
    c.scatter(g["k_ref"][sig], g["k_other"][sig], s=22, color=C_OTH, label=f"q < {q:g} ({int(sig.sum())})")
    for i in np.argsort(-neg_log10(g["q_k"].to_numpy()) - 1e-6 * g["k_diff"].abs().to_numpy())[:label_top]:
        if sig[i]:
            c.annotate(str(g["gene"].iloc[i]), (g["k_ref"].iloc[i], g["k_other"].iloc[i]), xytext=(4, 4),
                       textcoords="offset points", fontsize=7)
    c.set_xlabel(f"connectivity in {w.reference}")
    c.set_ylabel(f"connectivity in {w.other}")
    c.set_title("gene connectivity", fontsize=9)
    c.legend(frameon=False, fontsize=8)
    t = axs[1, 1]
    t.axis("off")
    st = w.stats
    lines = [f"WGCNA-style baseline: {w.other} vs {w.reference}, power {w.power:g}, {w.network_type}", ""]
    for stat, d, p in zip(st["statistic"], st.iloc[:, 3], st["p"]):
        lines.append(f"{str(stat):<28s} diff = {d:>9.3g}   p = {p:.3g}")
    t.text(0.0, 1.0, "\n".join(lines), va="top", fontsize=8.5, family="monospace")
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig

