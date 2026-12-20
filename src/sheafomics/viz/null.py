"""Permutation null distributions (``sheafomics.viz.null``).

``compare_groups(..., keep_null=True)`` keeps the permutation nulls on the result (``result.null``); nothing is recomputed here.
:func:`permutation_null_table` summarises them and re-derives every p-value as a check; :func:`plot_permutation_null` draws the
histograms with the observed value, for the three global statistics and optionally for single relations.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..compare import permutation_pvalue
from ._backends import require_matplotlib
from ._common import C_OTH, save_figure

__all__ = ["permutation_null_table", "plot_permutation_null"]
_TWO_SIDED = (True, True, False)                     # trace, gap, Frobenius (a distance: one-sided), as in compare_groups
_DIFF = "difference (other - reference)"


def _null(result) -> dict:
    null = getattr(result, "null", None)
    if not null:
        raise ValueError("no permutation nulls on this result: run compare_groups(..., keep_null=True)")
    return null


def permutation_null_table(result) -> pd.DataFrame:
    """Per global statistic: observed value, null mean, SD and 2.5% / 97.5% quantiles, reported p and p re-derived."""
    null = _null(result)["statistics"]
    obs = result.stats[_DIFF].to_numpy(float)
    rows = []
    for k, (name, two) in enumerate(zip(result.stats["statistic"], _TWO_SIDED)):
        x = null[:, k]
        rows.append({"statistic": name, "observed": obs[k], "null_mean": float(x.mean()), "null_sd": float(x.std(ddof=1)),
                     "null_lo": float(np.quantile(x, 0.025)), "null_hi": float(np.quantile(x, 0.975)),
                     "p": float(result.stats["p"].iloc[k]), "p_recomputed": permutation_pvalue(obs[k], x, two_sided=two),
                     "n_perm": len(x)})
    return pd.DataFrame(rows)


def _select(result, relations, top: int) -> list:
    rel = result.relations
    picked = []
    for r in ([] if relations is None else ([relations] if isinstance(relations, (str, int)) else list(relations))):
        k = int(r) if isinstance(r, (int, np.integer)) else list(rel["label"]).index(r)
        picked.append(k)
    if top:
        if "p_w" not in rel:
            raise ValueError("top needs relation tests (compare_groups(..., relation_tests=True))")
        picked += [int(k) for k in np.argsort(rel["p_w"].to_numpy(), kind="stable") if int(k) not in picked][:top]
    return picked


def plot_permutation_null(result, relations=None, top: int = 0, bins: int = 40, save: str | None = None):
    """Histograms of the permutation nulls (grey) with the observed value (orange; dashed mirror for two-sided tests).

    Always the three global statistics; ``relations`` (labels or row numbers) and ``top`` (the n relations with the smallest p)
    add panels for the weight change of single relations (needs ``keep_null=True`` with relation tests).
    """
    plt = require_matplotlib("permutation null figure")
    null = _null(result)
    panels = [(str(n), null["statistics"][:, k], float(result.stats[_DIFF].iloc[k]), float(result.stats["p"].iloc[k]), t)
              for k, (n, t) in enumerate(zip(result.stats["statistic"], _TWO_SIDED))]
    chosen = _select(result, relations, top)
    if chosen:
        if "relations" not in null:
            raise ValueError("relation nulls were not kept: use compare_groups(..., relation_tests=True, keep_null=True)")
        rel = result.relations
        panels += [(f"weight change: {rel['label'].iloc[k]}", null["relations"][:, k], float(rel["w_diff"].iloc[k]),
                    float(rel["p_w"].iloc[k]) if "p_w" in rel else float("nan"), True) for k in chosen]
    ncol = 3
    nrow = math.ceil(len(panels) / ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(12.5, 3.1 * nrow), layout="constrained", squeeze=False)
    for ax, (name, x, obs, p, two) in zip(axs.ravel(), panels):
        ax.hist(x, bins=bins, color="#bbbbbb", edgecolor="white")
        ax.axvline(obs, color=C_OTH, lw=2)
        if two:
            ax.axvline(-obs, color=C_OTH, lw=1, ls="--")
        ax.set_title(f"{name}\nobserved {obs:.3g}, p = {p:.3g}", fontsize=9)
        ax.set_xlabel(f"{result.other} - {result.reference}" if two else "distance")
        ax.set_ylabel("permutations")
    for ax in axs.ravel()[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"permutation nulls ({len(panels[0][1])} permutations)", fontsize=10)
    if save:
        save_figure(fig, save)
    return fig
