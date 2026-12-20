"""Density scan with bootstrap confidence intervals and informative density regions (``sheafomics.viz.density``).

``compare_scans`` gives one number per metric (area between the two groups' curves, permutation p-value). This file
keeps the curves and adds what the curves show:

* bootstrap CIs around each group's curve (samples are resampled within each group; percentile intervals),
* the difference curve (other - reference) with its own CI and a z-score (difference / bootstrap sd),
* the densities where the CI of the difference excludes 0 (highlighted in the plot),
* a table of the most informative density regions: runs of neighbouring densities where the groups differ in the same
  direction, with the peak density, the mean difference and the largest |z|.

The group curves are computed on the raw samples (correlations do not depend on group means). The bootstrap describes
how precisely each curve is estimated; it complements, and does not replace, the permutation test of ``compare_scans``
(which tests the *global* difference). With few densities the "regions" are coarse: refine the ``densities`` grid.

    from sheafomics.viz import bootstrap_scan, plot_scan_with_ci
    boot = bootstrap_scan(X, groups, densities=np.geomspace(0.01, 0.4, 14), n_boot=300)
    print(boot.regions)
    plot_scan_with_ci(boot, save="scan_ci.png")

``bootstrap_scan`` needs only numpy and pandas (plus ``sheafomics.scan``); the plot needs Matplotlib (optional).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..scan import DEFAULT_DENSITIES, full_weights, spectral_scan
from ._backends import require_matplotlib
from ._common import C_OTH, C_REF, resolve_groups

__all__ = ["ScanBootstrap", "bootstrap_scan", "plot_scan_with_ci"]
SCAN_METRICS = ("gap", "trace", "components", "lambda_max", "eigen_ratio")


@dataclass
class ScanBootstrap:
    reference: str
    other: str
    densities: np.ndarray
    metrics: tuple
    curves: dict                 # metric -> DataFrame: density, ref, ref_lo, ref_hi, other, other_lo, other_hi
    diff: dict                   # metric -> DataFrame: density, diff, lo, hi, sd, z, differs
    regions: pd.DataFrame        # most informative density regions (all metrics, best first)
    top_densities: pd.DataFrame  # single densities ranked by |z|
    params: dict = field(default_factory=dict)


def _curves(M, densities, method, rule, metrics, warn):
    c = spectral_scan(full_weights(M, method, rule, warn=warn), densities, False)
    return np.column_stack([c[m].to_numpy(float) for m in metrics])


def _regions(metric, d: pd.DataFrame) -> list:
    """Runs of consecutive densities where the difference CI excludes 0 with the same sign."""
    out, run = [], []
    for i, r in d.iterrows():
        sgn = int(np.sign(r["diff"])) if r["differs"] else 0
        if sgn != 0 and run and sgn == run[0][0]:
            run.append((sgn, i))
        else:
            if run:
                out.append(run)
            run = [(sgn, i)] if sgn != 0 else []
    if run:
        out.append(run)
    rows = []
    for run in out:
        idx = [i for _, i in run]
        seg = d.loc[idx]
        peak = seg.loc[seg["z"].abs().idxmax()]
        rows.append({"metric": metric, "density_from": seg["density"].iloc[0], "density_to": seg["density"].iloc[-1],
                     "n_points": len(seg), "direction": "other higher" if run[0][0] > 0 else "other lower",
                     "mean_diff": float(seg["diff"].mean()), "peak_density": float(peak["density"]),
                     "peak_diff": float(peak["diff"]), "max_abs_z": float(abs(peak["z"]))})
    return rows


def bootstrap_scan(X: pd.DataFrame, groups, densities=DEFAULT_DENSITIES, method: str = "spearman", rule: str = "abs",
                   metrics=("gap", "trace", "components"), n_boot: int = 200, seed: int = 0, reference: str | None = None,
                   ci: float = 0.95) -> ScanBootstrap:
    """Bootstrap the density-scan curves of two groups (samples x genes table ``X``); see the module docstring."""
    groups = pd.Series(groups, index=X.index) if not isinstance(groups, pd.Series) else groups.reindex(X.index)
    labels = sorted(groups.unique(), key=str)
    if len(labels) != 2:
        raise ValueError(f"exactly two groups required, found {labels}")
    bad = [m for m in metrics if m not in SCAN_METRICS]
    if bad:
        raise ValueError(f"unknown metrics {bad}; choose from {SCAN_METRICS}")
    if not 0 < ci < 1 or n_boot < 20:
        raise ValueError("need 0 < ci < 1 and n_boot >= 20")
    ref, oth = resolve_groups(labels, reference)
    M = X.to_numpy(float)
    in_ref = (groups == ref).to_numpy()
    Mr, Mo = M[in_ref], M[~in_ref]
    if min(len(Mr), len(Mo)) < 5:
        raise ValueError("each group needs at least 5 samples")
    dens = np.asarray(densities, float)
    obs_r, obs_o = _curves(Mr, dens, method, rule, metrics, True), _curves(Mo, dens, method, rule, metrics, True)
    rng = np.random.default_rng(seed)
    br = np.empty((n_boot, len(dens), len(metrics)))
    bo = np.empty_like(br)
    for b in range(n_boot):
        br[b] = _curves(Mr[rng.integers(0, len(Mr), len(Mr))], dens, method, rule, metrics, False)
        bo[b] = _curves(Mo[rng.integers(0, len(Mo), len(Mo))], dens, method, rule, metrics, False)
    lo_q, hi_q = 100 * (1 - ci) / 2, 100 * (1 + ci) / 2
    curves, diff, regions = {}, {}, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                    # all-NaN slices (e.g. gap with no edges)
        for k, m in enumerate(metrics):
            d = bo[:, :, k] - br[:, :, k]
            curves[m] = pd.DataFrame({
                "density": dens, "ref": obs_r[:, k], "ref_lo": np.nanpercentile(br[:, :, k], lo_q, axis=0),
                "ref_hi": np.nanpercentile(br[:, :, k], hi_q, axis=0), "other": obs_o[:, k],
                "other_lo": np.nanpercentile(bo[:, :, k], lo_q, axis=0), "other_hi": np.nanpercentile(bo[:, :, k], hi_q, axis=0)})
            lo, hi = np.nanpercentile(d, lo_q, axis=0), np.nanpercentile(d, hi_q, axis=0)
            sd = np.nanstd(d, axis=0, ddof=1)
            dd = obs_o[:, k] - obs_r[:, k]
            diff[m] = pd.DataFrame({"density": dens, "diff": dd, "lo": lo, "hi": hi, "sd": sd,
                                    "z": np.where(sd > 0, dd / np.where(sd > 0, sd, 1), 0.0),
                                    "differs": (lo > 0) | (hi < 0)})
            regions += _regions(m, diff[m])
    reg = pd.DataFrame(regions, columns=["metric", "density_from", "density_to", "n_points", "direction", "mean_diff",
                                         "peak_density", "peak_diff", "max_abs_z"])
    reg = reg.sort_values("max_abs_z", ascending=False, ignore_index=True)
    top = pd.concat([d.assign(metric=m) for m, d in diff.items()], ignore_index=True)
    top = top.assign(abs_z=top["z"].abs()).sort_values("abs_z", ascending=False, ignore_index=True)
    top = top[["metric", "density", "diff", "lo", "hi", "z", "differs"]]
    params = {"method": method, "rule": rule, "n_boot": n_boot, "seed": seed, "ci": ci, "n_ref": len(Mr), "n_other": len(Mo)}
    return ScanBootstrap(ref, oth, dens, tuple(metrics), curves, diff, reg, top, params)


def plot_scan_with_ci(b: ScanBootstrap, metrics=None, logx: bool = True, save: str | None = None):
    """Per metric: both curves with CI ribbons (top) and the difference with its CI (bottom). Densities where the
    difference CI excludes 0 are shaded; the peak |z| density of each metric is marked."""
    plt = require_matplotlib("density-scan figure")
    ms = list(metrics) if metrics is not None else list(b.metrics)
    fig, axs = plt.subplots(2, len(ms), figsize=(4.6 * len(ms), 6.4), sharex="col", squeeze=False,
                            gridspec_kw={"height_ratios": [2, 1.3]}, layout="constrained")
    for j, m in enumerate(ms):
        c, d = b.curves[m], b.diff[m]
        top, bot = axs[0, j], axs[1, j]
        for col, lab, colr in (("ref", b.reference, C_REF), ("other", b.other, C_OTH)):
            top.fill_between(c["density"], c[f"{col}_lo"], c[f"{col}_hi"], color=colr, alpha=0.2, lw=0)
            top.plot(c["density"], c[col], "-o", ms=3, color=colr, label=lab)
        bot.fill_between(d["density"], d["lo"], d["hi"], color="#555", alpha=0.2, lw=0)
        bot.plot(d["density"], d["diff"], "-o", ms=3, color="#333")
        bot.axhline(0, color="black", lw=0.8)
        xs = d["density"].to_numpy()
        edges = np.concatenate([[xs[0]], np.sqrt(xs[:-1] * xs[1:]) if logx else (xs[:-1] + xs[1:]) / 2, [xs[-1]]])
        for i in np.where(d["differs"].to_numpy())[0]:
            for ax in (top, bot):
                ax.axvspan(edges[i], edges[i + 1], color="#f2c94c", alpha=0.25, lw=0)
        if len(d) and d["z"].abs().max() > 0:
            k = int(d["z"].abs().idxmax())
            bot.annotate(f"max |z| = {abs(d['z'][k]):.1f}", (d["density"][k], d["diff"][k]), xytext=(0, 12),
                         textcoords="offset points", ha="center", fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.6))
        top.set_title(m, fontsize=10)
        if logx:
            bot.set_xscale("log")
        bot.set_xlabel("edge density")
        if j == 0:
            top.set_ylabel(f"value ({b.params['ci']:.0%} bootstrap CI)")
            bot.set_ylabel(f"difference ({b.other} - {b.reference})")
            top.legend(frameon=False, fontsize=8)
    fig.suptitle("density scan: shaded = CI of the difference excludes 0", fontsize=10)
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
