"""Threshold-free analysis: follow the network over a grid of edge densities and compare groups.

A *density* ``p`` keeps the strongest ``p`` fraction of gene pairs, so both groups have the same
number of edges at every point of the scan (this removes the density confound; Section 'Persistent
Laplacian' of the paper). Curves of the statistics against ``p`` are compared by the mean absolute
gap between the two groups' curves, tested by permuting the group labels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .compare import center_within_groups, permutation_pvalue
from .corr import correlation_matrix
from .normalise import top_k_mask, transform_weights
from .stats import spectrum_summary
from .topology import betti, clique_complex

DEFAULT_DENSITIES = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30)
METRICS = ("gap", "trace", "components", "lambda_max", "eigen_ratio", "beta1")


def full_weights(M: np.ndarray, method: str = "spearman", rule: str = "abs", min_overlap: int = 5,
                 warn: bool = True, **kw) -> np.ndarray:
    """Dense symmetric weight matrix over *all* gene pairs from a samples x genes array.

    Missing values (NaN) are ignored pair by pair, as in the sheaf path, so a gene with a few missing
    measurements keeps its edges. A pair with
    fewer than ``min_overlap`` shared observations gets weight 0, and ``warn`` reports genes that end up
    with no usable pair at all. See :func:`sheafomics.corr.correlation_matrix`.
    """
    R = correlation_matrix(M, method, min_overlap=min_overlap, warn=warn)
    n = R.shape[0]
    iu = np.triu_indices(n, 1)
    W = np.zeros((n, n))
    W[iu] = transform_weights(np.abs(R[iu]), rule, **kw)
    return W + W.T


def threshold_density(W: np.ndarray, p: float) -> tuple:
    """Keep exactly the strongest ``p`` fraction of pairs: ``max(1, round(p * n_pairs))`` edges.

    Returns ``(thresholded W, tau)``, where ``tau`` is the weakest kept weight. Pairs with equal weights are ordered by their
    position in the upper triangle (row by row), so ties at the threshold never add edges beyond the requested number and the
    result is deterministic. When many weights tie at the threshold, which of them are kept is arbitrary: read a scan in that
    regime with care.
    """
    if not 0 < p <= 1:
        raise ValueError("density must be in (0, 1]")
    n = W.shape[0]
    iu = np.triu_indices(n, 1)
    vals = W[iu]
    k = max(1, int(round(p * len(vals))))
    keep, tau = top_k_mask(vals, k)                                 # ties at the k-th value are cut in pair order
    out = np.zeros_like(W)
    out[iu[0][keep], iu[1][keep]] = vals[keep]
    return out + out.T, float(tau)


def _row(W: np.ndarray, loops: bool, tau: float) -> dict:
    A = sp.csr_matrix(W)
    ncomp, lab = connected_components(A, directed=False)
    big = np.bincount(lab).argmax()
    idx = np.where(lab == big)[0]
    sub = A[idx][:, idx]
    d = np.asarray(sub.sum(1)).ravel()
    L = sp.diags(d) - sub
    _, s = spectrum_summary(L)
    row = {"edges": int(A.nnz // 2), "components": int(ncomp), "genes_in_lcc": len(idx),
           "trace": float(np.asarray(A.sum(1)).sum()), "gap": s["gap"], "lambda_max": s["lambda_max"],
           "eigen_ratio": s["eigen_ratio"]}
    if loops:
        cx = clique_complex(W, 0.0)
        b = betti(cx)
        row.update({"triangles": cx.n_tris, "beta1": b[1]})
    return row


def spectral_scan(W_full: np.ndarray, densities=DEFAULT_DENSITIES, loops: bool = False) -> pd.DataFrame:
    """One row per density: edges, components, LCC size, trace, gap, lambda_max, eigen ratio (and beta1)."""
    rows = []
    for p in densities:
        Wp, tau = threshold_density(W_full, p)
        r = _row(Wp, loops, tau)
        r.update({"density": p, "tau": tau})
        rows.append(r)
    cols = ["density", "tau"] + [c for c in rows[0] if c not in ("density", "tau")]
    return pd.DataFrame(rows)[cols]


@dataclass
class ScanResult:
    reference: str
    other: str
    curves: pd.DataFrame      # long format: group, density, statistics
    stats: pd.DataFrame       # one row per metric: observed area between curves, p
    params: dict


def _area(c_ref: pd.DataFrame, c_oth: pd.DataFrame, metric: str) -> float:
    a, b = c_ref[metric].to_numpy(float), c_oth[metric].to_numpy(float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.mean(np.abs(a[ok] - b[ok]))) if ok.any() else float("nan")


def compare_scans(X: pd.DataFrame, groups, densities=DEFAULT_DENSITIES, method: str = "spearman",
                  rule: str = "abs", metrics=("gap", "trace", "components"), n_perm: int = 200,
                  seed: int = 0, reference: str | None = None, loops: bool = False,
                  center: bool = True) -> ScanResult:
    """Compare two groups over a density scan (samples x genes table ``X``).

    The statistic of each metric is the mean absolute difference between the two groups' curves;
    p-values come from shuffling the group labels and recomputing both curves.

    ``center`` (default ``True``) subtracts each group's own mean from every gene before
    the correlations are computed and the labels are permuted. Correlations within a group do not change,
    but without centering a mean shift between groups leaks into both permuted groups, inflates their
    correlations and makes the null too narrow (false positives). ``center=False`` permutes without centering.
    Missing values are handled pair by pair (see :func:`full_weights`).
    """
    groups = pd.Series(groups, index=X.index) if not isinstance(groups, pd.Series) else groups.reindex(X.index)
    labels = sorted(groups.unique())
    if len(labels) != 2:
        raise ValueError(f"exactly two groups required, found {labels}")
    bad = [m for m in metrics if m not in METRICS]
    if bad:
        raise ValueError(f"unknown metrics {bad}; choose from {METRICS}")
    if "beta1" in metrics and not loops:
        raise ValueError("metric 'beta1' needs loops=True (observed curves only; it is not permutation-tested)")
    ref = reference if reference is not None else ("Normal" if "Normal" in labels else labels[0])
    oth = [g for g in labels if g != ref][0]
    M = X.to_numpy(float)
    in_ref = (groups == ref).to_numpy()
    if min(in_ref.sum(), (~in_ref).sum()) < 5:
        raise ValueError("each group needs at least 5 samples")
    n_missing = int(np.isnan(M).sum())
    if center:
        M = center_within_groups(M, in_ref, scale=(center == "standardise"))
    cr = spectral_scan(full_weights(M[in_ref], method, rule), densities, loops)
    co = spectral_scan(full_weights(M[~in_ref], method, rule), densities, loops)
    test_metrics = [m for m in metrics if m != "beta1"]
    obs = {m: _area(cr, co, m) for m in metrics}
    rng = np.random.default_rng(seed)
    nr, N = int(in_ref.sum()), len(M)
    null = {m: np.empty(n_perm) for m in test_metrics}
    for b in range(n_perm):
        p = rng.permutation(N)
        ca = spectral_scan(full_weights(M[p[:nr]], method, rule, warn=False), densities, False)
        cb = spectral_scan(full_weights(M[p[nr:]], method, rule, warn=False), densities, False)
        for m in test_metrics:
            null[m][b] = _area(ca, cb, m)
    st = pd.DataFrame({"metric": list(metrics), "area_between_curves": [obs[m] for m in metrics],
                       "p": [permutation_pvalue(obs[m], null[m], two_sided=False) if m in null else np.nan
                             for m in metrics]})
    curves = pd.concat([cr.assign(group=ref), co.assign(group=oth)], ignore_index=True)
    return ScanResult(ref, oth, curves, st, {"densities": list(densities), "method": method, "rule": rule,
                                             "n_perm": n_perm, "seed": seed, "loops": loops,
                                             "center": center, "n_missing_values": n_missing})
