"""WGCNA-style baseline for the two-group comparison.

A compact numpy re-implementation of the core of the WGCNA recipe (Zhang & Horvath 2005; Langfelder &
Horvath 2008) so that the sheaf and density-scan tests can be run next to a standard co-expression analysis
on the same data: soft-threshold adjacency, scale-free fit, connectivity and the topological overlap matrix.

It is **not** the WGCNA R package and has not been checked against it numerically. Missing from this
baseline: module detection (dynamic tree cut), module preservation statistics, consensus networks, the
other TOM variants. Where the R documentation is silent (empty bins in the scale-free fit, the sign of R^2)
the choices are stated in the docstrings. Equal-width bins, ``lm(log p(k) ~ log k)``, the 0.85 cut, the
default power grid and the ``min`` TOM denominator follow the WGCNA documentation.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .compare import center_within_groups, fdr_bh, permutation_pvalue
from .corr import correlation_matrix

POWER_VECTOR = tuple(range(1, 11)) + (12, 14, 16, 18, 20)      # WGCNA's default powerVector
NETWORK_TYPES = ("unsigned", "signed", "signed hybrid")


def wgcna_adjacency(R, power: float, network_type: str = "unsigned") -> np.ndarray:
    """Soft-threshold adjacency of a correlation matrix ``R`` (zero diagonal).

    ``unsigned``: ``|r|^power``; ``signed``: ``((1 + r) / 2)^power``; ``signed hybrid``: ``max(r, 0)^power``.
    """
    R = np.asarray(R, dtype=float)
    if network_type == "unsigned":
        A = np.abs(R) ** power
    elif network_type == "signed":
        A = ((1.0 + R) / 2.0) ** power
    elif network_type == "signed hybrid":
        A = np.clip(R, 0.0, None) ** power
    else:
        raise ValueError(f"network_type must be one of {NETWORK_TYPES}")
    np.fill_diagonal(A, 0.0)
    return A


def scale_free_fit(k, n_bins: int = 10) -> tuple:
    """Scale-free topology fit of a connectivity vector: ``(signed_r2, slope, r2)``.

    ``k`` is cut into ``n_bins`` equal-width bins; ``log10`` of the relative frequency is regressed on
    ``log10`` of the mean connectivity of the bin (the model ``lm(log.p.dk ~ log.dk)`` of WGCNA's
    ``scaleFreeFitIndex``). Empty bins are dropped (the R documentation does not say how it treats them).
    ``signed_r2 = -sign(slope) * r2`` so that a rising frequency never counts as a good fit.
    Returns NaNs when fewer than three bins are occupied or the frequencies are all equal.
    """
    k = np.asarray(k, dtype=float)
    k = k[np.isfinite(k)]
    if len(k) < 3 or k.max() <= k.min():
        return float("nan"), float("nan"), float("nan")
    _, edges = np.histogram(k, bins=n_bins)
    idx = np.digitize(k, edges[1:-1])                           # same bins as np.histogram (last one closed)
    count = np.bincount(idx, minlength=n_bins).astype(float)
    total = np.bincount(idx, weights=k, minlength=n_bins)
    keep = (count > 0) & (total > 0)
    if keep.sum() < 3:
        return float("nan"), float("nan"), float("nan")
    x = np.log10(total[keep] / count[keep])
    y = np.log10(count[keep] / len(k))
    if np.ptp(x) == 0 or np.ptp(y) == 0:                         # no spread: the fit is undefined
        return float("nan"), float("nan"), float("nan")
    slope = float(np.polyfit(x, y, 1)[0])
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    return -float(np.sign(slope)) * r2, slope, r2


def soft_threshold_scan(R, powers=POWER_VECTOR, network_type: str = "unsigned") -> pd.DataFrame:
    """Scale-free fit and connectivity summary for each candidate power (cf. ``pickSoftThreshold``)."""
    rows = []
    for p in powers:
        k = wgcna_adjacency(R, p, network_type).sum(axis=1)
        s, slope, _ = scale_free_fit(k)
        rows.append({"power": p, "sft_r2": s, "slope": slope, "mean_k": float(np.mean(k)),
                     "median_k": float(np.median(k)), "max_k": float(np.max(k))})
    return pd.DataFrame(rows)


def pick_soft_threshold(scan: pd.DataFrame, r2_cut: float = 0.85):
    """Lowest power whose signed scale-free fit exceeds ``r2_cut``; ``None`` if no power does."""
    ok = scan[scan["sft_r2"] > r2_cut]
    return None if ok.empty else ok["power"].iloc[0]


def topological_overlap(A) -> np.ndarray:
    """Topological overlap matrix of a weighted adjacency (zero diagonal), ``min`` denominator.

    ``TOM_ij = (sum_u a_iu a_uj + a_ij) / (min(k_i, k_j) + 1 - a_ij)`` with ``k_i = sum_u a_iu``;
    the diagonal is 1 (Zhang & Horvath 2005).
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix")
    if np.any(np.diag(A) != 0):
        raise ValueError("the adjacency needs a zero diagonal")
    k = A.sum(axis=1)
    T = (A @ A + A) / (np.minimum.outer(k, k) + 1.0 - A)
    np.fill_diagonal(T, 1.0)
    return T


def _frob(a, b, iu) -> float:
    return float(np.sqrt(np.sum((a[iu] - b[iu]) ** 2)))


@dataclass
class WgcnaComparison:
    reference: str
    other: str
    power: float
    network_type: str
    stats: pd.DataFrame        # mean connectivity, adjacency distance, TOM distance with permutation p-values
    genes: pd.DataFrame        # per gene: connectivity in each group, difference, p_k and q_k (BH)
    power_scan: pd.DataFrame   # scale-free fit of the pooled (centred) sample for each candidate power
    params: dict

    def significant(self, q: float = 0.05) -> pd.DataFrame:
        return self.genes[self.genes["q_k"] < q].sort_values("q_k")


def compare_wgcna(X: pd.DataFrame, groups, power: float | None = None, network_type: str = "unsigned",
                  method: str = "pearson", n_perm: int = 200, seed: int = 0, reference: str | None = None,
                  center: bool = True, tom: bool = True, r2_cut: float = 0.85, powers=POWER_VECTOR,
                  fallback_power: float = 6) -> WgcnaComparison:
    """Two-group comparison of WGCNA-style networks on a samples x genes table ``X``.

    One soft-threshold power is chosen on the pooled sample (``pickSoftThreshold`` rule: lowest power with a
    signed scale-free fit above ``r2_cut``; ``fallback_power`` with a warning if none qualifies) unless
    ``power`` is given, and is then kept fixed for both groups and every permutation. Statistics, each with a
    label-permutation p-value (correlations re-estimated in every permutation):

    * mean connectivity difference (other - reference), two-sided; the analogue of the trace difference;
    * adjacency distance, the Frobenius norm of the adjacency difference over gene pairs, one-sided;
    * TOM distance, the same on the topological overlap matrix (skip with ``tom=False``), one-sided;
    * per gene, the connectivity difference with a two-sided p-value and BH q-value (``genes`` table), the
      analogue of the relation-level table.

    ``center`` removes each group's mean before correlations are computed and labels permuted (see
    :func:`sheafomics.compare.compare_groups`); it also applies to the pooled sample used to pick the power.
    Missing values are ignored pair by pair.
    """
    if network_type not in NETWORK_TYPES:
        raise ValueError(f"network_type must be one of {NETWORK_TYPES}")
    groups = pd.Series(groups, index=X.index) if not isinstance(groups, pd.Series) else groups.reindex(X.index)
    labels = sorted(groups.unique())
    if len(labels) != 2:
        raise ValueError(f"exactly two groups required, found {labels}")
    ref = reference if reference is not None else ("Normal" if "Normal" in labels else labels[0])
    if ref not in labels:
        raise ValueError(f"reference {ref!r} not among {labels}")
    oth = [g for g in labels if g != ref][0]
    M = X.to_numpy(float)
    in_ref = (groups == ref).to_numpy()
    nr, N = int(in_ref.sum()), len(M)
    if min(nr, N - nr) < 5:
        raise ValueError("each group needs at least 5 samples")
    if center:
        M = center_within_groups(M, in_ref)

    scan = soft_threshold_scan(correlation_matrix(M, method, warn=False), powers, network_type)
    chosen = power
    if chosen is None:
        chosen = pick_soft_threshold(scan, r2_cut)
        if chosen is None:
            warnings.warn(f"no power reached a scale-free fit above {r2_cut}; using fallback_power={fallback_power}",
                          UserWarning, stacklevel=2)
            chosen = fallback_power
    if chosen <= 0:
        raise ValueError("power must be positive")

    n = M.shape[1]
    iu = np.triu_indices(n, 1)

    def summarise(Ma, Mb, warn):
        Aa = wgcna_adjacency(correlation_matrix(Ma, method, warn=warn), chosen, network_type)
        Ab = wgcna_adjacency(correlation_matrix(Mb, method, warn=warn), chosen, network_type)
        ka, kb = Aa.sum(axis=1), Ab.sum(axis=1)
        d_tom = _frob(topological_overlap(Aa), topological_overlap(Ab), iu) if tom else float("nan")
        return ka, kb, (float(ka.mean() - kb.mean()), _frob(Aa, Ab, iu), d_tom)

    k_oth, k_ref, obs = summarise(M[~in_ref], M[in_ref], True)           # other first: differences are other - ref
    obs_dk = k_oth - k_ref

    rng = np.random.default_rng(seed)
    null = np.empty((n_perm, 3))
    null_k = np.empty((n_perm, n))
    for b in range(n_perm):
        p = rng.permutation(N)
        ka, kb, s = summarise(M[p[:nr]], M[p[nr:]], False)
        null[b] = s
        null_k[b] = ka - kb
    pv = [permutation_pvalue(obs[0], null[:, 0]), permutation_pvalue(obs[1], null[:, 1], two_sided=False),
          permutation_pvalue(obs[2], null[:, 2], two_sided=False) if tom else float("nan")]
    stats = pd.DataFrame({
        "statistic": ["mean connectivity", "adjacency distance", "TOM distance"],
        "reference": [float(k_ref.mean()), np.nan, np.nan], "other": [float(k_oth.mean()), np.nan, np.nan],
        "difference (other - reference)": list(obs), "p": pv})
    p_k = np.array([permutation_pvalue(obs_dk[g], null_k[:, g]) for g in range(n)])
    genes = pd.DataFrame({"gene": list(X.columns), "k_ref": k_ref, "k_other": k_oth, "k_diff": obs_dk,
                          "p_k": p_k, "q_k": fdr_bh(p_k)})
    params = {"power": float(chosen), "power_given": power is not None, "network_type": network_type,
              "method": method, "n_perm": n_perm, "seed": seed, "center": center, "tom": tom,
              "r2_cut": r2_cut, "n_ref": nr, "n_other": N - nr, "n_genes": n}
    return WgcnaComparison(ref, oth, float(chosen), network_type, stats, genes, scan, params)
