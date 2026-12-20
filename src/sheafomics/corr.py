"""Correlation matrices that tolerate missing values (pairwise-complete observations).

``Sheaf`` weights (``pair_correlation``) drop missing values pair by pair. This module gives
the all-pairs matrices used by the density scan and the WGCNA-style baseline the same behaviour, so a gene
with a few missing measurements keeps its edges instead of silently losing all of them.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

METHODS = ("pearson", "spearman")


def rank_columns(M: np.ndarray) -> np.ndarray:
    """Average ranks of each column over its observed values; missing values stay NaN.

    This is the ranking ``pair_correlation(..., "spearman")`` uses, so Spearman is Pearson on these ranks.
    """
    return pd.DataFrame(M).rank().to_numpy(float)


def _pairwise_pearson(M: np.ndarray, min_overlap: int) -> np.ndarray:
    """Pearson correlation of every column pair over the samples where both are observed."""
    obs = ~np.isnan(M)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN columns
        mu = np.nanmean(M, axis=0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    Z = np.where(obs, M - mu, 0.0)                               # centred per column: better conditioned sums
    O = obs.astype(float)
    n = O.T @ O                                                  # complete samples per pair
    sx = Z.T @ O                                                 # sum of z_i over samples shared with j
    sxx = (Z * Z).T @ O
    cov = Z.T @ Z - sx * sx.T / np.maximum(n, 1.0)
    vx = sxx - sx ** 2 / np.maximum(n, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / np.sqrt(vx * vx.T)
        usable = (n >= min_overlap) & (vx > 1e-10 * sxx) & (vx.T > 1e-10 * sxx.T) & (sxx > 0) & (sxx.T > 0)
    r = np.where(usable & np.isfinite(r), np.clip(r, -1.0, 1.0), 0.0)
    np.fill_diagonal(r, np.where(np.diag(usable), 1.0, 0.0))
    return r


def correlation_matrix(M, method: str = "pearson", min_overlap: int = 5, warn: bool = True) -> np.ndarray:
    """Genes x genes correlation of a samples x genes array, ignoring missing values pair by pair.

    ``method="spearman"`` is Pearson on per-column ranks (:func:`rank_columns`). A pair with fewer than
    ``min_overlap`` shared observations, or with no variation on them, gets correlation 0. With ``warn``
    a ``UserWarning`` names how many genes have no usable pair at all (constant, or too few observations).
    Complete data go through ``numpy.corrcoef`` exactly as before.
    """
    if method not in METHODS:
        raise ValueError("method must be 'pearson' or 'spearman'")
    M = np.asarray(M, dtype=float)
    if M.ndim != 2:
        raise ValueError("M must be a samples x genes array")
    if method == "spearman":
        M = rank_columns(M)
    if not np.isnan(M).any():
        return np.nan_to_num(np.corrcoef(M, rowvar=False))
    R = _pairwise_pearson(M, int(min_overlap))
    if warn:
        dead = int((np.abs(R).sum(axis=0) - np.abs(np.diag(R)) == 0).sum())
        if dead:
            warnings.warn(f"{dead} gene(s) have no usable correlation (constant, or fewer than {min_overlap} "
                          "observed samples shared with any other gene); their edges get weight 0",
                          UserWarning, stacklevel=3)
    return R
