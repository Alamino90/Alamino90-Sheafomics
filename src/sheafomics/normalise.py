"""Normalisation helpers (levels 1 and 2 of the paper).

* ``transform_weights``  : edge-weight normalisation from absolute correlations
* ``Standardiser``       : coordinate standardisation with *pooled, reusable* parameters
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

WEIGHT_RULES = ("abs", "minmax", "max", "robust", "rank", "fisher", "power")


def transform_weights(a, method: str = "minmax", beta: float = 6.0,
                      q=(0.01, 0.99), eps: float = 1e-6) -> np.ndarray:
    """Map absolute correlations ``a`` (1-d array) to non-negative edge weights.

    Parameter-free rules (``abs``, ``fisher``, ``power``) put different groups on a common
    scale automatically. Data-dependent rules (``minmax``, ``max``, ``robust``, ``rank``)
    compare *structure* only when applied per group.
    """
    a = np.nan_to_num(np.asarray(a, dtype=float), nan=0.0)
    if method == "abs":
        return a.copy()
    if method == "minmax":
        span = a.max() - a.min()
        return (a - a.min()) / span if span > 0 else np.zeros_like(a)
    if method == "max":
        return a / a.max() if a.max() > 0 else np.zeros_like(a)
    if method == "robust":
        lo, hi = np.quantile(a, q)
        return np.clip((a - lo) / (hi - lo), 0.0, 1.0) if hi > lo else np.zeros_like(a)
    if method == "rank":
        return rankdata(a) / a.size
    if method == "fisher":
        return np.arctanh(np.clip(a, 0.0, 1.0 - eps))
    if method == "power":
        return a ** beta
    raise ValueError(f"unknown weight rule {method!r}; choose from {WEIGHT_RULES}")


class Standardiser:
    """Standardise columns with parameters fitted once (e.g. on pooled groups).

    ``method``: ``"z"`` (mean/sd), ``"robust"`` (median/MAD) or ``"none"``.
    Fit on the pooled data and transform both groups with the same object so that
    energies of the two groups are comparable.
    """

    def __init__(self, method: str = "z"):
        if method not in ("z", "robust", "none"):
            raise ValueError("method must be 'z', 'robust' or 'none'")
        self.method = method
        self.center_: pd.Series | None = None
        self.scale_: pd.Series | None = None

    def fit(self, X: pd.DataFrame) -> "Standardiser":
        if self.method == "z":
            self.center_, self.scale_ = X.mean(), X.std(ddof=0)
        elif self.method == "robust":
            self.center_ = X.median()
            self.scale_ = 1.4826 * (X - self.center_).abs().median()
        else:
            self.center_ = pd.Series(0.0, index=X.columns)
            self.scale_ = pd.Series(1.0, index=X.columns)
        self.scale_ = self.scale_.replace(0.0, 1.0).fillna(1.0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.center_ is None:
            raise RuntimeError("call fit() first")
        return (X - self.center_) / self.scale_

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)


def top_k_mask(vals, k: int) -> tuple:
    """Boolean mask of the ``k`` largest values, and the weakest kept value ``(mask, kth)``.

    Values tied at the cut-off are taken in position order, so the mask holds exactly ``k`` entries however many values tie.
    """
    vals = np.asarray(vals)
    m = len(vals)
    k = int(min(max(k, 0), m))
    keep = np.zeros(m, dtype=bool)
    if k == 0:
        return keep, float("inf")
    kth = np.partition(vals, m - k)[m - k]                       # k-th largest value
    keep = vals > kth                                            # strictly stronger values: always kept (fewer than k)
    need = k - int(keep.sum())                                   # room left for the values that tie with the k-th (>= 1)
    if need > 0:
        keep[np.flatnonzero(vals == kth)[:need]] = True
    return keep, float(kth)


def strongest_fraction_mask(vals, density: float) -> tuple:
    """Mask of the strongest ``density`` fraction of ``vals``, with ties at the cut-off cut in position order.

    Without ties this keeps exactly the values above ``np.quantile(vals, 1 - density)``; with ties it still keeps that many
    (never fewer, never more). ``density=1`` keeps every value. Returns ``(mask, weakest kept value)``.
    """
    if not 0.0 <= density <= 1.0:
        raise ValueError("density must be between 0 and 1")
    m = len(vals)
    if density >= 1.0:                                                 # everything: nothing lies below the cut-off
        return top_k_mask(vals, m)
    pos = (1.0 - density) * (m - 1) if m else 0.0                     # position of the quantile among the sorted values
    if abs(pos - round(pos)) < 1e-9:                                  # 0.8 * 5 must be 1, not 0.9999999999999998
        pos = float(round(pos))
    k = m - 1 - int(np.floor(pos)) if m else 0                         # number of values above the interpolated quantile
    return top_k_mask(vals, k)
