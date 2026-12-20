"""Estimators of matrix-valued restriction maps between two blocks of coordinates.

For a graph edge (u, v) with data blocks ``Xu`` (m x du) and ``Xv`` (m x dv):

* :func:`cca`         canonical directions ``A``, ``B`` and canonical correlations ``rho``: the rows
                      ``a_i'x_u - b_i'x_v`` compare unit-variance canonical variates (the edge stalk is the canonical space)
* :func:`regression`  ``x_u ~ B x_v`` (ridge least squares) and the multiple correlation of each coordinate of u
* :func:`procrustes`  the orthogonal ``Omega`` with ``Xu ~ Xv Omega`` (a "connection" map) and its fit quality

With one-dimensional blocks all three reduce to the scalar signed relation used elsewhere in the package.
"""
from __future__ import annotations

import numpy as np


def _inv_sqrt(C: np.ndarray, ridge: float) -> np.ndarray:
    C = (C + C.T) / 2.0
    scale = float(np.trace(C)) / len(C) if np.trace(C) > 0 else 1.0
    w, V = np.linalg.eigh(C + ridge * scale * np.eye(len(C)))
    w = np.clip(w, 1e-12 * max(float(w.max()), 1e-300), None)
    return (V / np.sqrt(w)) @ V.T


def cca(Xu: np.ndarray, Xv: np.ndarray, k: int | None = None, ridge: float = 1e-6):
    """Canonical correlation analysis. Returns ``(A, B, rho)`` with ``A`` (du x k), ``B`` (dv x k).

    Canonical variates ``Xu A`` and ``Xv B`` have unit variance and are positively correlated with
    correlations ``rho`` (descending). ``ridge`` is relative to the mean variance.
    """
    Xu, Xv = Xu - Xu.mean(0), Xv - Xv.mean(0)
    m = len(Xu)
    Wu, Wv = _inv_sqrt(Xu.T @ Xu / m, ridge), _inv_sqrt(Xv.T @ Xv / m, ridge)
    U, S, Vt = np.linalg.svd(Wu @ (Xu.T @ Xv / m) @ Wv, full_matrices=False)
    kk = min(len(S), k or len(S))
    return Wu @ U[:, :kk], Wv @ Vt[:kk].T, np.clip(S[:kk], 0.0, 1.0)


def regression(Xu: np.ndarray, Xv: np.ndarray, ridge: float = 1e-6):
    """Ridge regression of the coordinates of u on those of v. Returns ``(B, R)``: ``B`` (du x dv) with
    ``x_u ~ B x_v`` and ``R`` (du,) the multiple correlation sqrt(R^2) of each coordinate."""
    Xu, Xv = Xu - Xu.mean(0), Xv - Xv.mean(0)
    m = len(Xu)
    Cvv = Xv.T @ Xv / m
    reg = ridge * (float(np.trace(Cvv)) / len(Cvv) if np.trace(Cvv) > 0 else 1.0)
    Bt = np.linalg.solve(Cvv + reg * np.eye(len(Cvv)), Xv.T @ Xu / m)
    resid = Xu - Xv @ Bt
    r2 = 1.0 - (resid ** 2).sum(0) / np.maximum((Xu ** 2).sum(0), 1e-300)
    return Bt.T, np.sqrt(np.clip(r2, 0.0, 1.0))


def procrustes(Xu: np.ndarray, Xv: np.ndarray):
    """Orthogonal Procrustes. Returns ``(Omega, strength)`` with ``Xu ~ Xv Omega`` (so ``x_u ~ Omega' x_v``) and
    ``strength = sum of singular values / sqrt(|Xu|^2 |Xv|^2)`` in [0, 1] (equals |r| for one-dimensional blocks)."""
    if Xu.shape[1] != Xv.shape[1]:
        raise ValueError("procrustes needs blocks of equal width")
    Xu, Xv = Xu - Xu.mean(0), Xv - Xv.mean(0)
    P, S, Qt = np.linalg.svd(Xv.T @ Xu)
    denom = np.sqrt(float((Xu ** 2).sum()) * float((Xv ** 2).sum()))
    return P @ Qt, float(np.clip(S.sum() / denom, 0.0, 1.0)) if denom > 0 else 0.0
