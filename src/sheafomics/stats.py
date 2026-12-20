"""Spectral summaries shared by graphs and scalar-stalk sheaves."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def sym_normalise(L) -> np.ndarray:
    """D^{-1/2} L D^{-1/2} with D = diag(L); coordinates with zero diagonal are left at zero."""
    L = L.toarray() if sp.issparse(L) else np.asarray(L, float)
    d = np.diag(L).copy()
    inv = np.zeros_like(d)
    inv[d > 0] = d[d > 0] ** -0.5
    return L * inv[:, None] * inv[None, :]


def spectrum_summary(L, tol_rel: float = 1e-9) -> tuple[np.ndarray, dict]:
    """Eigenvalues (ascending, clipped at 0) and the standard statistics.

    Keys: ``size``, ``dim_kernel``, ``trace``, ``gap`` (smallest non-zero eigenvalue),
    ``lambda_max``, ``eigen_ratio``, ``kirchhoff``, ``gap_sym``, ``max_sym`` (<= 2).
    """
    A = L.toarray() if sp.issparse(L) else np.asarray(L, float)
    n = A.shape[0]
    lam = np.clip(np.linalg.eigvalsh(A), 0.0, None)
    tol = tol_rel * max(lam[-1], 1e-300)
    pos = lam[lam > tol]
    sym = np.linalg.eigvalsh(sym_normalise(A))
    out = {
        "size": n,
        "dim_kernel": int(n - len(pos)),
        "trace": float(np.trace(A)),
        "gap": float(pos[0]) if len(pos) else float("nan"),
        "lambda_max": float(lam[-1]),
        "eigen_ratio": float(lam[-1] / pos[0]) if len(pos) else float("nan"),
        "kirchhoff": float(n * np.sum(1.0 / pos)) if len(pos) else float("nan"),
        "gap_sym": float(sym[1]) if n > 1 else float("nan"),
        "max_sym": float(sym[-1]),
    }
    return lam, out


def auc(a, b) -> float:
    """P(a > b) (Mann-Whitney), ties counted half."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    allv = np.concatenate([a, b])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    return float((ranks[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def spectrum_summary_sparse(L, k_zero: int = 6, max_k: int = 64) -> dict:
    """Partial-spectrum version of :func:`spectrum_summary` for large sparse Laplacians.

    Returns the same keys; ``kirchhoff`` is NaN (it needs the whole spectrum). The kernel dimension is
    found by asking for the ``k`` smallest eigenvalues (shift-invert) and doubling ``k`` while all of them
    are zero; if it still saturates at ``max_k`` the value is a lower bound and ``kernel_is_lower_bound`` is True.
    """
    from scipy.sparse.linalg import eigsh
    L = sp.csr_matrix(L, dtype=float)
    n = L.shape[0]
    if n <= 4:
        _, out = spectrum_summary(L)
        out["kernel_is_lower_bound"] = False
        return out
    lmax = float(eigsh(L, k=1, which="LA", return_eigenvectors=False)[0])
    tol = 1e-9 * max(lmax, 1e-300)
    sigma = -1e-4 * max(lmax, 1.0)
    k = min(k_zero, n - 1)
    while True:
        small = np.sort(eigsh(L, k=k, sigma=sigma, which="LM", return_eigenvectors=False))
        zeros = int((small < tol).sum())
        if zeros < k or k >= min(max_k, n - 1):
            break
        k = min(2 * k, max_k, n - 1)
    saturated = zeros == k
    gap = float(small[zeros]) if zeros < k else float("nan")
    d = L.diagonal()
    inv = np.zeros_like(d)
    inv[d > 0] = d[d > 0] ** -0.5
    Ls = sp.diags(inv) @ L @ sp.diags(inv)
    max_sym = float(eigsh(Ls, k=1, which="LA", return_eigenvectors=False)[0])
    sym_small = np.sort(eigsh(Ls, k=2, sigma=-1e-4, which="LM", return_eigenvectors=False))
    return {"size": n, "dim_kernel": zeros, "trace": float(L.diagonal().sum()), "gap": gap,
            "lambda_max": float(max(lmax, 0.0)), "eigen_ratio": float(lmax / gap) if gap == gap else float("nan"),
            "kirchhoff": float("nan"), "gap_sym": float(sym_small[1]), "max_sym": max_sym,
            "kernel_is_lower_bound": bool(saturated)}
