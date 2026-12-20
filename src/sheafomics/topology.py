"""Higher-order structure: clique complexes, Betti numbers, Hodge decomposition, persistent loops.

Conventions (Part III of the paper): nodes ordered 0..n-1; edges ``(i, j)`` and triangles
``(i, j, l)`` oriented by increasing index;
``(d0 x)[i,j] = x_i - x_j`` and ``(d1 f)[i,j,l] = f[j,l] - f[i,l] + f[i,j]`` so that ``d1 d0 = 0``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


@dataclass
class Complex:
    n: int
    edges: list           # (i, j), i < j, sorted
    tris: list            # (i, j, l), i < j < l
    d0: sp.csr_matrix     # E x n
    d1: sp.csr_matrix     # T x E

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    @property
    def n_tris(self) -> int:
        return len(self.tris)


def clique_complex(W, tau: float = 0.0, max_triangles: int = 2_000_000) -> Complex:
    """2-skeleton of the clique complex of ``{w_ij > tau}`` (W: dense or sparse symmetric weights)."""
    U = sp.triu(sp.csr_matrix(W), k=1).tocoo()
    keep = U.data > tau
    rows, cols = U.row[keep], U.col[keep]
    order = np.lexsort((cols, rows))
    rows, cols = rows[order], cols[order]
    n = W.shape[0]
    edges = list(zip(rows.tolist(), cols.tolist()))
    eidx = {e: k for k, e in enumerate(edges)}
    up = [set() for _ in range(n)]                       # neighbours with larger index
    for i, j in edges:
        up[i].add(j)
    tris = []
    for i, j in edges:
        for l in up[i] & up[j]:
            tris.append((i, j, l))
            if len(tris) > max_triangles:
                raise ValueError("too many triangles; use a sparser threshold or fewer genes")
    tris.sort()
    E, T = len(edges), len(tris)
    d0 = sp.csr_matrix((np.tile([1.0, -1.0], E), (np.repeat(np.arange(E), 2),
                                                   np.array(edges).ravel() if E else [])), shape=(E, n))
    if T:
        r = np.repeat(np.arange(T), 3)
        c = np.array([[eidx[(j, l)], eidx[(i, l)], eidx[(i, j)]] for i, j, l in tris]).ravel()
        d1 = sp.csr_matrix((np.tile([1.0, -1.0, 1.0], T), (r, c)), shape=(T, E))
    else:
        d1 = sp.csr_matrix((0, E))
    return Complex(n, edges, tris, d0, d1)


def betti(cx: Complex, tol: float = 1e-9, max_edges: int = 4000) -> tuple:
    """``(beta0, beta1, beta2)`` of the 2-skeleton (beta2 counts hollow shells of triangles)."""
    E, T = cx.n_edges, cx.n_tris
    if E:
        A = sp.csr_matrix((np.ones(E), (np.array(cx.edges)[:, 0], np.array(cx.edges)[:, 1])), shape=(cx.n, cx.n))
        b0 = int(connected_components(A, directed=False)[0])
    else:
        b0 = cx.n
    if E == 0:
        return b0, 0, 0
    if E > max_edges:
        raise ValueError(f"{E} edges exceed max_edges={max_edges}; lower the density or raise max_edges")
    rank_d0 = cx.n - b0
    if T == 0:
        return b0, E - rank_d0, 0
    lam = np.linalg.eigvalsh((cx.d1.T @ cx.d1).toarray())
    rank_d1 = int((lam > tol * max(lam[-1], 1.0)).sum())
    return b0, E - rank_d0 - rank_d1, T - rank_d1


def hodge_laplacians(cx: Complex) -> dict:
    """``L0``, ``L1_down``, ``L1_up``, ``L1`` and ``L2_down`` as sparse matrices (unit weights)."""
    L0 = (cx.d0.T @ cx.d0).tocsr()
    down, up = (cx.d0 @ cx.d0.T).tocsr(), (cx.d1.T @ cx.d1).tocsr()
    return {"L0": L0, "L1_down": down, "L1_up": up, "L1": (down + up).tocsr(),
            "L2_down": (cx.d1 @ cx.d1.T).tocsr()}


def hodge_decompose(cx: Complex, f, edge_weights=None, solver: str = "auto", max_bytes: float = 2e9) -> dict:
    """Split an edge flow into gradient + curl + harmonic parts (orthogonal).

    ``f`` has one value per edge of ``cx`` (oriented i -> j with i < j). With ``edge_weights`` the
    decomposition is orthogonal in the weighted inner product ``f' diag(w) f``.
    ``solver``: ``"dense"`` (exact least squares; peak extra memory about ``2.1 * 8 * n_tris * n_edges`` bytes),
    ``"sparse"`` (LSQR on the sparse matrices; memory proportional to the number of non-zeros) or ``"auto"`` (dense
    up to about 250 MB, sparse above). A dense solve that would need more than ``max_bytes`` raises ``ValueError``.
    Returns the three parts (in the units of ``f``), the gene potential ``u`` of the gradient part, and
    ``fractions`` of the (weighted) energy carried by each part (they add up to 1).

    Memory: there is no size guard. The curl step builds the dense triangles x edges matrix, so peak extra memory
    is about ``2 * 8 * n_tris * n_edges`` bytes (measured 2.1x of that; 2,340 edges and 29,640 triangles take about
    1.1 GB). Check ``cx.n_edges * cx.n_tris`` before calling it on a large or clique-rich network.
    """
    f = np.asarray(f, float)
    E = cx.n_edges
    if f.shape != (E,):
        raise ValueError(f"f must have one entry per edge ({E})")
    q = np.ones(E) if edge_weights is None else np.sqrt(np.asarray(edge_weights, float))
    if np.any(q <= 0):
        raise ValueError("edge weights must be positive")
    if solver not in ("auto", "dense", "sparse"):
        raise ValueError("solver must be 'auto', 'dense' or 'sparse'")
    est = 2.1 * 8 * cx.n_tris * cx.n_edges
    if solver == "auto":
        solver = "dense" if est <= 2.5e8 else "sparse"
    if solver == "dense" and est > max_bytes:
        raise ValueError(f"a dense solve needs about {est / 1e9:.1f} GB ({cx.n_edges} edges x {cx.n_tris} triangles); "
                         "use solver='sparse', lower the density, or raise max_bytes")
    ft = q * f
    D0 = sp.diags(q) @ cx.d0
    if solver == "dense":
        D0 = D0.toarray()
        u, *_ = np.linalg.lstsq(D0, ft, rcond=None)
    else:
        from scipy.sparse.linalg import lsqr
        u = lsqr(D0, ft, atol=1e-12, btol=1e-12, iter_lim=20000)[0]
    grad = D0 @ u
    resid = ft - grad
    if cx.n_tris:
        D1 = cx.d1 @ sp.diags(1.0 / q)
        if solver == "dense":
            D1 = D1.toarray()
            v, *_ = np.linalg.lstsq(D1.T, resid, rcond=None)
        else:
            v = lsqr(D1.T.tocsr(), resid, atol=1e-12, btol=1e-12, iter_lim=20000)[0]
        curl = D1.T @ v
    else:
        curl = np.zeros(E)
    harm = ft - grad - curl
    tot = float(ft @ ft)
    frac = {k: (float(x @ x) / tot if tot > 0 else 0.0) for k, x in
            (("gradient", grad), ("curl", curl), ("harmonic", harm))}
    return {"gradient": grad / q, "curl": curl / q, "harmonic": harm / q, "potential": u, "fractions": frac}


def persistent_l1(W, tau_a: float, tau_b: float, tol: float = 1e-9, max_edges: int = 4000) -> dict:
    """Persistent loop Laplacian of the complex at ``tau_a`` (sparser) inside the one at ``tau_b`` (denser).

    Returns ``eigenvalues`` and ``beta1`` (loops present at tau_a that are still unfilled at tau_b).
    """
    if tau_a < tau_b:
        raise ValueError("need tau_a >= tau_b (sparser complex inside denser)")
    cx = clique_complex(W, tau_b)
    if cx.n_edges == 0:
        return {"eigenvalues": np.array([]), "beta1": 0}
    if cx.n_edges > max_edges:
        raise ValueError(f"{cx.n_edges} edges exceed max_edges={max_edges} (dense edges x edges matrix); "
                         "lower the density or raise max_edges")
    Wd = sp.csr_matrix(W)
    keep = np.array([Wd[i, j] > tau_a for i, j in cx.edges], dtype=bool)
    if not keep.any():
        return {"eigenvalues": np.array([]), "beta1": 0}
    U = (cx.d1.T @ cx.d1).toarray()
    K, N = np.where(keep)[0], np.where(~keep)[0]
    up = U[np.ix_(K, K)]
    if len(N):
        up = up - U[np.ix_(K, N)] @ np.linalg.pinv(U[np.ix_(N, N)]) @ U[np.ix_(N, K)]
    d0K = cx.d0[keep].toarray()
    P = up + d0K @ d0K.T
    lam = np.linalg.eigvalsh(P)
    return {"eigenvalues": lam, "beta1": int((lam < tol * max(1.0, lam[-1])).sum())}
