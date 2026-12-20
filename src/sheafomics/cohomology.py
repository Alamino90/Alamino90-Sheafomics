"""Sheaf cohomology of the two-term complex  C0 = R^N --delta--> C1 = R^R  (relations as edges).

``H0 = ker delta`` is the space of globally consistent assignments (global sections);
``H1 = C1 / im delta`` has dimension ``R - rank(delta)``: the number of independent loops of relations that
are consistent with every assignment minus those lost to frustration. For a connected signed graph:
``h0 = 1, h1 = R - N + 1`` if balanced and ``h0 = 0, h1 = R - N`` if frustrated.
No 2-cells are used, so this is the cohomology of the graph sheaf (not of a clique complex).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .stats import spectrum_summary_sparse


def cohomology(delta, w=None, tol: float = 1e-9, sparse: bool | None = None, max_dense: int = 4000) -> dict:
    """Dimensions of H0 and H1 for a coboundary ``delta`` (rows = relations). Rows with weight <= ``tol`` are dropped.

    Returns ``h0``, ``h1``, ``rank``, ``rows``, ``coords`` and ``euler`` (= h0 - h1 = coords - rows).
    """
    D = sp.csr_matrix(delta, dtype=float)
    if w is not None:
        w = np.asarray(w, float)
        D = D[w > tol]
    R, N = D.shape
    use_sparse = (N > max_dense) if sparse is None else sparse
    if use_sparse:
        s = spectrum_summary_sparse((D.T @ D).tocsr())
        h0 = int(s["dim_kernel"])
    else:
        lam = np.linalg.eigvalsh((D.T @ D).toarray())
        h0 = int((lam <= tol * max(lam[-1], 1.0)).sum())
    rank = N - h0
    return {"h0": h0, "h1": R - rank, "rank": rank, "rows": R, "coords": N, "euler": h0 - (R - rank)}


def global_sections(delta, w=None, tol: float = 1e-9) -> np.ndarray:
    """Orthonormal basis (N x h0) of the global sections (null space of delta restricted to weighted rows)."""
    D = sp.csr_matrix(delta, dtype=float)
    if w is not None:
        D = D[np.asarray(w, float) > tol]
    lam, V = np.linalg.eigh((D.T @ D).toarray())
    return V[:, lam <= tol * max(lam[-1], 1.0)]


def cellular_cohomology(sheaf, w=None, tol: float = 1e-9, max_triangles: int = 200_000) -> dict:
    """Cohomology of the scalar graph sheaf *with 2-cells*: C0 -> C1 -> C2.

    C0 are the coordinates, C1 the relations, C2 the **balanced triangles** of relations (three coordinates joined by three
    relations whose rows are linearly dependent; frustrated triangles cannot carry a consistent 2-cell and are counted
    separately). ``delta1`` is built so that ``delta1 delta0 = 0`` (checked). Returns ``h0, h1, h2``, the number of
    triangles used and of frustrated triangles skipped, and ``euler = coords - rows + triangles = h0 - h1 + h2``.
    A balanced loop of three relations is filled by its 2-cell, so h1 drops by one per independent triangle.
    """
    D = sp.csr_matrix(sheaf.delta, dtype=float)
    keep = np.ones(D.shape[0], bool) if w is None else np.asarray(w, float) > tol
    rows = np.where(keep)[0]
    D = D[rows]
    a, b = sheaf.a_idx[rows], sheaf.b_idx[rows]
    R, N = D.shape
    pair = {}
    for k in range(R):
        pair[(min(a[k], b[k]), max(a[k], b[k]))] = k
    nb = [set() for _ in range(N)]
    for (i, j) in pair:
        nb[i].add(j)
    tri, frustrated = [], 0
    for (i, j) in sorted(pair):
        for l in sorted(nb[i] & nb[j]):
            ks = [pair[(i, j)], pair[(j, l)], pair[(i, l)]]
            Dm = D[ks].toarray()
            U, S, Vt = np.linalg.svd(Dm.T, full_matrices=False)
            if S[-1] <= tol * max(S[0], 1.0):
                c = Vt[-1] / np.max(np.abs(Vt[-1]))
                tri.append((ks, c))
            else:
                frustrated += 1
            if len(tri) > max_triangles:
                raise ValueError("too many triangles for the 2-cell construction")
    T = len(tri)
    d1 = sp.lil_matrix((T, R))
    for t, (ks, c) in enumerate(tri):
        for k, ck in zip(ks, c):
            d1[t, k] = ck
    d1 = d1.tocsr()
    if T and abs(d1 @ D).max() > 1e-8:
        raise ValueError("internal error: delta1 delta0 != 0")
    lam = np.linalg.eigvalsh((D.T @ D).toarray())
    rank0 = N - int((lam <= tol * max(lam[-1], 1.0)).sum())
    rank1 = int(np.linalg.matrix_rank(d1.toarray(), tol=1e-9)) if T else 0
    h0, h1, h2 = N - rank0, (R - rank1) - rank0, T - rank1
    return {"h0": h0, "h1": h1, "h2": h2, "triangles": T, "frustrated_triangles": frustrated,
            "coords": N, "rows": R, "euler": N - R + T}
