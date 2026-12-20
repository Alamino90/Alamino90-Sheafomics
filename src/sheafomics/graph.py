"""Graph Laplacian side of the framework (Level 1 of the package)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .normalise import strongest_fraction_mask, transform_weights
from .stats import spectrum_summary


def _sparse_spectrum(net) -> dict:
    """Smallest non-zero and largest Laplacian eigenvalues of a connected network without a dense solve."""
    from scipy.sparse.linalg import eigsh
    L = net.laplacian().astype(float)
    lmax = float(eigsh(L, k=1, which="LA", return_eigenvectors=False)[0])
    small = np.sort(eigsh(L, k=2, sigma=-1e-4 * max(lmax, 1.0), which="LM", return_eigenvectors=False))
    gap = float(small[1])
    Ls = net.laplacian(normalised=True).astype(float)
    sym = np.sort(eigsh(Ls, k=2, sigma=-1e-4, which="LM", return_eigenvectors=False))
    return {"gap": gap, "lambda_max": lmax, "eigen_ratio": lmax / gap, "kirchhoff": float("nan"),
            "gap_sym": float(sym[1])}


class Network:
    """Undirected weighted network with non-negative weights and no self-loops.

    Build it with :meth:`from_correlation`, :meth:`from_edgelist`, :meth:`from_networkx`,
    or directly from a symmetric weight matrix.
    """

    def __init__(self, W, nodes, tol: float = 1e-9):
        W = sp.csr_matrix(W, dtype=float)
        nodes = [str(v) for v in nodes]
        n = W.shape[0]
        if W.shape != (n, n) or len(nodes) != n:
            raise ValueError("W must be square and match the number of nodes")
        if len(set(nodes)) != n:
            raise ValueError("node names must be unique")
        if W.nnz and abs(W - W.T).max() > tol * max(1.0, abs(W).max()):
            raise ValueError("W must be symmetric")
        if W.nnz and W.data.min() < 0:
            raise ValueError("weights must be non-negative (use the sheaf for signed relations)")
        if np.any(W.diagonal() != 0):
            raise ValueError("self-loops are not allowed")
        W.eliminate_zeros()
        self.W, self.nodes = W, nodes
        self.meta: dict = {}

    # ---- constructors ---------------------------------------------------------------
    @classmethod
    def from_correlation(cls, X: pd.DataFrame, method: str = "spearman", weights: str = "minmax",
                         density: float | None = 0.10, tau: float | None = None, **weight_kw):
        """Co-expression network from a samples x genes table.

        ``weights`` is any rule of :func:`sheafomics.normalise.transform_weights`.
        Keep the strongest ``density`` fraction of pairs (weights tied at the cut-off are taken in pair order, so ties never
        change the number of edges), or all pairs with weight > ``tau``.
        """
        R = X.corr(method=method)
        nodes = [str(c) for c in R.columns]
        n = len(nodes)
        iu = np.triu_indices(n, 1)
        w = transform_weights(R.abs().to_numpy()[iu], weights, **weight_kw)
        if tau is None and density is not None:
            if not 0 < density <= 1:
                raise ValueError("density must be in (0, 1]")
            tau = float(np.quantile(w, 1.0 - density))
            keep, _ = strongest_fraction_mask(w, density)
        else:
            keep = w > tau if tau is not None else np.ones_like(w, dtype=bool)
        W = np.zeros((n, n))
        W[iu] = np.where(keep, w, 0.0)
        net = cls(W + W.T, nodes)
        net.meta = {"method": method, "weights": weights, "tau": tau, "density": density}
        return net

    @classmethod
    def from_edgelist(cls, edges: pd.DataFrame, source: str = "source", target: str = "target",
                      weight: str | None = "weight", nodes=None):
        """Network from a table of edges (one row per undirected edge)."""
        u, v = edges[source].astype(str), edges[target].astype(str)
        w = edges[weight].astype(float).to_numpy() if weight and weight in edges else np.ones(len(edges))
        names = list(nodes) if nodes is not None else sorted(set(u) | set(v))
        names = [str(x) for x in names]
        idx = {x: i for i, x in enumerate(names)}
        pairs = set()
        rows, cols = [], []
        for a, b in zip(u, v):
            if a not in idx or b not in idx:
                raise ValueError(f"edge ({a}, {b}) refers to an unknown node")
            key = tuple(sorted((a, b)))
            if key in pairs:
                raise ValueError(f"duplicate edge {key}")
            pairs.add(key)
            rows.append(idx[a]); cols.append(idx[b])
        n = len(names)
        W = sp.coo_matrix((w, (rows, cols)), shape=(n, n)).tocsr()
        return cls(W + W.T, names)

    @classmethod
    def from_networkx(cls, G, weight: str = "weight"):
        import networkx as nx  # optional dependency
        nodes = list(G.nodes)
        W = nx.to_scipy_sparse_array(G, nodelist=nodes, weight=weight, format="csr")
        return cls(sp.csr_matrix(W), nodes)

    # ---- basic views ----------------------------------------------------------------
    @property
    def n(self) -> int:
        return self.W.shape[0]

    @property
    def n_edges(self) -> int:
        return int(self.W.nnz // 2)

    def degrees(self) -> np.ndarray:
        return np.asarray(self.W.sum(axis=1)).ravel()

    def laplacian(self, normalised: bool = False) -> sp.csr_matrix:
        d = self.degrees()
        if not normalised:
            return (sp.diags(d) - self.W).tocsr()
        inv = np.zeros_like(d)
        inv[d > 0] = d[d > 0] ** -0.5
        Dm = sp.diags(inv)
        return (sp.identity(self.n) - Dm @ self.W @ Dm).tocsr()

    def components(self):
        return connected_components(self.W, directed=False)

    def largest_component(self) -> "Network":
        _, lab = self.components()
        big = np.bincount(lab).argmax()
        idx = np.where(lab == big)[0]
        return Network(self.W[idx][:, idx], [self.nodes[i] for i in idx])

    # ---- statistics -----------------------------------------------------------------
    def stats(self, sparse: bool | None = None) -> dict:
        """Spectral summary; eigenvalue statistics are computed on the largest component.

        ``sparse=True`` (default for components above 1500 nodes) uses partial eigensolvers: it returns
        ``gap``, ``lambda_max``, ``eigen_ratio`` and ``gap_sym`` but not the Kirchhoff index (NaN).
        """
        ncomp, lab = self.components()
        lcc = self.largest_component()
        use_sparse = lcc.n > 1500 if sparse is None else sparse
        s = _sparse_spectrum(lcc) if use_sparse and lcc.n > 3 else spectrum_summary(lcc.laplacian())[1]
        return {
            "genes": self.n, "edges": self.n_edges,
            "density": 2.0 * self.n_edges / (self.n * (self.n - 1)) if self.n > 1 else 0.0,
            "components": int(ncomp), "genes_in_lcc": lcc.n,
            "trace": float(self.degrees().sum()),
            "mean_edge_weight": float(self.W.data.sum() / (2 * self.n_edges)) if self.n_edges else 0.0,
            "gap": s["gap"], "lambda_max": s["lambda_max"], "eigen_ratio": s["eigen_ratio"],
            "kirchhoff": s["kirchhoff"], "gap_sym": s["gap_sym"],
        }

    def energy(self, X) -> pd.Series | float:
        """Dirichlet energy x'Lx of one profile (Series / 1-d array) or of every sample (DataFrame)."""
        L = self.laplacian()
        if isinstance(X, pd.DataFrame):
            M = X.reindex(columns=self.nodes).to_numpy(float)
            return pd.Series(np.einsum("si,si->s", M, (L @ M.T).T), index=X.index)
        x = X.reindex(self.nodes).to_numpy(float) if isinstance(X, pd.Series) else np.asarray(X, float)
        return float(x @ (L @ x))
