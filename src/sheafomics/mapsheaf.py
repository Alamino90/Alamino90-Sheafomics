"""Sheaf with matrix-valued restriction maps estimated from data.

Where :class:`sheafomics.Sheaf` has a fixed structure (signed coordinate relations) and fits only the weights,
:class:`MapSheaf` also *estimates the maps* of the chosen graph edges (CCA, regression or Procrustes) on every
fit, so it can see changes in the direction of the relation between two multi-layer nodes, not only in its strength.
The Laplacian lives on the coordinate space in all cases, so Laplacians fitted on different groups are comparable
(Frobenius distance, trace, gap) exactly as for :class:`Sheaf`; rows are labelled stably (``u-v [cca1]``).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata

from .cohomology import cohomology
from .maps import cca, procrustes, regression
from .normalise import transform_weights
from .sheaf import Coord, Fit, pair_correlation
from .stats import spectrum_summary, spectrum_summary_sparse

METHODS = ("cca", "regression", "procrustes")


class _MapEdge:
    def __init__(self, u, v, method, iu, iv, k, ridge, labels):
        self.u, self.v, self.method, self.iu, self.iv, self.k, self.ridge, self.labels = u, v, method, iu, iv, k, ridge, labels


class MapSheaf:
    """Graph sheaf with estimated matrix maps on selected edges, plus optional scalar within-node relations."""

    def __init__(self, stalks: dict[str, list[str]]):
        self.stalks = {str(g): [str(x) for x in ls] for g, ls in stalks.items()}
        self.coords: list[Coord] = [(g, ly) for g, ls in self.stalks.items() for ly in ls]
        if len(set(self.coords)) != len(self.coords):
            raise ValueError("duplicate (node, layer) in stalks")
        self.index = {c: i for i, c in enumerate(self.coords)}
        self._within: list[tuple] = []        # (a_idx, b_idx, sign, label, node)
        self._edges: list[_MapEdge] = []

    # ---- building -----------------------------------------------------------------
    def add_within(self, node: str, source: str, target: str, sign: int = 1) -> bool:
        """Scalar constraint ``target ~ sign * source`` inside one node; skipped if a layer is absent."""
        if source not in self.stalks.get(node, []) or target not in self.stalks.get(node, []):
            return False
        if sign not in (1, -1):
            raise ValueError("sign must be +1 or -1")
        self._within.append((self.index[(node, target)], self.index[(node, source)], int(sign),
                             f"{node}: {source}->{target}", node))
        return True

    def add_edge(self, u: str, v: str, method: str = "cca", layers_u=None, layers_v=None,
                 n_components: int | None = None, ridge: float = 1e-6) -> int:
        """Relate the layers of node ``u`` to those of node ``v`` with an estimated matrix map.

        ``method``: ``"cca"`` (k = min(du, dv, n_components) rows), ``"regression"`` (du rows, u regressed on v)
        or ``"procrustes"`` (du = dv rows). Returns the number of rows added.
        """
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        for x in (u, v):
            if x not in self.stalks:
                raise ValueError(f"unknown node {x!r}")
        if u == v:
            raise ValueError("an edge needs two different nodes")
        lu = [str(x) for x in (layers_u if layers_u is not None else self.stalks[u])]
        lv = [str(x) for x in (layers_v if layers_v is not None else self.stalks[v])]
        for node, ls in ((u, lu), (v, lv)):
            miss = [x for x in ls if x not in self.stalks[node]]
            if miss or not ls:
                raise ValueError(f"node {node!r} has no layers {miss or ls}")
        if method == "procrustes" and len(lu) != len(lv):
            raise ValueError("procrustes needs the same number of layers on both nodes")
        iu = np.array([self.index[(u, x)] for x in lu])
        iv = np.array([self.index[(v, x)] for x in lv])
        if method == "cca":
            k = min(len(lu), len(lv), n_components or 10 ** 9)
            labels = [f"{u}-{v} [cca{i + 1}]" for i in range(k)]
        elif method == "regression":
            k = len(lu)
            labels = [f"{u}~{v} [{x}]" for x in lu]
        else:
            k = len(lu)
            labels = [f"{u}-{v} [rot:{x}]" for x in lu]
        self._edges.append(_MapEdge(u, v, method, iu, iv, k, ridge, labels))
        return k

    # ---- views ----------------------------------------------------------------------
    @property
    def labels(self) -> list[str]:
        return [w[3] for w in self._within] + [lab for e in self._edges for lab in e.labels]

    @property
    def kinds(self) -> np.ndarray:
        return np.array(["within"] * len(self._within) + ["map"] * sum(e.k for e in self._edges))

    @property
    def signs(self) -> np.ndarray:
        return np.array([w[2] for w in self._within] + [1] * sum(e.k for e in self._edges), dtype=int)

    @property
    def n_rows(self) -> int:
        return len(self._within) + sum(e.k for e in self._edges)

    def row_pairs(self) -> list:
        return [None] * len(self._within) + [(e.u, e.v) for e in self._edges for _ in range(e.k)]

    # ---- fitting --------------------------------------------------------------------
    def fit(self, M: np.ndarray, rule: str = "abs", corr: str = "pearson", **kw) -> Fit:
        """Estimate every map on the samples x coordinates array ``M`` and the row weights from their strengths."""
        if not self.n_rows:
            raise ValueError("the sheaf has no relations or edges")
        N = len(self.coords)
        blocks, strengths, signed = [], [], []
        if self._within:
            a = np.array([w[0] for w in self._within]); b = np.array([w[1] for w in self._within])
            sg = np.array([w[2] for w in self._within], float)
            r = pair_correlation(M, a, b, corr)
            m = len(self._within)
            blocks.append(sp.csr_matrix((np.column_stack([np.ones(m), -sg]).ravel(),
                                         (np.repeat(np.arange(m), 2), np.column_stack([a, b]).ravel())), shape=(m, N)))
            strengths.append(np.abs(r)); signed.append(r)
        for e in self._edges:
            Xu, Xv = M[:, e.iu], M[:, e.iv]
            ok = ~(np.isnan(Xu).any(1) | np.isnan(Xv).any(1))
            need = max(10, 3 * (len(e.iu) + len(e.iv)))
            if ok.sum() < need:
                raise ValueError(f"edge {e.u}-{e.v}: only {int(ok.sum())} complete samples, need at least {need}")
            Xu, Xv = Xu[ok], Xv[ok]
            if corr == "spearman":
                Xu, Xv = rankdata(Xu, axis=0), rankdata(Xv, axis=0)
            rows, cols, vals = [], [], []
            if e.method == "cca":
                A, B, rho = cca(Xu, Xv, e.k, e.ridge)
                for i in range(e.k):
                    for p, c in enumerate(e.iu):
                        rows.append(i); cols.append(c); vals.append(A[p, i])
                    for q, c in enumerate(e.iv):
                        rows.append(i); cols.append(c); vals.append(-B[q, i])
                strength = rho
            elif e.method == "regression":
                B, strength = regression(Xu, Xv, e.ridge)
                for i in range(e.k):
                    rows.append(i); cols.append(e.iu[i]); vals.append(1.0)
                    for q, c in enumerate(e.iv):
                        rows.append(i); cols.append(c); vals.append(-B[i, q])
            else:
                Om, s = procrustes(Xu, Xv)
                for i in range(e.k):
                    rows.append(i); cols.append(e.iu[i]); vals.append(1.0)
                    for q, c in enumerate(e.iv):
                        rows.append(i); cols.append(c); vals.append(-Om[q, i])
                strength = np.full(e.k, s)
            blocks.append(sp.csr_matrix((vals, (rows, cols)), shape=(e.k, N)))
            strengths.append(np.asarray(strength, float)); signed.append(np.asarray(strength, float))
        delta = sp.vstack(blocks).tocsr()
        w = transform_weights(np.concatenate(strengths), rule, **kw)
        return Fit(delta, w, np.concatenate(signed))

    # ---- convenience ----------------------------------------------------------------
    def fit_data(self, data, rule: str = "abs", corr: str = "pearson", **kw) -> Fit:
        return self.fit(data.matrix(self.coords), rule, corr, **kw)

    def stats(self, fit: Fit, sparse: bool | None = None):
        L = fit.laplacian()
        use_sparse = (len(self.coords) > 1500) if sparse is None else sparse
        return (np.array([]), spectrum_summary_sparse(L)) if use_sparse else spectrum_summary(L)

    def cohomology(self, fit: Fit, **kw) -> dict:
        return cohomology(fit.delta, fit.w, **kw)
