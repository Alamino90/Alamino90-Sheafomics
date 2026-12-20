"""Sheaf Laplacian built from a list of weighted relations between coordinates.

Every restriction map used in practice (selection, sign, regression, ...) is a row of the
coboundary matrix ``delta``. A *relation* says ``x[a] ~ sign * x[b]``; its energy is
``w * (x[a] - sign * x[b])**2`` with weight ``w``. The sheaf Laplacian is
``L_F = delta' diag(w) delta``. Relations inside one node's stalk are half-edges (local
constraints); relations across a graph edge compare shared layers of two nodes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .data import Dataset
from .normalise import transform_weights
from .stats import spectrum_summary, spectrum_summary_sparse

Coord = tuple  # (node, layer)


@dataclass
class Fit:
    """A sheaf fitted to data: coboundary ``delta`` (rows = relations), weights ``w`` and signed strengths ``r``."""
    delta: sp.csr_matrix
    w: np.ndarray
    r: np.ndarray

    def laplacian(self) -> sp.csr_matrix:
        return (self.delta.T @ sp.diags(self.w) @ self.delta).tocsr()


def energies_from_fit(Z: np.ndarray, fit: Fit):
    """Per-sample, per-row energies of ``Z`` (samples x coordinates) on a fitted sheaf.

    Rows that touch a missing value contribute zero for that sample. Returns ``(row_energy, total, normalised)``
    where ``normalised = total / sum_i L_ii x_i^2`` lies in [0, 2].
    """
    nan = np.isnan(Z)
    R = np.asarray(fit.delta @ np.nan_to_num(Z).T).T
    rowE = np.asarray(fit.w, float) * R ** 2
    if nan.any():
        bad = (abs(fit.delta) @ nan.T.astype(float)).T > 0
        rowE[bad] = 0.0
    total = rowE.sum(axis=1)
    denom = (np.nan_to_num(Z) ** 2) @ fit.laplacian().diagonal()
    with np.errstate(invalid="ignore", divide="ignore"):
        normalised = np.where(denom > 0, total / denom, np.nan)
    return rowE, total, normalised


@dataclass(frozen=True)
class Relation:
    a: Coord          # target coordinate
    b: Coord          # source coordinate
    sign: int         # +1 same direction, -1 opposite direction
    kind: str         # "within" (inside one stalk), "between" (across a graph edge), "custom"
    edge: str         # node name (within) or "u-v" (between)
    label: str


def pair_correlation(M: np.ndarray, a_idx, b_idx, method: str = "pearson") -> np.ndarray:
    """Pairwise correlation of selected column pairs, ignoring samples with missing values."""
    if method == "spearman":
        M = pd.DataFrame(M).rank().to_numpy()
    elif method != "pearson":
        raise ValueError("method must be 'pearson' or 'spearman'")
    A, B = M[:, a_idx], M[:, b_idx]
    ok = ~(np.isnan(A) | np.isnan(B))
    n = ok.sum(0).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma = np.where(ok, A, 0.0).sum(0) / n
        mb = np.where(ok, B, 0.0).sum(0) / n
        da, db = np.where(ok, A - ma, 0.0), np.where(ok, B - mb, 0.0)
        r = (da * db).sum(0) / np.sqrt((da ** 2).sum(0) * (db ** 2).sum(0))
    return np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)


class Sheaf:
    """A sheaf on a gene graph with vector stalks of (possibly) different sizes."""

    def __init__(self, stalks: dict[str, list[str]]):
        self.stalks = {str(g): [str(x) for x in ls] for g, ls in stalks.items()}
        self.coords: list[Coord] = [(g, l) for g, ls in self.stalks.items() for l in ls]
        if len(set(self.coords)) != len(self.coords):
            raise ValueError("duplicate (node, layer) in stalks")
        self.index = {c: i for i, c in enumerate(self.coords)}
        self._rel: list[Relation] = []
        self._delta = None

    # ---- building -------------------------------------------------------------------
    def add_relation(self, a: Coord, b: Coord, sign: int = 1, kind: str = "custom",
                     edge: str = "", label: str | None = None) -> None:
        if a not in self.index or b not in self.index:
            raise ValueError(f"unknown coordinate in relation {a} ~ {b}")
        if a == b:
            raise ValueError("a relation needs two different coordinates")
        if sign not in (1, -1):
            raise ValueError("sign must be +1 or -1")
        self._rel.append(Relation(a, b, int(sign), kind, edge or f"{a[0]}-{b[0]}",
                                  label or f"{a} ~ {b}"))
        self._delta = None

    def add_within(self, node: str, source: str, target: str, sign: int = 1) -> bool:
        """Constraint ``target ~ sign * source`` inside one stalk; skipped if a layer is missing."""
        if source not in self.stalks.get(node, []) or target not in self.stalks.get(node, []):
            return False
        self.add_relation((node, target), (node, source), sign, "within", node,
                          f"{node}: {source}->{target}")
        return True

    def add_between(self, u: str, v: str, sign: int = 1, layers=("RNA", "PROT")) -> int:
        """Compare the shared layers of nodes ``u`` and ``v``; returns the number of rows added."""
        for x in (u, v):
            if x not in self.stalks:
                raise ValueError(f"unknown node {x!r}")
        added = 0
        for layer in layers:
            if layer in self.stalks[u] and layer in self.stalks[v]:
                self.add_relation((u, layer), (v, layer), sign, "between", f"{u}-{v}",
                                  f"{u}-{v} [{layer}]")
                added += 1
        return added

    # ---- views ----------------------------------------------------------------------
    @property
    def relations(self) -> list[Relation]:
        return list(self._rel)

    @property
    def labels(self) -> list[str]:
        return [r.label for r in self._rel]

    @property
    def kinds(self) -> np.ndarray:
        return np.array([r.kind for r in self._rel])

    @property
    def a_idx(self) -> np.ndarray:
        return np.array([self.index[r.a] for r in self._rel], dtype=int)

    @property
    def b_idx(self) -> np.ndarray:
        return np.array([self.index[r.b] for r in self._rel], dtype=int)

    @property
    def signs(self) -> np.ndarray:
        return np.array([r.sign for r in self._rel], dtype=int)

    @property
    def delta(self) -> sp.csr_matrix:
        """Coboundary: one row per relation, +1 at the target and -sign at the source."""
        if self._delta is None:
            if not self._rel:
                raise ValueError("the sheaf has no relations")
            m = len(self._rel)
            rows = np.repeat(np.arange(m), 2)
            cols = np.column_stack([self.a_idx, self.b_idx]).ravel()
            vals = np.column_stack([np.ones(m), -self.signs.astype(float)]).ravel()
            self._delta = sp.csr_matrix((vals, (rows, cols)), shape=(m, len(self.coords)))
        return self._delta

    # ---- weights, Laplacian, statistics ---------------------------------------------
    def fit_weights(self, data: Dataset, rule: str = "abs", corr: str = "pearson", **kw):
        """Relation weights from data: ``transform_weights(|corr|)``. Returns ``(w, r)``.

        ``r`` is the signed correlation of each relation (compare with the prior sign).
        """
        M = data.matrix(self.coords)
        r = pair_correlation(M, self.a_idx, self.b_idx, corr)
        return transform_weights(np.abs(r), rule, **kw), r

    def laplacian(self, w) -> sp.csr_matrix:
        w = np.asarray(w, float)
        if w.shape != (len(self._rel),) or np.any(w < 0):
            raise ValueError("w must be a non-negative vector with one entry per relation")
        D = self.delta
        return (D.T @ sp.diags(w) @ D).tocsr()

    def fit(self, M: np.ndarray, rule: str = "abs", corr: str = "pearson", **kw) -> Fit:
        """Fit the weights on a samples x coordinates array ``M`` (the structure ``delta`` is fixed)."""
        r = pair_correlation(M, self.a_idx, self.b_idx, corr)
        return Fit(self.delta, transform_weights(np.abs(r), rule, **kw), r)

    def row_pairs(self) -> list:
        """For each relation, the pair of nodes it connects (None for within-node relations)."""
        return [(r.a[0], r.b[0]) if r.kind == "between" else None for r in self._rel]

    def stats(self, w, sparse: bool | None = None):
        """Spectrum and summary statistics. ``sparse`` (automatic above 1500 coordinates) uses partial
        eigensolvers: no full spectrum (empty array) and no Kirchhoff index."""
        L = self.laplacian(w)
        use_sparse = (len(self.coords) > 1500) if sparse is None else sparse
        if use_sparse:
            return np.array([]), spectrum_summary_sparse(L)
        return spectrum_summary(L)

    def cohomology(self, w=None, two_cells: bool = False, **kw) -> dict:
        """Dimensions of H0 and H1 (graph sheaf); with ``two_cells=True`` also H2, using the balanced triangles of
        relations as 2-cells (see :func:`sheafomics.cohomology.cellular_cohomology`)."""
        from .cohomology import cellular_cohomology, cohomology
        return cellular_cohomology(self, w, **kw) if two_cells else cohomology(self.delta, w, **kw)

    def energies(self, data: Dataset, w):
        """Per-sample, per-relation energies. Returns ``(row_energy, total, normalised)``.

        Relations touching a missing value contribute zero for that sample.
        ``normalised = total / sum_i L_ii x_i^2`` lies in [0, 2].
        """
        return energies_from_fit(data.matrix(self.coords), Fit(self.delta, np.asarray(w, float), np.zeros(len(self._rel))))

    def check(self, w, tol: float = 1e-9) -> dict:
        """Internal consistency checks; every value should be ``True``."""
        L = self.laplacian(w)
        A = L.toarray()
        lam = np.linalg.eigvalsh(A)
        scale = max(lam[-1], 1e-300)
        d = np.diag(A)
        inv = np.zeros_like(d)
        inv[d > 0] = d[d > 0] ** -0.5
        sym_max = np.linalg.eigvalsh(A * inv[:, None] * inv[None, :])[-1]
        return {
            "symmetric": bool(abs(L - L.T).max() <= tol * max(1.0, scale)),
            "positive_semidefinite": bool(lam[0] >= -tol * scale),
            "normalised_spectrum_le_2": bool(sym_max <= 2 + 1e-9),
            "trace_matches_weights": bool(np.isclose(
                np.trace(A), float(np.asarray(self.delta.multiply(self.delta).T @ np.asarray(w)).sum()))),
        }

    def sign_audit(self, w) -> pd.DataFrame:
        """Flip the prior sign of each between-node edge in turn and report ``lambda_min``.

        0 means the sheaf stays consistent (the edge is on no cycle, or the flip is harmless);
        a positive value means the flip creates frustration.
        """
        w = np.asarray(w, float)
        rows = []
        D0 = self.delta
        edges = list(dict.fromkeys(r.edge for r in self._rel if r.kind == "between"))
        for e in edges:
            sel = np.array([r.edge == e and r.kind == "between" for r in self._rel])
            D = D0.tolil(copy=True)
            for k in np.where(sel)[0]:
                D[k, self.index[self._rel[k].b]] *= -1.0
            Df = D.tocsr()
            L = (Df.T @ sp.diags(w) @ Df).toarray()
            rows.append((e, float(np.linalg.eigvalsh(L)[0])))
        return pd.DataFrame(rows, columns=["edge", "lambda_min_after_flip"]).round(6)
