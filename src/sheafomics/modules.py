"""WGCNA-style summaries on top of the network tools: modules, eigengenes, membership, trait association.

``detect_modules`` (hierarchical clustering of the topological overlap, or spectral clustering of the weighted
network), ``module_eigengenes`` (first principal component per module), ``module_membership`` (kME),
``module_trait`` (correlation of eigengenes with clinical/biological traits, with BH q-values) and
``adjusted_rand_index``. This is a compact numpy implementation of the standard recipe, not the R package.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from scipy.stats import t as tdist

from .baselines import topological_overlap
from .compare import fdr_bh


def _corr(X: pd.DataFrame, method: str) -> np.ndarray:
    M = X.to_numpy(float)
    if method == "spearman":
        M = rankdata(M, axis=0)
    elif method != "pearson":
        raise ValueError("method must be 'pearson' or 'spearman'")
    return np.nan_to_num(np.corrcoef(M, rowvar=False))


def _finish(labels, min_size, names, keep_top=None):
    labels = np.asarray(labels).copy()
    sizes = {l: int((labels == l).sum()) for l in np.unique(labels)}
    keep = [l for l, n in sorted(sizes.items(), key=lambda kv: -kv[1]) if n >= min_size][:keep_top]
    out = np.zeros(len(labels), dtype=int)
    for new, l in enumerate(keep, 1):
        out[labels == l] = new
    return pd.Series(out, index=names, name="module")


def detect_modules(X: pd.DataFrame, method: str = "tom", n_modules: int | None = None, power: float = 6.0,
                   min_size: int = 5, corr: str = "pearson", max_modules: int = 12, seed: int = 0) -> pd.Series:
    """Assign genes (columns of ``X``) to modules 1..K; 0 = unassigned (modules smaller than ``min_size``).

    ``method="tom"``: average-linkage clustering of ``1 - TOM`` with adjacency ``|r|^power``; ``"spectral"``: k-means on the
    leading eigenvectors of the normalised Laplacian of the same adjacency. ``n_modules`` is the number of modules wanted *after* the ``min_size`` filter (the dendrogram is cut until that many
    clusters are large enough); ``None`` picks the number of clusters from the largest gap in the dendrogram heights (tom) or in the Laplacian spectrum (spectral).
    """
    A = np.abs(_corr(X, corr)) ** power
    np.fill_diagonal(A, 0.0)
    names, n = list(X.columns), A.shape[0]
    if method == "tom":
        D = 1.0 - topological_overlap(A)
        np.fill_diagonal(D, 0.0)
        Z = linkage(squareform(np.clip((D + D.T) / 2, 0, None), checks=False), "average")
        if n_modules is None:
            h = np.sort(Z[:, 2])[::-1][:max_modules]
            lab = fcluster(Z, int(np.argmax(h[:-1] - h[1:])) + 2, "maxclust")
        else:                                   # cut the dendrogram until n_modules clusters have at least min_size genes
            for k in range(2, n + 1):
                lab = fcluster(Z, k, "maxclust")
                if (np.bincount(lab)[1:] >= min_size).sum() >= n_modules:
                    break
    elif method == "spectral":
        d = A.sum(1)
        inv = np.where(d > 0, d ** -0.5, 0.0)
        Ls = np.eye(n) - inv[:, None] * A * inv[None, :]
        lam, V = np.linalg.eigh(Ls)
        if n_modules is None:
            n_modules = int(np.argmax(np.diff(lam[:max_modules]))) + 1
        U = V[:, :n_modules]
        U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
        _, lab = kmeans2(U, n_modules, minit="++", seed=seed)
    else:
        raise ValueError("method must be 'tom' or 'spectral'")
    return _finish(lab, min_size, names, keep_top=n_modules)


def module_eigengenes(X: pd.DataFrame, labels: pd.Series, return_variance: bool = False):
    """First principal component of each module (samples x modules, columns ``ME1``...), unit variance, oriented so that
    it correlates positively with the module's mean expression. Module 0 (unassigned) is skipped."""
    cols, var = {}, {}
    for k in sorted(set(labels) - {0}):
        genes = labels.index[labels == k]
        Z = X[genes].to_numpy(float)
        Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1.0)
        U, S, _ = np.linalg.svd(Z, full_matrices=False)
        e = U[:, 0] * S[0]
        if np.corrcoef(e, Z.mean(1))[0, 1] < 0:
            e = -e
        cols[f"ME{k}"] = (e - e.mean()) / e.std()
        var[f"ME{k}"] = float(S[0] ** 2 / (S ** 2).sum())
    eig = pd.DataFrame(cols, index=X.index)
    return (eig, pd.Series(var, name="variance_explained")) if return_variance else eig


def module_membership(X: pd.DataFrame, labels: pd.Series, eig: pd.DataFrame) -> pd.DataFrame:
    """kME: correlation of each assigned gene with the eigengene of its own module (table: module, kME), sorted by module."""
    rows = []
    for g in labels.index[labels > 0]:
        e = eig[f"ME{labels[g]}"].to_numpy()
        rows.append((g, int(labels[g]), float(np.corrcoef(X[g].to_numpy(float), e)[0, 1])))
    return pd.DataFrame(rows, columns=["gene", "module", "kME"]).sort_values(["module", "kME"], ascending=[True, False])


def module_trait(eig: pd.DataFrame, traits: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Correlation of every module eigengene with every numeric trait (binary traits give point-biserial correlations).

    Returns a long table: module, trait, r, p (t-test on r), q (Benjamini-Hochberg over all pairs), n.
    """
    T = traits.reindex(eig.index).apply(pd.to_numeric, errors="coerce")
    rows = []
    for m in eig.columns:
        for t in T.columns:
            ok = T[t].notna().to_numpy()
            n = int(ok.sum())
            if n < 4 or T[t][ok].nunique() < 2:
                rows.append((m, t, np.nan, np.nan, n))
                continue
            a, b = eig[m].to_numpy()[ok], T[t].to_numpy(float)[ok]
            if method == "spearman":
                a, b = rankdata(a), rankdata(b)
            r = float(np.corrcoef(a, b)[0, 1])
            tt = r * np.sqrt((n - 2) / max(1e-300, 1 - r * r))
            rows.append((m, t, r, float(2 * tdist.sf(abs(tt), n - 2)), n))
    out = pd.DataFrame(rows, columns=["module", "trait", "r", "p", "n"])
    ok = out["p"].notna().to_numpy()
    out["q"] = np.nan
    if ok.any():
        out.loc[ok, "q"] = fdr_bh(out.loc[ok, "p"].to_numpy())
    return out[["module", "trait", "r", "p", "q", "n"]]


def adjusted_rand_index(a, b) -> float:
    """Adjusted Rand index between two labelings (1 = identical partitions, about 0 = chance)."""
    a, b = np.asarray(a), np.asarray(b)
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    C = np.zeros((ia.max() + 1, ib.max() + 1))
    np.add.at(C, (ia, ib), 1)
    c2 = lambda x: x * (x - 1) / 2.0
    s, sa, sb, n = c2(C).sum(), c2(C.sum(1)).sum(), c2(C.sum(0)).sum(), c2(len(a))
    exp = sa * sb / n
    return float((s - exp) / (0.5 * (sa + sb) - exp)) if (0.5 * (sa + sb) - exp) != 0 else 1.0
