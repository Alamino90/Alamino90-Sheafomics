"""Comparison of three or more groups on one sheaf (omnibus test, pairwise tests, per-relation tests)."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse.linalg as spla

from .compare import fdr_bh, permutation_pvalue


def _center_groups(M, codes, K, scale=False):
    out = M.copy()
    for g in range(K):
        m = codes == g
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(out[m], axis=0)
            out[m] -= np.where(np.isnan(mu), 0.0, mu)
            if scale:
                sd = np.nanstd(out[m], axis=0)
                out[m] /= np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    return out


def _holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.clip(adj, 0, 1)
    return out


@dataclass
class MultiResult:
    groups: list
    omnibus: dict                  # statistic (mean pairwise Frobenius distance) and permutation p
    pairs: pd.DataFrame            # one row per pair of groups: distance, p, Holm-adjusted p
    relations: pd.DataFrame        # per relation: weight in each group, range, p_w, q_w
    params: dict = field(default_factory=dict)

    def significant(self, q: float = 0.05) -> pd.DataFrame:
        return self.relations[self.relations["q_w"] < q].sort_values("q_w")

    def summary(self) -> str:
        r = self.relations
        cols = ["label"] + [f"w_{g}" for g in self.groups] + ["w_range", "q_w"]
        return "\n".join([
            f"groups: {self.groups}", "",
            f"omnibus (mean pairwise Frobenius distance) = {self.omnibus['statistic']:.4f}, p = {self.omnibus['p']:.4f}", "",
            self.pairs.round(4).to_string(index=False), "",
            "Relations with the largest weight range across groups:",
            r.sort_values("w_range", ascending=False).head(8)[cols].round(3).to_string(index=False)])


def compare_multi(sheaf, data, rule: str = "abs", corr: str = "pearson", n_perm: int = 500, seed: int = 0,
                  center=True, pairwise: bool = True, **weight_kw) -> MultiResult:
    """Compare K >= 2 groups. Group-specific weights (same structure) give one Laplacian per group.

    * omnibus: mean pairwise Frobenius distance between the group Laplacians, p by permuting the group labels
      (group sizes preserved; weights re-estimated);
    * pairs: each pair's distance with its own permutation test (labels shuffled within the two groups), Holm-adjusted;
    * relations: the range (max - min) of each relation's weight across groups, permutation p and Benjamini-Hochberg q.

    ``center`` as in :func:`compare_groups` (``True``/``"mean"``, ``"standardise"`` or ``False``).
    """
    if data.groups is None:
        raise ValueError("data needs group labels")
    if center not in (True, False, "mean", "standardise"):
        raise ValueError("center must be True, False, 'mean' or 'standardise'")
    names = sorted(data.groups.unique())
    K = len(names)
    if K < 2:
        raise ValueError("need at least two groups")
    codes = np.searchsorted(names, data.groups.to_numpy())
    if np.bincount(codes).min() < 5:
        raise ValueError("each group needs at least 5 samples")
    M = data.matrix(sheaf.coords)
    if center:
        M = _center_groups(M, codes, K, scale=(center == "standardise"))
    pairs_idx = [(i, j) for i in range(K) for j in range(i + 1, K)]

    def fits(c):
        return [sheaf.fit(M[c == g], rule, corr, **weight_kw) for g in range(K)]

    def stats(fs):
        Ls = [f.laplacian() for f in fs]
        d = np.array([float(spla.norm(Ls[i] - Ls[j], "fro")) for i, j in pairs_idx])
        W = np.vstack([f.w for f in fs])
        return d, W.max(0) - W.min(0)

    fobs = fits(codes)
    d_obs, rng_obs = stats(fobs)
    rng = np.random.default_rng(seed)
    null_o = np.empty(n_perm)
    null_r = np.empty((n_perm, len(rng_obs)))
    for b in range(n_perm):
        d, r = stats(fits(rng.permutation(codes)))
        null_o[b], null_r[b] = d.mean(), r
    omni = {"statistic": float(d_obs.mean()), "p": permutation_pvalue(d_obs.mean(), null_o, two_sided=False)}
    prow = []
    for k, (i, j) in enumerate(pairs_idx):
        p = np.nan
        if pairwise:
            sel = np.where((codes == i) | (codes == j))[0]
            sub, ni = codes[sel], int((codes[sel] == i).sum())
            nl = np.empty(n_perm)
            for b in range(n_perm):
                pr = rng.permutation(len(sel))
                a_, b_ = sel[pr[:ni]], sel[pr[ni:]]
                La, Lb = sheaf.fit(M[a_], rule, corr, **weight_kw).laplacian(), sheaf.fit(M[b_], rule, corr, **weight_kw).laplacian()
                nl[b] = float(spla.norm(La - Lb, "fro"))
            p = permutation_pvalue(d_obs[k], nl, two_sided=False)
        prow.append((names[i], names[j], float(d_obs[k]), p))
    pairs = pd.DataFrame(prow, columns=["group_a", "group_b", "frobenius", "p"])
    pairs["p_holm"] = _holm(pairs["p"].fillna(1.0)) if pairwise else np.nan
    rel = pd.DataFrame({"kind": sheaf.kinds, "label": sheaf.labels})
    for g, f in zip(names, fobs):
        rel[f"w_{g}"] = f.w
    rel["w_range"] = rng_obs
    rel["p_w"] = [permutation_pvalue(rng_obs[k], null_r[:, k], two_sided=False) for k in range(len(rng_obs))]
    rel["q_w"] = fdr_bh(rel["p_w"].to_numpy())
    return MultiResult(names, omni, pairs, rel, {"rule": rule, "corr": corr, "n_perm": n_perm, "seed": seed,
                                                  "center": center, "groups": K, "n_relations": len(rel)})
